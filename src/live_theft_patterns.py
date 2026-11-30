"""Train and score client-labelled daily consumption profiles."""

from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.sgcc_live_model import WINDOW_DAYS
from src.synthetic_theft_profiles import THEFT_PATTERNS, daily_energy_kwh, legacy_decline_factor


CSV_COLUMNS = ("meter_id", "date", "consumption_kwh", "is_theft", "theft_pattern")
MAX_CSV_BYTES = 512 * 1024


def profile_features(values: np.ndarray, weekdays: np.ndarray) -> np.ndarray:
    peak = max(float(values.max()), 1e-9)
    relative = values / peak
    low = relative < 0.4
    weekday_means = np.array([relative[weekdays == day].mean() for day in range(7)])
    return np.array([
        relative.mean(),
        relative.std(),
        low.mean(),
        np.mean(low[1:] & low[:-1]),
        *[np.mean(np.abs(relative[lag:] - relative[:-lag])) for lag in (1, 2, 7, 10)],
        weekday_means[:5].mean() - weekday_means[5:].mean(),
        np.dot(weekday_means, np.arange(3, -4, -1)) / 28,
    ])


@dataclass(frozen=True)
class PatternModel:
    weights: tuple[float, ...]
    bias: float
    threshold: float

    def probability(self, features: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(features @ self.weights + self.bias, -30, 30)))


@dataclass(frozen=True)
class PatternTraining:
    name: str
    model: PatternModel | None
    profile_count: int
    trust_score: float
    validation_auc: float
    validation_accuracy: float
    validation_recall: float


@lru_cache(maxsize=2)
def _reference_profiles(reference_seed: int) -> dict[str, np.ndarray]:
    rng = random.Random(reference_seed)
    reference = {}
    for pattern in ("normal", "legacy_decline", *THEFT_PATTERNS):
        profiles = []
        for _ in range(32):
            dates = pd.date_range(
                pd.Timestamp("2025-06-01") + pd.Timedelta(days=rng.randrange(365)),
                periods=WINDOW_DAYS,
            )
            baseline, seed = rng.uniform(4.5, 24), rng.randrange(100_000, 900_000)
            values = np.array([daily_energy_kwh(day.date(), baseline, seed, pattern) for day in dates])
            if pattern == "legacy_decline":
                values *= [legacy_decline_factor(progress) for progress in np.linspace(0, 1, WINDOW_DAYS)]
            profiles.append(profile_features(values, dates.dayofweek.to_numpy()))
        reference[pattern] = np.array(profiles)
    return reference


def train_pattern(csv_text: str) -> PatternTraining:
    try:
        frame = pd.read_csv(StringIO(csv_text), dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, ValueError) as error:
        raise ValueError("Could not read the theft pattern CSV.") from error
    if frame.empty or not set(CSV_COLUMNS).issubset(frame.columns):
        raise ValueError(f"CSV needs data and these columns: {', '.join(CSV_COLUMNS)}.")
    frame = frame[list(CSV_COLUMNS)].copy()
    frame["meter_id"] = frame["meter_id"].str.strip()
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    frame["consumption_kwh"] = pd.to_numeric(frame["consumption_kwh"], errors="coerce")
    if (
        frame["meter_id"].eq("").any()
        or frame["date"].isna().any()
        or not frame["is_theft"].isin(["0", "1"]).all()
        or not frame["consumption_kwh"].between(0, 100_000).all()
    ):
        raise ValueError("Each row needs a meter ID, YYYY-MM-DD date, valid daily kWh, and a label of 0 or 1.")
    patterns = frame.loc[frame["is_theft"] == "1", "theft_pattern"].unique()
    if (
        len(patterns) != 1
        or patterns[0] not in THEFT_PATTERNS
        or not frame.loc[frame["is_theft"] == "0", "theft_pattern"].eq("normal").all()
    ):
        raise ValueError("Use one supported theft_pattern per CSV and 'normal' for the clean rows.")
    pattern = str(patterns[0])
    features, labels = [], []
    for _, rows in frame.groupby("meter_id"):
        rows = rows.sort_values("date")
        dates = pd.DatetimeIndex(rows["date"])
        values = rows["consumption_kwh"].to_numpy()
        if (
            len(rows) != WINDOW_DAYS
            or not dates.equals(pd.date_range(dates[0], periods=WINDOW_DAYS))
            or rows["is_theft"].nunique() != 1
            or values.max() == 0
        ):
            raise ValueError(f"Each meter needs {WINDOW_DAYS} consecutive daily readings, one label, and some positive energy.")
        features.append(profile_features(values, dates.dayofweek.to_numpy()))
        labels.append(int(rows["is_theft"].iloc[0]))
    if min(labels.count(0), labels.count(1)) < 5:
        raise ValueError("Include at least five theft profiles and five normal profiles.")
    profile_count = len(labels)
    # Other coordinator-owned scenarios teach the classifier to distinguish
    # this upload from different unusual profiles as well as its clean rows.
    for name, profiles in _reference_profiles(410_519).items():
        if name not in ("normal", pattern):
            features.extend(profiles)
            labels.extend([0] * len(profiles))
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(class_weight="balanced").fit(scaler.transform(features), labels)
    weights = classifier.coef_[0] / scaler.scale_
    bias = float(classifier.intercept_[0] - scaler.mean_ @ weights)
    candidate = PatternModel(tuple(weights.tolist()), bias, 0.5)
    reference = _reference_profiles(682_401)
    positives = candidate.probability(reference[pattern])
    negatives = candidate.probability(np.vstack([values for name, values in reference.items() if name != pattern]))
    lower_positive = float(np.quantile(positives, 0.1))
    upper_negative = float(negatives.max())
    threshold = max(0.65, (lower_positive + upper_negative) / 2)
    correct_positive = positives >= threshold
    correct_negative = negatives < threshold
    accepted = lower_positive >= max(0.7, upper_negative + 0.1)
    return PatternTraining(
        name=pattern,
        model=PatternModel(candidate.weights, bias, threshold) if accepted else None,
        profile_count=profile_count,
        # Give both classes equal weight so a large negative class cannot inflate trust.
        trust_score=float((positives.mean() + (1 - negatives).mean()) / 2),
        validation_auc=float(roc_auc_score(
            np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))]),
            np.concatenate([positives, negatives]),
        )),
        validation_accuracy=float(np.concatenate([correct_positive, correct_negative]).mean()),
        validation_recall=float(correct_positive.mean()),
    )


def match_pattern(
    daily: pd.Series, before_day: pd.Timestamp, models: dict[str, PatternModel]
) -> tuple[str, float] | None:
    dates = pd.date_range(end=before_day.normalize() - pd.Timedelta(days=1), periods=WINDOW_DAYS)
    values = daily.reindex(dates).to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.max() <= 0:
        return None
    features = profile_features(values, dates.dayofweek.to_numpy())
    matches = []
    for name, model in models.items():
        probability = float(model.probability(features))
        if probability >= model.threshold:
            matches.append((name, probability))
    return max(matches, key=lambda item: item[1], default=None)
