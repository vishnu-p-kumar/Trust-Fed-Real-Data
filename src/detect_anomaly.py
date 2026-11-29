from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import build_feature_matrix
from utils.helpers import ensure_project_dirs, load_joblib, load_json


def score_anomalies(
    dataframe: pd.DataFrame,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> pd.DataFrame:
    paths = ensure_project_dirs()
    model_path = Path(model_path) if model_path else paths.isolation_forest
    metadata_path = Path(metadata_path) if metadata_path else paths.model_metadata

    metadata = load_json(metadata_path, default={}) or {}
    model = load_joblib(model_path)
    enriched, features = build_feature_matrix(dataframe, model_columns=metadata.get("feature_columns"))
    if features.empty:
        enriched["anomaly_score"] = pd.Series(dtype=float)
        enriched["is_anomaly"] = pd.Series(dtype=int)
        return enriched

    raw_anomaly_score = -model.score_samples(features)
    threshold = float(metadata.get("anomaly_threshold", raw_anomaly_score.mean() if len(raw_anomaly_score) else 0.0))
    # IsolationForest's score_samples output is an unbounded score, not a probability.
    # Map it to 0–1 severity so the trained alert threshold corresponds to 0.70.
    scale = max(abs(threshold) * 0.08, 0.01)
    threshold_logit = float(np.log(0.7 / 0.3))
    scaled_distance = np.clip((raw_anomaly_score - threshold) / scale + threshold_logit, -30.0, 30.0)
    enriched["anomaly_score"] = 1.0 / (1.0 + np.exp(-scaled_distance))
    enriched["is_anomaly"] = (enriched["anomaly_score"] >= 0.7).astype(int)
    return enriched
