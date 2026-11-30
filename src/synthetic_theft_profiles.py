"""Shared daily energy profiles for the synthetic fleet and client samples."""

from datetime import date
import random


THEFT_PATTERNS = {
    "flatline": "Flatline",
    "alternate_day": "Alternate-day undercount",
    "block_dropout": "Multi-day dropout",
    "weekend_undercount": "Weekend undercount",
    "weekly_decline": "Recurring weekly decline",
}

PATTERN_DEMO_METERS = {
    "SIM-MTR-0003": "flatline",
    "SIM-MTR-0004": "alternate_day",
    "SIM-MTR-0007": "block_dropout",
    "SIM-MTR-0008": "weekend_undercount",
    "SIM-MTR-0009": "weekly_decline",
}


def legacy_decline_factor(progress: float) -> float:
    return max(0.02, 1.0 - 0.98 * progress)


def daily_energy_kwh(
    day: date, baseline: float, seed: int, pattern: str | None = None
) -> float:
    ordinal = day.toordinal()
    rng = random.Random(seed + 104729 * ordinal)
    weekday = day.weekday()
    normal = baseline * (0.91 if weekday >= 5 else 1.0) * rng.uniform(0.89, 1.11)
    if pattern == "flatline":
        return baseline * 0.63 * rng.uniform(0.994, 1.006)
    if pattern == "alternate_day":
        return normal * (0.16 if (ordinal + seed) % 2 else 1.0)
    if pattern == "block_dropout":
        return normal * (0.015 if (ordinal + seed) % 10 < 3 else 1.0)
    if pattern == "weekend_undercount":
        return normal * (0.18 if weekday >= 5 else 1.0)
    if pattern == "weekly_decline":
        return baseline * (1.12 - 0.15 * weekday) * rng.uniform(0.96, 1.04)
    return normal
