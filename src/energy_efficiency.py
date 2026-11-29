from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calculate_efficiency_metrics(dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = dataframe.copy()
    if frame.empty:
        frame["efficiency_score"] = pd.Series(dtype=float)
        frame["wastage_flag"] = pd.Series(dtype=int)
        frame["estimated_losses_kwh"] = pd.Series(dtype=float)
        return frame

    expected_source = (
        frame["expected_consumption_kwh"]
        if "expected_consumption_kwh" in frame
        else frame["consumption_kwh"]
        if "consumption_kwh" in frame
        else pd.Series(0.0, index=frame.index, dtype=float)
    )
    consumed_source = (
        frame["consumption_kwh"]
        if "consumption_kwh" in frame
        else pd.Series(0.0, index=frame.index, dtype=float)
    )
    expected = pd.to_numeric(expected_source, errors="coerce").fillna(0.0)
    consumed = pd.to_numeric(consumed_source, errors="coerce").fillna(0.0).clip(lower=0.0)
    measured_power_factor = (
        pd.to_numeric(frame["power_factor"], errors="coerce")
        if "power_factor" in frame
        else pd.Series(np.nan, index=frame.index, dtype=float)
    )
    power_factor = measured_power_factor.fillna(1.0).clip(lower=0.0, upper=1.0)
    frame["power_factor_loss"] = (
        1.0 - measured_power_factor.clip(lower=0.0, upper=1.0)
    ).where(measured_power_factor.notna()).round(3)
    useful_energy = np.minimum(expected, consumed)
    total_energy = np.maximum(consumed, expected).replace(0.0, np.nan)
    frame["efficiency_score"] = ((useful_energy / total_energy) * power_factor).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["efficiency_score"] = (frame["efficiency_score"].clip(0.0, 1.0) * 100.0).round(2)
    frame["estimated_losses_kwh"] = (np.maximum(consumed - useful_energy, 0.0) + (1.0 - power_factor) * consumed).round(3)
    wastage_score = (
        pd.to_numeric(frame["wastage_score"], errors="coerce")
        if "wastage_score" in frame
        else pd.Series(0.0, index=frame.index, dtype=float)
    ).fillna(0.0)
    frame["wastage_flag"] = ((frame["efficiency_score"] < 72.0) | (wastage_score >= 0.25)).astype(int)
    return frame


def summarise_efficiency(dataframe: pd.DataFrame, limit: int = 20) -> dict[str, Any]:
    frame = dataframe if "efficiency_score" in dataframe.columns else calculate_efficiency_metrics(dataframe)
    if "power_factor_loss" not in frame:
        if "power_factor" in frame.columns:
            measured_power_factor = pd.to_numeric(frame["power_factor"], errors="coerce")
            frame = frame.copy()
            frame["power_factor_loss"] = (
                1.0 - measured_power_factor.clip(lower=0.0, upper=1.0)
            ).where(measured_power_factor.notna()).round(3)
        else:
            frame = frame.copy()
            frame["power_factor_loss"] = np.nan
    power_factor_loss = pd.to_numeric(frame["power_factor_loss"], errors="coerce")
    ranked = frame.sort_values(["wastage_flag", "efficiency_score"], ascending=[False, True]).head(limit)
    summary = {
        "low_efficiency": int((frame.get("wastage_flag", pd.Series(dtype=int)) == 1).sum()),
        "average_efficiency": round(float(frame.get("efficiency_score", pd.Series(dtype=float)).mean()), 2) if not frame.empty else 0.0,
        "estimated_losses_kwh": round(float(frame.get("estimated_losses_kwh", pd.Series(dtype=float)).sum()), 2) if not frame.empty else 0.0,
        "average_pf_loss": round(float(power_factor_loss.mean()), 3) if power_factor_loss.notna().any() else None,
        "meters_with_power_factor": int(power_factor_loss.notna().sum()),
    }
    return {
        "summary": summary,
        "records": ranked.replace({np.nan: None}).to_dict(orient="records"),
    }
