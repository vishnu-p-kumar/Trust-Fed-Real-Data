from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import sqlite3
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import Lock, Thread
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from inspector_dashboard import (
    assign_inspection_task,
    build_case_detail,
    complete_inspection_task,
    dashboard_payload,
    filter_predictions_for_area,
    filter_cases,
)
from inspector_manager import GMAIL_USERNAME_PATTERN, create_inspector, delete_inspector, get_all_inspectors
from login import SESSION_COOKIE_NAME, authenticate_user, create_session_token, decode_session_token, ensure_users_file, redirect_user
from src.alert_engine import dispatch_alerts, send_admin_telegram_summary, send_backend_status_message, send_client_account_message, send_client_welcome_message, send_inspector_welcome_message
from src.data_drift_monitor import generate_drift_report
from src.data_generator import (
    LiveTheftProfile,
    MeterProfile,
    build_meter_catalog,
    build_pole_hierarchy,
    generate_smart_meter_data,
    simulate_meter_series,
)
from src.demand_forecasting import forecast_horizons
from src.energy_efficiency import calculate_efficiency_metrics, summarise_efficiency
from src.explainable_ai import explain_prediction
from src.pole_monitoring import build_pole_catalog_from_meters, simulate_pole_energy
from src.pole_tamper_detector import detect_pole_tampering
from src.preprocess import (
    aggregate_region_consumption,
    aggregate_weather_impact,
    build_overview_snapshot,
    limit_theft_alerts,
    load_dataset,
    load_training_dataset,
    preprocess_frame,
)
from src.report_generator import generate_daily_report
from src.sample_outputs import export_sample_outputs
from src.risk_scoring import composite_risk_score, risk_distribution_by_area, risk_level_for, risk_payload, score_meter_risk
from src.spatial_analysis import build_theft_heatmap
from src.theft_detector import classify_meter_events
from src.federated.experiment import run_experiment
from src.federated import tenant_platform
from src.investigation.case_manager import CaseManager
from src.train_models import train_all_models
from src.sgcc_live_model import SGCCLiveTheftDetector, train_sgcc_live_model
from src.live_theft_patterns import (
    MAX_CSV_BYTES,
    PatternModel,
    PatternTraining,
    match_pattern,
    train_pattern,
)
from src.synthetic_theft_profiles import PATTERN_DEMO_METERS, THEFT_PATTERNS
from src.ceew_forecaster import CEEWConsumptionForecaster, train_ceew_forecaster
from src.transformer_forecasting import forecast_transformer_horizons
from src.weather_api import WeatherService
from utils.helpers import dataframe_to_sqlite, ensure_project_dirs, generation_config, load_json, records_for_json, to_builtin
from utils.helpers import AREA_COORDINATES


def _load_local_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_local_env()

SYNTHETIC_POLE_INSPECTION_METERS = {
    f"SIM-POLE-{pole_number:04d}": f"SIM-MTR-{pole_number * 6:04d}"
    for pole_number in range(1, 5)
}
# Distinct synthetic scenario confidence values are separate from model output.
SYNTHETIC_THEFT_DEMO_PROBABILITIES = {
    "SIM-MTR-0001": 0.972,
    "SIM-MTR-0002": 0.951,
}
SYNTHETIC_THEFT_DEMO_METER_IDS = set(SYNTHETIC_THEFT_DEMO_PROBABILITIES)
SYNTHETIC_MAX_THEFT_METERS = 4
CLIENT_THEFT_PATTERN_DETECTOR = "Client-trained daily consumption patterns"


class MeterReading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    meter_id: str = Field(..., examples=["M0512"])
    timestamp: str | None = None
    region: str = "Bengaluru"
    area: str
    latitude: float
    longitude: float
    voltage: float = Field(..., ge=150, le=300)
    current: float = Field(..., ge=0, le=10000)
    power: float = Field(..., ge=0, le=100000)
    consumption_kwh: float = Field(..., ge=0, le=100000)
    power_factor: float = Field(..., ge=0, le=1)
    temperature: float = Field(..., ge=-50, le=70)
    humidity: float = Field(..., ge=0, le=100)
    rainfall: float = Field(..., ge=0, le=1000)
    wind_speed: float = Field(..., ge=0, le=200)
    weather_condition: str
    expected_consumption_kwh: float | None = None
    wastage_score: float | None = None
    usage_profile: str = "residential"


class TelemetryReading(BaseModel):
    """One interval-energy reading from a physical meter or IoT gateway.

    consumption_kwh is the energy consumed during this interval, not a cumulative
    meter register. The server aggregates interval readings into daily kWh.
    """
    model_config = ConfigDict(extra="forbid")
    meter_id: str = Field(..., min_length=1, max_length=120)
    timestamp: str | None = None
    consumption_kwh: float = Field(..., ge=0, le=100000)
    voltage: float | None = Field(None, ge=0, le=500)
    current: float | None = Field(None, ge=0, le=10000)
    power: float | None = Field(None, ge=0, le=100000)
    power_factor: float | None = Field(None, ge=0, le=1)
    temperature: float | None = Field(None, ge=-50, le=70)
    humidity: float | None = Field(None, ge=0, le=100)
    rainfall: float | None = Field(None, ge=0, le=1000)
    wind_speed: float | None = Field(None, ge=0, le=200)
    weather_condition: str | None = None
    area: str = "Unassigned"
    region: str = "Unknown"
    latitude: float | None = None
    longitude: float | None = None
    source: str = "meter_telemetry"
    synthetic_daily_total: bool = False
    pole_id: str | None = None
    transformer_id: str | None = None
    usage_profile: str = "residential"


class ResearchExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(42, ge=0, le=2**31-1)
    clients: int = Field(8, ge=3, le=32)
    rounds: int = Field(5, ge=1, le=30)
    local_epochs: int = Field(2, ge=1, le=10)
    batch_size: int = Field(64, ge=8, le=512)
    learning_rate: float = Field(.12, gt=0, le=1)
    partition: str = Field("moderate", pattern="^(iid|moderate|severe)$")
    attack: str = Field("none", pattern="^(none|label_flip|scale|sign|slow|backdoor|gaussian|collusion|model_replacement|stale|low_slow|adaptive_mimic)$")
    malicious_fraction: float = Field(.25, ge=0, le=.45)
    attack_intensity: float = Field(4.0, gt=0, le=20)


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class ClientCreateRequest(BaseModel):
    organization: str = Field(..., min_length=2, max_length=160)
    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    username: str = Field(..., min_length=3, max_length=80)
    password: str = Field(..., min_length=10, max_length=256)
    region: str = Field("", max_length=100)
    location: str = Field("", max_length=160)
    telegram_chat_id: str = Field("", max_length=32, pattern=r"^$|-?\d{6,20}$")


class ClientLoginRequest(BaseModel):
    identifier: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class FederatedUpdateRequest(BaseModel):
    round_id: str = Field(..., min_length=3, max_length=80)
    weights: list[float] = Field(..., min_length=1, max_length=10000)
    bias: float
    sample_count: int = Field(..., ge=1, le=10_000_000)
    feature_columns: list[str] = Field(default_factory=lambda: ["voltage", "current", "power", "consumption_kwh", "power_factor"], min_length=1, max_length=500)
    poisoned_row_count: int = Field(0, ge=0, le=10_000_000)


class ClientDatasetMetadataRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    sha256: str = Field(..., min_length=64, max_length=64)
    row_count: int = Field(..., ge=1, le=100_000_000)
    feature_columns: list[str] = Field(..., min_length=1, max_length=500)
    label_column: str = Field(..., min_length=1, max_length=120)


class InspectorCreateRequest(BaseModel):
    name: str = Field(..., min_length=3)
    username: str = Field(..., min_length=16, max_length=40)
    password: str = Field(..., min_length=6)
    assigned_area: str = Field(..., min_length=2)
    chat_id: str = Field(..., min_length=6)

    @field_validator("username")
    @classmethod
    def validate_gmail_username(cls, value: str) -> str:
        username = value.strip().lower()
        if not GMAIL_USERNAME_PATTERN.fullmatch(username):
            raise ValueError("Enter a valid Gmail address with a 6-30 character account name.")
        return username


class AssignInspectionRequest(BaseModel):
    meter_id: str
    inspection_date: str
    inspection_time: str


class CompleteInspectionRequest(BaseModel):
    remarks: str = ""


def _prepare_request_frame(payload: MeterReading | list[MeterReading]) -> pd.DataFrame:
    records = payload if isinstance(payload, list) else [payload]
    rows: list[dict[str, Any]] = []
    for record in records:
        data = record.model_dump()
        if not data.get("timestamp"):
            data["timestamp"] = pd.Timestamp.utcnow().tz_localize(None).floor("h")
        data["expected_consumption_kwh"] = data.get("expected_consumption_kwh") or data["consumption_kwh"]
        if data.get("wastage_score") is None:
            expected = max(float(data["expected_consumption_kwh"]), 0.1)
            data["wastage_score"] = max((float(data["consumption_kwh"]) - expected) / expected, 0.0)
        rows.append(data)
    return preprocess_frame(pd.DataFrame(rows))


def _empty_forecast() -> dict[str, Any]:
    return {
        "next_hour": 0.0,
        "next_day": 0.0,
        "next_week": 0.0,
        "series": [],
        "lstm": {"next_hour": 0.0, "next_day": 0.0, "next_week": 0.0, "series": [], "model_type": "baseline"},
        "transformer": {"next_hour": 0.0, "next_day": 0.0, "next_week": 0.0, "series": [], "model_type": "baseline"},
        "ensemble": {"next_hour": 0.0, "next_day": 0.0, "next_week": 0.0},
        "comparison_series": {"lstm": [], "transformer": []},
    }


def _electrical_anomaly_score(reading: dict[str, Any]) -> float:
    """Return 0–1 electrical severity, normalized to the live alert limits."""
    voltage = pd.to_numeric(pd.Series([reading.get("voltage")]), errors="coerce").iloc[0]
    power_factor = pd.to_numeric(pd.Series([reading.get("power_factor")]), errors="coerce").iloc[0]
    scores = [0.0]
    if pd.notna(voltage):
        if float(voltage) < 180.0:
            scores.append(min(1.0, (180.0 - float(voltage)) / 30.0))
        elif float(voltage) > 260.0:
            scores.append(min(1.0, (float(voltage) - 260.0) / 40.0))
    if pd.notna(power_factor) and float(power_factor) < 0.65:
        scores.append(min(1.0, (0.65 - float(power_factor)) / 0.25))
    return round(max(scores), 4)


def _flatten_drift_report(report: dict[str, Any]) -> pd.DataFrame:
    quality = report.get("data_quality", {})
    concept = report.get("concept_drift", {})
    return pd.DataFrame(
        [
            {
                "generated_at": report.get("generated_at"),
                "method": report.get("method"),
                "drift_detected": int(bool(report.get("drift_detected"))),
                "current_missing_pct": quality.get("current_missing_pct", 0.0),
                "reference_missing_pct": quality.get("reference_missing_pct", 0.0),
                "issue_count": len(quality.get("issues", [])),
                "theft_rate_shift": concept.get("theft_rate_shift", 0.0),
                "prediction_rate_shift": concept.get("prediction_rate_shift", 0.0),
                "concept_drift_detected": int(bool(concept.get("detected"))),
            }
        ]
    )


def _sticky_theft_sort_key(frame: pd.DataFrame, meter_id: str | None) -> pd.Series:
    if not meter_id or frame.empty or "meter_id" not in frame.columns:
        return pd.Series(0, index=frame.index, dtype=int)
    return (frame["meter_id"].astype(str) == str(meter_id)).astype(int)


def _prioritize_sticky_meter(
    frame: pd.DataFrame,
    meter_id: str | None,
    sort_columns: list[str],
    ascending: list[bool] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return frame

    ordered = frame.copy()
    ordered["_sticky_theft_priority"] = _sticky_theft_sort_key(ordered, meter_id)
    sort_order = ["_sticky_theft_priority", *sort_columns]
    direction = [False, *(ascending if ascending is not None else [False] * len(sort_columns))]
    return ordered.sort_values(by=sort_order, ascending=direction).drop(columns="_sticky_theft_priority")


class SmartGridRuntime:
    def __init__(self) -> None:
        self.paths = ensure_project_dirs()
        self.weather_service = WeatherService()
        self.lock = Lock()
        self.telemetry_lock = Lock()
        self._health_payload_cache: dict[str, Any] | None = None
        self._health_payload_cached_at = 0.0
        self.update_interval = int(os.getenv("SMARTGRID_UPDATE_INTERVAL", "4"))
        self.telegram_status_interval = int(os.getenv("SMARTGRID_TELEGRAM_STATUS_INTERVAL", "60"))
        self.last_telegram_status_at: pd.Timestamp | None = None
        self.last_telegram_heatmap_generated_at = 0.0
        self.demo_mode = os.getenv("SMARTGRID_DEMO_MODE", "0") == "1"
        self.live_mode = not self.demo_mode
        self.sgcc_live_model_path = self.paths.model_dir / "sgcc_live_theft_model.pkl"
        self.sgcc_live_metadata_path = self.paths.model_dir / "sgcc_live_theft_metadata.json"
        self.live_detector: SGCCLiveTheftDetector | None = None
        self.theft_pattern_models: dict[str, PatternModel] = {}
        self.telemetry_history: dict[str, pd.DataFrame] = {}
        self.ceew_forecaster: CEEWConsumptionForecaster | None = None
        self.ceew_forecast_model_path = self.paths.model_dir / "ceew_consumption_forecaster.pkl"
        self.ceew_forecast_metadata_path = self.paths.model_dir / "ceew_consumption_forecaster_metadata.json"
        self.enable_periodic_reports = os.getenv(
            "SMARTGRID_ENABLE_PERIODIC_REPORTS",
            "0" if self.demo_mode else "1",
        ) == "1"
        self.simulation_source = pd.DataFrame()
        self.historical_frame = pd.DataFrame()
        self.coordinator_validation_frame = pd.DataFrame()
        self.latest_predictions = pd.DataFrame()
        self.prediction_buffer: deque[pd.DataFrame] = deque(maxlen=36)
        self.timeline: list[pd.Timestamp] = []
        self.cursor = 0
        self.current_timestamp: pd.Timestamp | None = None
        self.ws_clients: list[WebSocket] = []
        self.cached_forecast: dict[str, Any] = _empty_forecast()
        self.cached_drift_report: dict[str, Any] = {
            "generated_at": None,
            "method": "fallback",
            "drift_detected": False,
            "feature_drift": [],
            "concept_drift": {"detected": False},
            "data_quality": {"issues": []},
        }
        self.cached_alert_results: list[dict[str, Any]] = []
        self.sticky_theft_meter_id: str | None = None
        self.pole_catalog = pd.DataFrame()
        self.historical_pole_frame = pd.DataFrame()
        self.latest_pole_status = pd.DataFrame()
        self.recent_pole_status = pd.DataFrame()
        self.synthetic_incident_latches: dict[tuple[str, str], dict[str, Any]] = {}

    def _load_synthetic_incident_latches(self) -> None:
        with sqlite3.connect(self.paths.database) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS synthetic_incident_latches (
                    finding_type TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    meter_id TEXT NOT NULL,
                    probability REAL NOT NULL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    PRIMARY KEY (finding_type, subject_id)
                )"""
            )
            if os.getenv("SMARTGRID_SYNTHETIC_LIVE_METERS", "0") == "1":
                connection.execute(
                    "DELETE FROM synthetic_incident_latches WHERE active = 0 AND meter_id LIKE 'SIM-%'"
                )
            rows = connection.execute(
                "SELECT finding_type, subject_id, meter_id, probability, active, created_at, resolved_at FROM synthetic_incident_latches"
            ).fetchall()
            if os.getenv("SMARTGRID_SYNTHETIC_LIVE_METERS", "0") == "1":
                active_theft_rows = [
                    row for row in rows
                    if row[0] == "theft" and bool(row[4]) and str(row[2]).startswith("SIM-")
                ]
                active_theft_rows.sort(
                    key=lambda row: (
                        row[1] not in SYNTHETIC_THEFT_DEMO_METER_IDS,
                        str(row[5]),
                        str(row[1]),
                    )
                )
                excess_ids = [row[1] for row in active_theft_rows[SYNTHETIC_MAX_THEFT_METERS:]]
                if excess_ids:
                    resolved_at = pd.Timestamp.utcnow().tz_localize(None).isoformat()
                    placeholders = ",".join("?" for _ in excess_ids)
                    connection.execute(
                        "UPDATE synthetic_incident_latches SET active = 0, resolved_at = ? "
                        f"WHERE finding_type = 'theft' AND subject_id IN ({placeholders})",
                        [resolved_at, *excess_ids],
                    )
                    connection.commit()
                    rows = [
                        (*row[:4], 0, row[5], resolved_at) if row[0] == "theft" and row[1] in excess_ids else row
                        for row in rows
                    ]
                # Older demo code forced all four showcase poles to 0.9300.
                # Retire only those seeded values so fresh detector scores can
                # establish and report the actual pole probabilities.
                forced_pole_ids = [
                    row[1] for row in rows
                    if row[0] == "pole_tamper" and row[1] in SYNTHETIC_POLE_INSPECTION_METERS
                    and bool(row[4]) and np.isclose(float(row[3]), 0.93)
                ]
                if forced_pole_ids:
                    resolved_at = pd.Timestamp.utcnow().tz_localize(None).isoformat()
                    placeholders = ",".join("?" for _ in forced_pole_ids)
                    connection.execute(
                        "UPDATE synthetic_incident_latches SET active = 0, resolved_at = ? "
                        f"WHERE finding_type = 'pole_tamper' AND subject_id IN ({placeholders})",
                        [resolved_at, *forced_pole_ids],
                    )
                    connection.commit()
                    rows = [
                        (*row[:4], 0, row[5], resolved_at) if row[0] == "pole_tamper" and row[1] in forced_pole_ids else row
                        for row in rows
                    ]
        self.synthetic_incident_latches = {
            (row[0], row[1]): {
                "finding_type": row[0], "subject_id": row[1], "meter_id": row[2],
                "probability": float(row[3]), "active": bool(row[4]),
                "created_at": row[5], "resolved_at": row[6],
            }
            for row in rows
        }

    def _get_or_create_synthetic_latch(
        self, finding_type: str, subject_id: str, meter_id: str, probability: float
    ) -> dict[str, Any]:
        key = (finding_type, subject_id)
        existing = self.synthetic_incident_latches.get(key)
        if existing is not None:
            if not existing.get("active"):
                created_at = pd.Timestamp.utcnow().tz_localize(None).isoformat()
                existing.update({"meter_id": meter_id, "probability": float(probability), "active": True,
                                 "created_at": created_at, "resolved_at": None})
                with sqlite3.connect(self.paths.database) as connection:
                    connection.execute(
                        "UPDATE synthetic_incident_latches SET meter_id = ?, probability = ?, active = 1, created_at = ?, resolved_at = NULL "
                        "WHERE finding_type = ? AND subject_id = ?",
                        (meter_id, float(probability), created_at, finding_type, subject_id),
                    )
            return existing
        created_at = pd.Timestamp.utcnow().tz_localize(None).isoformat()
        record = {
            "finding_type": finding_type, "subject_id": subject_id, "meter_id": meter_id,
            "probability": float(probability), "active": True,
            "created_at": created_at, "resolved_at": None,
        }
        with sqlite3.connect(self.paths.database) as connection:
            connection.execute(
                "INSERT OR IGNORE INTO synthetic_incident_latches "
                "(finding_type, subject_id, meter_id, probability, active, created_at, resolved_at) VALUES (?, ?, ?, ?, 1, ?, NULL)",
                (finding_type, subject_id, meter_id, float(probability), created_at),
            )
            saved = connection.execute(
                "SELECT finding_type, subject_id, meter_id, probability, active, created_at, resolved_at "
                "FROM synthetic_incident_latches WHERE finding_type = ? AND subject_id = ?",
                (finding_type, subject_id),
            ).fetchone()
        record = {
            "finding_type": saved[0], "subject_id": saved[1], "meter_id": saved[2],
            "probability": float(saved[3]), "active": bool(saved[4]),
            "created_at": saved[5], "resolved_at": saved[6],
        }
        self.synthetic_incident_latches[key] = record
        return record

    def _set_synthetic_latch_probability(self, finding_type: str, subject_id: str, probability: float) -> None:
        latch = self.synthetic_incident_latches.get((finding_type, subject_id))
        if latch is None or not latch.get("active"):
            return
        value = float(np.clip(probability, 0.0, 0.99))
        latch["probability"] = value
        with sqlite3.connect(self.paths.database) as connection:
            connection.execute(
                "UPDATE synthetic_incident_latches SET probability = ? WHERE finding_type = ? AND subject_id = ? AND active = 1",
                (value, finding_type, subject_id),
            )

    def _apply_synthetic_scenarios(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            meter_id = str(record.get("meter_id", ""))
            synthetic = record.get("source") == "synthetic_live_demo"
            model_probability = float(record.get("model_theft_probability", record.get("theft_probability") or 0.0))
            if synthetic:
                record["model_theft_probability"] = model_probability
            record["theft_probability"] = model_probability if synthetic else record.get("theft_probability")

            theft_key = ("theft", meter_id)
            theft_latch = self.synthetic_incident_latches.get(theft_key)
            if synthetic and meter_id in SYNTHETIC_THEFT_DEMO_METER_IDS and record.get("status") == "Electricity Theft":
                theft_latch = self._get_or_create_synthetic_latch("theft", meter_id, meter_id, model_probability)
            if synthetic and meter_id in SYNTHETIC_THEFT_DEMO_METER_IDS and theft_latch and theft_latch.get("active"):
                # Preserve the incident classification until a completed inspection resolves it.
                record["status"] = "Electricity Theft"
                record["synthetic_finding_type"] = "theft"
                if meter_id in SYNTHETIC_THEFT_DEMO_PROBABILITIES:
                    # These two explicit demo incidents carry distinct scenario confidence values;
                    # retain the SGCC model's actual output separately for diagnostics.
                    record["theft_probability"] = SYNTHETIC_THEFT_DEMO_PROBABILITIES[meter_id]

            anomaly_key = ("anomaly", meter_id)
            anomaly_latch = self.synthetic_incident_latches.get(anomaly_key)
            anomaly_score = float(record.get("anomaly_score") or 0.0)
            anomaly_trigger = synthetic and anomaly_score >= 0.7
            if anomaly_trigger:
                anomaly_latch = self._get_or_create_synthetic_latch("anomaly", meter_id, meter_id, 0.93)
            record["is_anomaly"] = int(anomaly_score >= 0.7)
            record["electrical_anomaly"] = bool(anomaly_score >= 0.7)
            if anomaly_score >= 0.7 and record.get("status") != "Electricity Theft":
                record["status"] = "Anomaly"
            elif anomaly_score < 0.7 and record.get("status") == "Anomaly":
                record["status"] = "Normal"

            record["risk_score"] = composite_risk_score(
                record.get("theft_probability"),
                anomaly_score,
                record.get("voltage_irregularity"),
                record.get("power_factor_loss"),
                record.get("night_usage_ratio"),
            )
            record["risk_level"] = risk_level_for(record["risk_score"])

    def resolve_synthetic_incidents_for_meter(self, meter_id: str) -> None:
        meter_key = str(meter_id)
        resolved_at = pd.Timestamp.utcnow().tz_localize(None).isoformat()
        matching = [
            (key, value) for key, value in self.synthetic_incident_latches.items()
            if value.get("meter_id") == meter_key and value.get("active")
        ]
        if not matching:
            return
        with sqlite3.connect(self.paths.database) as connection:
            connection.execute(
                "UPDATE synthetic_incident_latches SET active = 0, resolved_at = ? WHERE meter_id = ? AND active = 1",
                (resolved_at, meter_key),
            )
        for key, value in matching:
            value["active"] = False
            value["resolved_at"] = resolved_at
            self.synthetic_incident_latches[key] = value

        with self.lock:
            if not self.latest_predictions.empty and "meter_id" in self.latest_predictions:
                mask = self.latest_predictions["meter_id"].astype(str) == meter_key
                for index in self.latest_predictions.index[mask]:
                    row = self.latest_predictions.loc[index]
                    active = [
                        item for item in self.synthetic_incident_latches.values()
                        if item.get("meter_id") == meter_key and item.get("active")
                    ]
                    anomaly_score = float(row.get("anomaly_score") or 0.0)
                    if any(item["finding_type"] == "anomaly" for item in active) and anomaly_score >= 0.7:
                        self.latest_predictions.loc[index, ["status", "is_anomaly", "electrical_anomaly"]] = ["Anomaly", 1, True]
                    else:
                        if row.get("status") == "Anomaly" and anomaly_score < 0.7:
                            self.latest_predictions.loc[index, "status"] = "Normal"
                        self.latest_predictions.loc[index, "is_anomaly"] = int(anomaly_score >= 0.7)
                        self.latest_predictions.loc[index, "electrical_anomaly"] = bool(anomaly_score >= 0.7)
                    if row.get("status") == "Electricity Theft" and pd.isna(row.get("theft_pattern")) and not any(
                        item["finding_type"] == "theft" and item.get("active")
                        for item in self.synthetic_incident_latches.values()
                        if item.get("meter_id") == meter_key
                    ):
                        probability = float(row.get("model_theft_probability", row.get("theft_probability")) or 0.0)
                        threshold = float(getattr(self.live_detector, "threshold", 1.0))
                        if probability < threshold:
                            self.latest_predictions.loc[index, "status"] = "Normal"
                    probability = float(row.get("theft_probability") or 0.0)
                    risk_score = composite_risk_score(
                        probability, anomaly_score, row.get("voltage_irregularity"),
                        row.get("power_factor_loss"), row.get("night_usage_ratio"),
                    )
                    self.latest_predictions.loc[index, "risk_score"] = risk_score
                    self.latest_predictions.loc[index, "risk_level"] = risk_level_for(risk_score)
            if not self.latest_pole_status.empty:
                pole_ids = [key[1] for key, value in matching if value.get("finding_type") == "pole_tamper"]
                mask = self.latest_pole_status["pole_id"].astype(str).isin(pole_ids)
                self.latest_pole_status.loc[mask, "tamper_flag"] = 0
                self.latest_pole_status.loc[mask, "tamper_probability"] = 0.1
        if not self.latest_predictions.empty:
            dataframe_to_sqlite(self.latest_predictions, "live_predictions")
        if not self.latest_pole_status.empty:
            dataframe_to_sqlite(self.latest_pole_status, "live_pole_status")

    def _build_forecast_payload(self) -> dict[str, Any]:
        lstm_forecast = forecast_horizons(metadata_path=self.paths.demand_metadata, model_path=self.paths.lstm_model)
        transformer_forecast = forecast_transformer_horizons(
            metadata_path=self.paths.transformer_metadata,
            model_path=self.paths.transformer_model,
        )
        return {
            **lstm_forecast,
            "lstm": lstm_forecast,
            "transformer": transformer_forecast,
            "ensemble": {
                "next_hour": round((lstm_forecast.get("next_hour", 0.0) + transformer_forecast.get("next_hour", 0.0)) / 2.0, 2),
                "next_day": round((lstm_forecast.get("next_day", 0.0) + transformer_forecast.get("next_day", 0.0)) / 2.0, 2),
                "next_week": round((lstm_forecast.get("next_week", 0.0) + transformer_forecast.get("next_week", 0.0)) / 2.0, 2),
            },
            "comparison_series": {
                "lstm": lstm_forecast.get("series", []),
                "transformer": transformer_forecast.get("series", []),
            },
        }

    def bootstrap(self) -> None:
        self._load_synthetic_incident_latches()
        if self.live_mode:
            self.theft_pattern_models = {}
            raw_sgcc = self.paths.root / "datasets" / "sgcc" / "raw" / "sgcc_data.csv"
            if not self.sgcc_live_model_path.exists() or not self.sgcc_live_metadata_path.exists():
                if not raw_sgcc.exists():
                    raise RuntimeError(
                        "SGCC raw dataset is missing. Add datasets/sgcc/raw/sgcc_data.csv "
                        "or explicitly enable demo mode with SMARTGRID_DEMO_MODE=1."
                    )
                train_sgcc_live_model(
                    raw_sgcc,
                    self.sgcc_live_model_path,
                    self.sgcc_live_metadata_path,
                    target_recall=float(os.getenv("SMARTGRID_SGCC_TARGET_RECALL", "0.40")),
                    windows_per_customer=int(os.getenv("SMARTGRID_SGCC_WINDOWS_PER_CUSTOMER", "1")),
                )
            self.live_detector = SGCCLiveTheftDetector(self.sgcc_live_model_path, self.sgcc_live_metadata_path)
            self.coordinator_validation_frame = _build_coordinator_validation_frame()
            ceew_sources = [
                self.paths.root / "datasets" / "ceew" / "raw" / "SM Cleaned Data MH Aggregated.csv",
                self.paths.root / "datasets" / "ceew" / "raw" / "SM Cleaned Data BR Aggregated.csv",
            ]
            if self.ceew_forecast_model_path.exists() and self.ceew_forecast_metadata_path.exists():
                self.ceew_forecaster = CEEWConsumptionForecaster(self.ceew_forecast_model_path, self.ceew_forecast_metadata_path)
            elif all(path.exists() for path in ceew_sources):
                try:
                    train_ceew_forecaster(ceew_sources, self.ceew_forecast_model_path, self.ceew_forecast_metadata_path)
                    self.ceew_forecaster = CEEWConsumptionForecaster(self.ceew_forecast_model_path, self.ceew_forecast_metadata_path)
                except Exception as error:
                    print(f"CEEW forecasting model unavailable: {error}", flush=True)
            self.historical_frame = pd.DataFrame()
            self.simulation_source = pd.DataFrame()
            self.timeline = []
            self.cursor = 0
            self.prediction_buffer.clear()
            self.latest_predictions = pd.DataFrame()
            self.current_timestamp = pd.Timestamp.utcnow().tz_localize(None)
            self.cached_forecast = {
                "status": "CEEW-trained next-day forecast is ready when a meter has at least seven valid daily readings." if self.ceew_forecaster else "CEEW forecast model unavailable; run scripts/train_ceew_forecaster.py.",
                "training_dataset": "CEEW Mathura and Bareilly daily aggregates",
                "forecast_task": "next-day consumption forecasting; not theft detection",
                "selected_forecaster": self.ceew_forecaster.selected_forecaster if self.ceew_forecaster else None,
                "meter_forecasts": [], "series": [],
            }
            self.cached_drift_report = {
                "generated_at": self.current_timestamp.isoformat(), "method": "live_telemetry_pending",
                "drift_detected": False, "feature_drift": [],
                "concept_drift": {"detected": False}, "data_quality": {"issues": []},
            }
            self.pole_catalog = pd.DataFrame()
            self.historical_pole_frame = pd.DataFrame()
            self.latest_pole_status = pd.DataFrame()
            self.recent_pole_status = pd.DataFrame()
            self.telemetry_history = {}
            # Restore recent live telemetry after an API restart.
            if self.paths.database.exists():
                with sqlite3.connect(self.paths.database) as connection:
                    exists = connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_telemetry_readings'"
                    ).fetchone()
                    if exists:
                        saved = pd.read_sql_query("SELECT * FROM live_telemetry_readings", connection)
                        if not saved.empty:
                            saved["timestamp"] = pd.to_datetime(saved["timestamp"], errors="coerce")
                            cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=365)
                            saved = saved.loc[saved["timestamp"] >= cutoff].dropna(subset=["timestamp"])
                            for meter_id, meter_frame in saved.groupby("meter_id"):
                                self.telemetry_history[str(meter_id)] = meter_frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            if self.telemetry_history:
                restored = []
                for meter_id, history in self.telemetry_history.items():
                    daily = history.assign(day=history["timestamp"].dt.floor("D")).groupby("day")["consumption_kwh"].sum(min_count=1)
                    latest = history.sort_values("timestamp").iloc[-1].to_dict()
                    score = self._live_theft_baseline(meter_id, latest.get("source"), daily)
                    restored.append(self._live_prediction_record(meter_id, latest, score))
                self._apply_synthetic_scenarios(restored)
                self.latest_predictions = self._limit_synthetic_baseline_alerts(pd.DataFrame(restored))
                if self.ceew_forecaster:
                    restored_forecasts = []
                    for meter_id, history in self.telemetry_history.items():
                        daily = history.assign(day=history["timestamp"].dt.floor("D")).groupby("day")["consumption_kwh"].sum(min_count=1)
                        forecast = self.ceew_forecaster.forecast_next_day(daily)
                        latest = history.sort_values("timestamp").iloc[-1]
                        restored_forecasts.append({"meter_id": meter_id, "area": latest.get("area", "Unassigned"), **forecast})
                    self.cached_forecast = self._live_forecast_payload(restored_forecasts)
                if not self.latest_predictions.empty and self.latest_predictions.get("pole_id", pd.Series(dtype=object)).notna().any():
                    self.pole_catalog = build_pole_catalog_from_meters(self.latest_predictions)
                    restored_energy = simulate_pole_energy(self.latest_predictions, pole_catalog=self.pole_catalog)
                    history_rows = pd.concat(list(self.telemetry_history.values()), ignore_index=True)
                    self.historical_pole_frame = simulate_pole_energy(history_rows, pole_catalog=self.pole_catalog)
                    self.latest_pole_status = detect_pole_tampering(
                        current_frame=restored_energy,
                        historical_frame=self.historical_pole_frame,
                    )
                    self.recent_pole_status = self.latest_pole_status.copy()
            return

        full_scale = os.getenv("SMARTGRID_FULL_SCALE", "0") == "1"
        config = generation_config(full_scale=full_scale)
        sample_path = self.paths.data_processed / "smart_meter_sample.csv"
        needs_regeneration = (
            not self.paths.dataset.exists()
            or not self.paths.live_dataset.exists()
            or not sample_path.exists()
            or not self.paths.meter_catalog.exists()
            or not self.paths.pole_catalog.exists()
        )
        if not needs_regeneration:
            with suppress(Exception):
                meter_catalog = pd.read_csv(self.paths.meter_catalog, usecols=["meter_id"])
                live_catalog = pd.read_csv(self.paths.live_dataset, usecols=["meter_id"])
                generation_summary = load_json(self.paths.data_processed / "generation_summary.json", default={}) or {}
                needs_regeneration = (
                    int(meter_catalog["meter_id"].nunique()) != int(config["num_meters"])
                    or int(live_catalog["meter_id"].nunique()) != int(config["simulation_meter_limit"])
                    or not generation_summary.get("live_theft_meter_ids")
                )

        if needs_regeneration:
            generate_smart_meter_data(**config)

        model_schema = load_json(self.paths.model_metadata, default={}) or {}
        stale_features = model_schema.get("feature_schema_version") != 2
        if stale_features or not all(
            [
                self.paths.isolation_forest.exists(),
                self.paths.random_forest.exists(),
                self.paths.xgboost_model.exists(),
                self.paths.model_metadata.exists(),
                self.paths.demand_metadata.exists(),
                self.paths.transformer_metadata.exists(),
            ]
        ):
            train_all_models(dataset_path=sample_path, max_rows=config["sample_rows"], forecast_epochs=4)

        self.historical_frame = load_training_dataset(max_rows=config["sample_rows"])
        if self.historical_frame.empty:
            self.historical_frame = load_dataset(self.paths.dataset, nrows=20000)
        dataframe_to_sqlite(self.historical_frame, "meter_readings")
        self.pole_catalog = pd.read_csv(self.paths.pole_catalog) if self.paths.pole_catalog.exists() else pd.DataFrame()
        self.historical_pole_frame = simulate_pole_energy(self.historical_frame, pole_catalog=self.pole_catalog)
        if not self.historical_pole_frame.empty:
            dataframe_to_sqlite(self.historical_pole_frame, "pole_energy_data")

        self.simulation_source = load_dataset(self.paths.live_dataset)
        if self.simulation_source.empty:
            self.simulation_source = self.historical_frame.sort_values("timestamp").reset_index(drop=True)

        self.timeline = sorted(self.simulation_source["timestamp"].drop_duplicates().tolist())
        self.cursor = 0
        self.prediction_buffer.clear()
        self.sticky_theft_meter_id = None
        self.latest_pole_status = pd.DataFrame()
        self.recent_pole_status = pd.DataFrame()
        self.cached_forecast = self._build_forecast_payload()
        self.advance_tick()

    def recent_predictions(self) -> pd.DataFrame:
        if not self.prediction_buffer:
            return self.latest_predictions.copy()
        return pd.concat(list(self.prediction_buffer), ignore_index=True)

    def refresh_downloadable_artifacts(
        self,
        output_dir: str | Path | None = None,
        *,
        artifact: str | None = None,
    ) -> dict[str, Path]:
        """Build one or all downloadable artifacts from the current meter snapshot."""
        with self.lock:
            latest = self.latest_predictions.copy()
            reference = self.historical_frame.copy() if artifact in (None, "drift_report") else pd.DataFrame()
            if "timestamp" in reference.columns:
                reference = reference.sort_values("timestamp").tail(3500)
            forecast = dict(self.cached_forecast)
        if latest.empty:
            raise HTTPException(status_code=503, detail="No current meter readings are available to generate reports.")
        destination = Path(output_dir) if output_dir is not None else self.paths.reports_dir
        destination.mkdir(parents=True, exist_ok=True)
        generated: dict[str, Path] = {}
        if artifact in (None, "daily_report"):
            generated["daily_report"] = generate_daily_report(
                latest, forecast=forecast, output_path=destination / "daily_energy_report.pdf"
            )
        if artifact in (None, "drift_report"):
            drift_path = destination / "drift_report.json"
            drift = generate_drift_report(reference_frame=reference, current_frame=latest.tail(1200), output_path=drift_path)
            with self.lock:
                self.cached_drift_report = drift
            generated["drift_report"] = drift_path
        if artifact in (None, "sample_overview"):
            sample_dir = destination / "sample_outputs"
            export_sample_outputs(latest, forecast=forecast, output_dir=sample_dir)
            generated["sample_overview"] = sample_dir / "overview_response.json"
        if artifact in (None, "heatmap"):
            generated["heatmap"] = build_theft_heatmap(
                latest,
                output_path=destination / "theft_heatmap.html",
                mirror_dashboard=output_dir is None,
            )
        return generated

    def advance_tick(self) -> None:
        if not self.timeline:
            return

        timestamp = self.timeline[self.cursor]
        current_frame = self.simulation_source.loc[self.simulation_source["timestamp"] == timestamp].copy()
        predictions = classify_meter_events(current_frame)
        if self.demo_mode:
            predictions = limit_theft_alerts(predictions, max_alerts=2)
        predictions = calculate_efficiency_metrics(score_meter_risk(predictions)).reset_index(drop=True)

        previous_recent = self.recent_predictions()
        recent = pd.concat([previous_recent, predictions], ignore_index=True) if not previous_recent.empty else predictions.copy()
        recent = recent.tail(5000).reset_index(drop=True)
        pole_status = detect_pole_tampering(
            current_frame=simulate_pole_energy(predictions, pole_catalog=self.pole_catalog),
            historical_frame=self.historical_pole_frame if not self.historical_pole_frame.empty else simulate_pole_energy(recent, pole_catalog=self.pole_catalog),
        )
        previous_poles = self.recent_pole_status.copy()
        recent_poles = pd.concat([previous_poles, pole_status], ignore_index=True) if not previous_poles.empty else pole_status.copy()
        recent_poles = recent_poles.tail(4000).reset_index(drop=True)

        forecast_payload = self._build_forecast_payload()

        reference_frame = self.historical_frame.sort_values("timestamp").tail(3500)
        drift_report = generate_drift_report(reference_frame=reference_frame, current_frame=recent.tail(1200))

        alert_results: list[dict[str, Any]] = []
        if os.getenv("SMARTGRID_ENABLE_ALERTS", "0") == "1":
            pole_alerts = pole_status.loc[pole_status["tamper_flag"] == 1, ["pole_id", "area", "tamper_probability"]].copy()
            theft_alerts = predictions.loc[predictions["status"] == "Electricity Theft"].copy()
            alert_frame = pd.concat(
                [
                    theft_alerts,
                    pole_alerts,
                ],
                ignore_index=True,
                sort=False,
            )
            heatmap_path = self.paths.reports_dir / "telegram_theft_heatmap.html"
            if not alert_frame.empty and time.monotonic() - self.last_telegram_heatmap_generated_at >= 300:
                try:
                    build_theft_heatmap(predictions, output_path=heatmap_path, mirror_dashboard=False)
                    os.environ["SMARTGRID_TELEGRAM_HEATMAP_PATH"] = str(heatmap_path)
                    self.last_telegram_heatmap_generated_at = time.monotonic()
                except Exception:
                    os.environ.pop("SMARTGRID_TELEGRAM_HEATMAP_PATH", None)
            alert_results = dispatch_alerts(alert_frame, limit=None)
            anomaly_count = int((predictions.get("status", pd.Series(index=predictions.index, dtype=object)) == "Anomaly").sum())
            admin_summary = {
                "timestamp": str(pd.Timestamp(timestamp)),
                "meters": int(predictions["meter_id"].nunique()) if "meter_id" in predictions else len(predictions),
                "theft": int((predictions.get("status", pd.Series(index=predictions.index, dtype=object)) == "Electricity Theft").sum()),
                "anomalies": anomaly_count,
                "pole_tamper": int((pole_status.get("tamper_flag", pd.Series(index=pole_status.index, dtype=int)) == 1).sum()),
                "areas": int(predictions.get("area", pd.Series(dtype=object)).nunique()),
            }
            try:
                alert_results.append(send_admin_telegram_summary(admin_summary))
            except Exception as error:
                alert_results.append({"provider": "telegram_admin", "status": "error", "detail": str(error)})

        with self.lock:
            self.current_timestamp = pd.Timestamp(timestamp)
            self.latest_predictions = predictions
            self.prediction_buffer.append(predictions.copy())
            self.cached_forecast = forecast_payload
            self.cached_drift_report = drift_report
            self.cached_alert_results = alert_results
            self.latest_pole_status = pole_status
            self.recent_pole_status = recent_poles

            dataframe_to_sqlite(self.latest_predictions, "live_predictions")
            if not self.latest_predictions.empty:
                dataframe_to_sqlite(self.latest_predictions, "live_prediction_events", if_exists="append")
            dataframe_to_sqlite(recent, "recent_predictions")
            dataframe_to_sqlite(self.latest_predictions, "risk_scores")
            dataframe_to_sqlite(self.latest_predictions, "efficiency_metrics")
            dataframe_to_sqlite(_flatten_drift_report(self.cached_drift_report), "drift_reports")
            dataframe_to_sqlite(recent_poles, "pole_energy_data")
            dataframe_to_sqlite(
                pole_status.loc[pole_status["tamper_flag"] == 1].reset_index(drop=True),
                "pole_tamper_events",
            )

            forecast_frames: list[pd.DataFrame] = []
            for model_name in ["lstm", "transformer"]:
                model_series = pd.DataFrame(self.cached_forecast.get(model_name, {}).get("series", []))
                if not model_series.empty:
                    model_series["model_name"] = model_name
                    forecast_frames.append(model_series)
            if forecast_frames:
                dataframe_to_sqlite(pd.concat(forecast_frames, ignore_index=True), "forecast_snapshots")
            if self.cursor % 3 == 0 and {"latitude", "longitude", "theft_probability"}.issubset(self.latest_predictions.columns):
                build_theft_heatmap(self.latest_predictions)
            report_columns = {"timestamp", "meter_id", "area", "consumption_kwh", "temperature"}
            if self.enable_periodic_reports and self.cursor % 6 == 0 and report_columns.issubset(recent.columns):
                generate_daily_report(recent, forecast=self.cached_forecast)

        self.cursor = (self.cursor + 1) % len(self.timeline)

    def _telegram_status_details(self) -> list[str]:
        with self.lock:
            latest = self.latest_predictions.copy()
            current_timestamp = self.current_timestamp
        theft_count = int((latest.get("status", pd.Series(dtype=object)) == "Electricity Theft").sum()) if not latest.empty else 0
        anomaly_count = int((latest.get("is_anomaly", pd.Series(dtype=int)) == 1).sum()) if not latest.empty else 0
        return [
            f"Current tick: {current_timestamp.isoformat() if current_timestamp is not None else 'not ready'}",
            f"Active meters: {int(latest['meter_id'].nunique()) if not latest.empty and 'meter_id' in latest.columns else 0}",
            f"Theft alerts: {theft_count}",
            f"Anomalies: {anomaly_count}",
        ]

    def send_telegram_status(self, title: str = "Smart Grid backend running", *, force: bool = False) -> dict[str, Any]:
        if os.getenv("SMARTGRID_ENABLE_ALERTS", "0") != "1":
            return {"provider": "telegram", "status": "skipped", "detail": "SMARTGRID_ENABLE_ALERTS is disabled."}

        now = pd.Timestamp.utcnow().tz_localize(None)
        if not force and self.last_telegram_status_at is not None:
            elapsed = (now - self.last_telegram_status_at).total_seconds()
            if elapsed < max(self.telegram_status_interval, 1):
                return {"provider": "telegram", "status": "throttled", "seconds_until_next": round(max(self.telegram_status_interval - elapsed, 0), 1)}

        try:
            result = send_backend_status_message(title, self._telegram_status_details())
        except Exception as error:
            result = {"provider": "telegram", "status": "error", "detail": str(error)}

        if result.get("status") == "sent":
            self.last_telegram_status_at = now
        print(f"Telegram backend status notification: {result}", flush=True)
        return result

    async def simulation_loop(self) -> None:
        while True:
            await asyncio.sleep(self.update_interval)
            if self.demo_mode:
                await asyncio.to_thread(self.advance_tick)
                await asyncio.to_thread(self.send_telegram_status)
            # In live mode, snapshots are driven by incoming telemetry; this loop
            # keeps connected dashboards refreshed without replaying synthetic data.
            await self.broadcast_snapshot()

    async def register_client(self, websocket: WebSocket) -> None:
        await websocket.accept()
        with self.lock:
            self.ws_clients.append(websocket)
        try:
            await websocket.send_json(self.snapshot_message())
        except WebSocketDisconnect:
            self.unregister_client(websocket)
            raise

    def unregister_client(self, websocket: WebSocket) -> None:
        with self.lock:
            self.ws_clients = [client for client in self.ws_clients if client is not websocket]

    def snapshot_message(self) -> dict[str, Any]:
        return to_builtin({
            "type": "live_tick",
            "overview": self.overview_payload(),
            "theft": self.theft_payload(),
            "weather": self.weather_payload(),
            "meters": self.meter_payload(limit=16),
            "risk": self.risk_scores_payload(limit=12),
            "efficiency": self.efficiency_payload(limit=10),
            "drift": self.drift_payload(),
            "forecast": self.forecast_payload(),
            "pole": self.pole_status_payload(limit=12),
        })

    async def broadcast_snapshot(self) -> None:
        # Snapshot assembly walks several fleet-wide analytics payloads; keep
        # that synchronous work off the event loop as well.
        payload = await run_in_threadpool(self.snapshot_message)
        disconnected: list[WebSocket] = []
        for client in list(self.ws_clients):
            try:
                await client.send_json(payload)
            except Exception:
                disconnected.append(client)
        for client in disconnected:
            self.unregister_client(client)

    def overview_payload(self) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_predictions.copy()
            recent = self.recent_predictions().copy()
            forecast = dict(self.cached_forecast)
            drift = dict(self.cached_drift_report)

        summary = build_overview_snapshot(latest)
        if not self.historical_frame.empty:
            summary["total_meters"] = int(self.historical_frame["meter_id"].nunique())
        if recent.empty:
            live_consumption = pd.DataFrame(columns=["timestamp", "total_consumption", "anomalies", "theft"])
        else:
            recent = recent.copy()
            if "consumption_kwh" not in recent.columns:
                recent["consumption_kwh"] = 0.0
            if "is_anomaly" not in recent.columns:
                recent["is_anomaly"] = 0
            if "status" not in recent.columns:
                recent["status"] = "Normal"
            live_consumption = (
                recent.groupby("timestamp", as_index=False)
                .agg(
                    total_consumption=("consumption_kwh", "sum"),
                    anomalies=("is_anomaly", "sum"),
                    theft=("status", lambda values: int((values == "Electricity Theft").sum())),
                )
                .sort_values("timestamp")
                .tail(24)
            )
        region_consumption = aggregate_region_consumption(latest)
        risk_distribution = risk_distribution_by_area(latest)

        return {
            "timestamp": self.current_timestamp.isoformat() if self.current_timestamp is not None else None,
            "summary": summary,
            "live_consumption": records_for_json(live_consumption),
            "region_consumption": records_for_json(region_consumption),
            "risk_distribution": records_for_json(risk_distribution),
            "forecast": forecast,
            "drift_detected": bool(drift.get("drift_detected", False)),
            "alert_results": self.cached_alert_results,
        }

    def meter_payload(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.lock:
            latest = self.latest_predictions.copy()
        preferred_columns = [
            "meter_id",
            "timestamp",
            "area",
            "region",
            "pole_id",
            "latitude",
            "longitude",
            "consumption_kwh",
            "power",
            "voltage",
            "power_factor",
            "anomaly_score",
            "theft_probability",
            "risk_score",
            "risk_level",
            "efficiency_score",
            "model_theft_probability",
            "theft_pattern",
            "synthetic_finding_type",
            "status",
        ]
        columns = [column for column in preferred_columns if column in latest.columns]
        return records_for_json(latest[columns].head(limit))

    def anomaly_payload(self, limit: int = 25) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_predictions.copy()
        if latest.empty or "is_anomaly" not in latest or "status" not in latest:
            return {"records": [], "count": 0, "summary": {"count": 0, "average_score": 0.0, "highest_score": 0.0, "impacted_areas": 0}}
        anomaly_frame = latest.loc[(latest["is_anomaly"] == 1) | (latest["status"] == "Anomaly")].copy()
        anomalies = (
            anomaly_frame
            .sort_values(["anomaly_score", "risk_score"], ascending=False)
            .head(limit)
        )
        return {
            "records": records_for_json(anomalies),
            "count": int(len(anomaly_frame)),
            "summary": {
                "count": int(len(anomaly_frame)),
                "average_score": round(float(anomaly_frame["anomaly_score"].mean()), 3) if not anomaly_frame.empty else 0.0,
                "highest_score": round(float(anomaly_frame["anomaly_score"].max()), 3) if not anomaly_frame.empty else 0.0,
                "impacted_areas": int(anomaly_frame["area"].dropna().nunique()) if "area" in anomaly_frame.columns else 0,
            },
        }

    def theft_payload(self, limit: int = 20) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_predictions.copy()
        if latest.empty or "status" not in latest:
            return {"records": [], "count": 0, "summary": {"count": 0, "average_risk_score": 0.0, "average_theft_probability": 0.0, "critical_areas": 0}, "heatmap_path": "./theft_heatmap.html"}
        theft_frame = latest.loc[latest["status"] == "Electricity Theft"].copy()
        display_frame = theft_frame if not theft_frame.empty else latest
        theft_records = _prioritize_sticky_meter(
            display_frame,
            self.sticky_theft_meter_id,
            [column for column in ["risk_score", "theft_probability"] if column in display_frame],
        ).head(limit).copy()
        theft_records = theft_records.drop(columns=["source", "model_theft_probability", "model_source"], errors="ignore")
        reasons: list[str] = []
        for _, row in theft_records.iterrows():
            pattern = row.get("theft_pattern")
            if pd.notna(pattern):
                reasons.append(f"The 30-day consumption history matched the client-trained {pattern.lower()} pattern.")
            else:
                reasons.append(explain_prediction(pd.DataFrame([row])).get("summary", ""))
        theft_records["reason"] = reasons

        summary_frame = theft_frame if not theft_frame.empty else theft_records
        return {
            "records": records_for_json(theft_records),
            "count": int(len(theft_frame)),
            "summary": {
                "count": int(len(theft_frame)),
                "average_risk_score": round(float(summary_frame["risk_score"].mean()), 2) if not summary_frame.empty else 0.0,
                "average_theft_probability": round(float(summary_frame["theft_probability"].mean()), 4) if not summary_frame.empty else 0.0,
                "critical_areas": int(theft_frame.loc[theft_frame["risk_score"] >= 80, "area"].dropna().nunique())
                if not theft_frame.empty and "area" in theft_frame.columns
                else 0,
            },
            "heatmap_path": "./theft_heatmap.html",
        }

    def weather_payload(self) -> dict[str, Any]:
        with self.lock:
            recent = self.recent_predictions().copy()
        weather = self.weather_service.current_weather_bundle(days=30)
        combined = pd.concat([self.historical_frame.tail(4000), recent], ignore_index=True)
        if combined.empty or not {"temperature", "consumption_kwh", "wastage_score", "area"}.issubset(combined.columns):
            return {"bands": [], "scatter": [], "live_weather": weather["current"],
                    "history": weather["history"], "history_status": weather,
                    "status": "Weather-impact analytics require weather-enriched telemetry; weather fields are optional in the live meter schema."}
        if "temperature_band" not in combined.columns:
            combined["temperature_band"] = pd.cut(
                pd.to_numeric(combined["temperature"], errors="coerce"),
                bins=[-10, 20, 26, 32, 50],
                labels=["cool", "mild", "warm", "hot"],
            ).astype(str)
        impact = aggregate_weather_impact(combined)
        scatter = combined[["temperature", "consumption_kwh", "wastage_score", "area"]].tail(240)
        return {
            "bands": records_for_json(impact),
            "scatter": records_for_json(scatter),
            "live_weather": weather["current"],
            "history": weather["history"],
            "history_status": weather,
        }

    def forecast_payload(self) -> dict[str, Any]:
        return self.cached_forecast

    def risk_scores_payload(self, limit: int = 25) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_predictions.copy()
        return risk_payload(latest, limit=limit)

    def efficiency_payload(self, limit: int = 20) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_predictions.copy()
        return summarise_efficiency(latest, limit=limit)

    def pole_status_payload(self, limit: int = 20) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_pole_status.copy()
            recent = self.recent_pole_status.copy()

        if latest.empty:
            return {"summary": {"pole_count": 0, "suspicious_poles": 0, "average_gap": 0.0, "max_tamper_probability": 0.0}, "records": [], "timeline": []}
        suspicious = latest.loc[latest.get("tamper_flag", pd.Series(dtype=int)) == 1].copy()
        pole_records = latest.sort_values(["tamper_flag", "tamper_probability", "energy_gap"], ascending=[False, False, False]).head(limit)
        return {
            "summary": {
                "pole_count": int(latest["pole_id"].nunique()) if not latest.empty and "pole_id" in latest.columns else 0,
                "suspicious_poles": int(suspicious["pole_id"].nunique()) if not suspicious.empty else 0,
                "average_gap": round(float(latest["energy_gap"].mean()), 3) if not latest.empty else 0.0,
                "max_tamper_probability": round(float(latest["tamper_probability"].max()), 4) if not latest.empty else 0.0,
            },
            "records": records_for_json(pole_records),
            "timeline": records_for_json(recent.sort_values("timestamp").tail(120)),
        }

    def pole_tamper_alerts_payload(self, limit: int = 20) -> dict[str, Any]:
        with self.lock:
            latest = self.latest_pole_status.copy()
        if latest.empty:
            return {"count": 0, "records": []}
        alerts = latest.loc[latest.get("tamper_flag", pd.Series(dtype=int)) == 1].copy()
        alerts = alerts.sort_values(["tamper_probability", "energy_gap"], ascending=False).head(limit).copy()
        if not alerts.empty:
            alerts["message"] = alerts.apply(
                lambda row: f"Pole {row['pole_id']} energy mismatch detected. Possible illegal connection.",
                axis=1,
            )
        return {
            "count": int(len(latest.loc[latest.get("tamper_flag", pd.Series(dtype=int)) == 1])) if not latest.empty else 0,
            "records": records_for_json(alerts),
        }

    def pole_energy_balance_payload(self, limit: int = 120) -> dict[str, Any]:
        with self.lock:
            recent = self.recent_pole_status.copy()
        if recent.empty:
            return {"records": [], "heatmap": []}
        balance = recent.sort_values("timestamp").tail(limit).copy()
        heatmap = (
            balance.groupby(["pole_id", "area"], as_index=False)
            .agg(
                avg_gap=("energy_gap", "mean"),
                avg_probability=("tamper_probability", "mean"),
                alert_count=("tamper_flag", "sum"),
            )
            .sort_values(["avg_probability", "avg_gap"], ascending=False)
            .reset_index(drop=True)
        )
        return {
            "records": records_for_json(balance),
            "heatmap": records_for_json(heatmap),
        }

    def drift_payload(self) -> dict[str, Any]:
        return to_builtin(self.cached_drift_report)

    def health_payload(self) -> dict[str, Any]:
        cached_at = time.monotonic()
        with self.lock:
            if self._health_payload_cache is not None and cached_at - self._health_payload_cached_at < 30.0:
                return dict(self._health_payload_cache)
            latest_predictions = self.latest_predictions.copy()
            telemetry_histories = list(self.telemetry_history.values())
        synthetic_meter_count = (
            int(latest_predictions.loc[latest_predictions["source"] == "synthetic_live_demo", "meter_id"].nunique())
            if not latest_predictions.empty and "source" in latest_predictions.columns else 0
        )
        synthetic_history_quality: list[tuple[int, int]] = []
        for history in telemetry_histories:
            if history.empty or "source" not in history.columns:
                continue
            synthetic_rows = history.loc[history["source"] == "synthetic_live_demo"]
            if synthetic_rows.empty:
                continue
            timestamps = pd.to_datetime(synthetic_rows["timestamp"], errors="coerce")
            values = pd.to_numeric(synthetic_rows["consumption_kwh"], errors="coerce")
            daily = pd.DataFrame({"day": timestamps.dt.floor("D"), "consumption_kwh": values}).dropna(subset=["day"])
            daily = daily.groupby("day")["consumption_kwh"].sum(min_count=1).sort_index()
            latest_day = daily.index.max()
            if pd.isna(latest_day):
                synthetic_history_quality.append((0, 0))
                continue
            window = daily.loc[latest_day - pd.Timedelta(days=29):latest_day]
            valid_days = int(window.notna().sum())
            history_days = int((latest_day - daily.index.min()).days + 1)
            synthetic_history_quality.append((valid_days, history_days))
        synthetic_min_valid_days = min((item[0] for item in synthetic_history_quality), default=0)
        synthetic_min_history_days = min((item[1] for item in synthetic_history_quality), default=0)
        expected_synthetic_meter_count = int(os.getenv("SMARTGRID_SYNTHETIC_METER_COUNT", "1500"))
        artifacts = {
            "sgcc_live_model": self.sgcc_live_model_path.exists(),
            "sgcc_live_metadata": self.sgcc_live_metadata_path.exists(),
            "sgcc_raw_dataset": (self.paths.root / "datasets" / "sgcc" / "raw" / "sgcc_data.csv").exists(),
            "ceew_forecast_model": self.ceew_forecast_model_path.exists(),
            "ceew_forecast_metadata": self.ceew_forecast_metadata_path.exists(),
            "ceew_processed_dataset": (self.paths.root / "datasets" / "ceew" / "processed").exists(),
            "synthetic_dataset": self.paths.dataset.exists(),
            "live_demo_dataset": self.paths.live_dataset.exists(),
            "heatmap": self.paths.map_path.exists(),
            "daily_report": self.paths.daily_report.exists(),
            "drift_report": self.paths.drift_report.exists(),
        }
        healthy = (
            artifacts["sgcc_live_model"] and artifacts["sgcc_live_metadata"]
            if self.live_mode else artifacts["synthetic_dataset"] and artifacts["live_demo_dataset"]
        )
        payload = {
            "status": "ok" if healthy else "degraded",
            "timestamp": pd.Timestamp.utcnow().tz_localize(None).isoformat(),
            "current_tick": self.current_timestamp.isoformat() if self.current_timestamp is not None else None,
            "websocket_clients": len(self.ws_clients),
            "demo_mode": self.demo_mode,
            "runtime_mode": "live_telemetry" if self.live_mode else "synthetic_demo",
            "model_source": "SGCC labelled benchmark" if self.live_mode else "synthetic demonstration data",
            "telemetry_meters_received": len(self.telemetry_history),
            "synthetic_telemetry_meters": synthetic_meter_count,
            "synthetic_meter_min_valid_days": synthetic_min_valid_days,
            "synthetic_meter_min_history_days": synthetic_min_history_days,
            "synthetic_meters_full_warmup": (
                synthetic_meter_count >= expected_synthetic_meter_count
                and synthetic_min_valid_days >= 30
                and synthetic_min_history_days >= 30
            ),
            "synthetic_active_findings": sum(1 for item in self.synthetic_incident_latches.values() if item.get("active")),
            "minimum_history_days": 30 if self.live_mode else None,
            "periodic_reports_enabled": self.enable_periodic_reports,
            "data_provenance": {
                "default_runtime_dataset": "SGCC-trained theft model + incoming meter telemetry" if self.live_mode else "synthetic demonstration data",
                "ceew_theft_labels_verified": False,
                "theft_score_is_proof": False,
            },
            "artifacts": artifacts,
        }
        with self.lock:
            self._health_payload_cache = payload
            self._health_payload_cached_at = time.monotonic()
        return payload

    def _live_theft_baseline(self, meter_id: str, source: str | None, daily: pd.Series) -> dict[str, Any]:
        score = self.live_detector.score_daily_history(daily)
        if source == "synthetic_live_demo" and meter_id in PATTERN_DEMO_METERS:
            # These five scenarios only raise theft through their uploaded classifier.
            return {
                **score,
                "status": "Normal" if score.get("ready") else "Insufficient History",
                "theft_probability": 0.0,
                "detection_model": CLIENT_THEFT_PATTERN_DETECTOR,
            }
        return score

    def _live_prediction_record(self, meter_id: str, latest: dict[str, Any], score: dict[str, Any]) -> dict[str, Any]:
        probability = score.get("theft_probability")
        status = str(score.get("status", "Insufficient History"))
        anomaly_score = float(score.get("anomaly_score", _electrical_anomaly_score(latest)))
        voltage = pd.to_numeric(pd.Series([latest.get("voltage")]), errors="coerce").iloc[0]
        power_factor = pd.to_numeric(pd.Series([latest.get("power_factor")]), errors="coerce").iloc[0]
        voltage_irregularity = min(1.0, abs(float(voltage) - 230.0) / 50.0) if pd.notna(voltage) else None
        power_factor_loss = max(0.0, min(1.0, 1.0 - float(power_factor))) if pd.notna(power_factor) else None
        risk_score = composite_risk_score(
            probability, anomaly_score, voltage_irregularity, power_factor_loss
        )
        risk_level = risk_level_for(risk_score) if probability is not None else "Pending"
        return {
            "meter_id": str(meter_id),
            "timestamp": pd.to_datetime(latest.get("timestamp"), errors="coerce"),
            "region": latest.get("region", "Unknown"),
            "area": latest.get("area", "Unassigned"),
            "source": latest.get("source", "meter_telemetry"),
            "pole_id": latest.get("pole_id"),
            "transformer_id": latest.get("transformer_id"),
            "latitude": latest.get("latitude"),
            "longitude": latest.get("longitude"),
            "consumption_kwh": float(latest.get("consumption_kwh", 0.0) or 0.0),
            "power": latest.get("power"),
            "voltage": latest.get("voltage"),
            "current": latest.get("current"),
            "power_factor": latest.get("power_factor"),
            "temperature": latest.get("temperature"),
            "humidity": latest.get("humidity"),
            "rainfall": latest.get("rainfall"),
            "wind_speed": latest.get("wind_speed"),
            "weather_condition": latest.get("weather_condition"),
            "theft_probability": float(probability) if probability is not None else None,
            "anomaly_score": anomaly_score,
            "voltage_irregularity": voltage_irregularity,
            "power_factor_loss": power_factor_loss,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "efficiency_score": (float(latest.get("power_factor")) * 100.0 if pd.notna(latest.get("power_factor")) else 0.0),
            "wastage_flag": int(pd.notna(latest.get("power_factor")) and float(latest.get("power_factor")) < 0.80),
            "estimated_losses_kwh": (float(latest.get("consumption_kwh", 0.0) or 0.0) * (1.0 - float(latest.get("power_factor"))) if pd.notna(latest.get("power_factor")) else 0.0),
            "wastage_score": max(0.0, 1.0 - float(latest.get("power_factor"))) if pd.notna(latest.get("power_factor")) else 0.0,
            "is_anomaly": int(status == "Anomaly"),
            "electrical_anomaly": bool(score.get("electrical_anomaly", False)),
            "status": status,
            "detection_model": score.get("detection_model") or (
                "SGCC 30-day consumption profile" if score.get("ready") else "warm-up / rule-based anomaly monitor"
            ),
            "history_days": int(score.get("history_days", 0)),
            "valid_days": int(score.get("valid_days", 0)),
            "required_history_days": int(score.get("required_history_days", 30)),
            "model_source": score.get("model_source", "SGCC labelled benchmark"),
            "next_day_forecast_kwh": (score.get("forecast") or {}).get("predicted_consumption_kwh"),
            "forecast_source": (score.get("forecast") or {}).get("training_dataset"),
        }

    @staticmethod
    def _limit_synthetic_baseline_alerts(predictions: pd.DataFrame) -> pd.DataFrame:
        if predictions.empty:
            return predictions
        synthetic = predictions["source"].eq("synthetic_live_demo")
        baseline = synthetic & predictions.get("theft_pattern", pd.Series(None, index=predictions.index)).isna()
        capped = limit_theft_alerts(
            predictions.loc[baseline], max_alerts=SYNTHETIC_MAX_THEFT_METERS, preferred_meter_id="SIM-MTR-0001"
        )
        return pd.concat([capped, predictions.loc[~baseline]]).sort_index()

    @staticmethod
    def _apply_theft_pattern(
        record: dict[str, Any], daily: pd.Series, models: dict[str, PatternModel],
    ) -> None:
        if not models or record.get("source") != "synthetic_live_demo":
            return
        expected = PATTERN_DEMO_METERS.get(str(record["meter_id"]))
        if expected is not None:
            if expected not in models:
                return
            models = {expected: models[expected]}
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        cutoff = min(today, daily.index[-1] + pd.Timedelta(days=1))
        match = match_pattern(daily, cutoff, models)
        if match is None:
            return
        pattern, probability = match
        risk = composite_risk_score(
            probability, record.get("anomaly_score"), record.get("voltage_irregularity"), record.get("power_factor_loss")
        )
        record.update(
            status="Electricity Theft",
            theft_pattern=THEFT_PATTERNS[pattern],
            theft_probability=probability,
            detection_model=CLIENT_THEFT_PATTERN_DETECTOR,
            risk_score=risk,
            risk_level=risk_level_for(risk),
        )

    def _rescore_theft_patterns(
        self, predictions: pd.DataFrame, models: dict[str, PatternModel]
    ) -> pd.DataFrame:
        if not models or predictions.empty:
            return predictions
        rows = predictions.to_dict(orient="records")
        for row in rows:
            if row.get("source") != "synthetic_live_demo":
                continue
            history = self.telemetry_history.get(str(row["meter_id"]))
            if history is None or history.empty:
                continue
            daily = history.groupby(history["timestamp"].dt.floor("D"))["consumption_kwh"].sum(min_count=1)
            if pd.notna(row.get("theft_pattern")):
                base = self._live_theft_baseline(str(row["meter_id"]), row.get("source"), daily)
                row["theft_pattern"] = None
                row["status"] = base.get("status", "Insufficient History")
                row["theft_probability"] = base.get("theft_probability")
                row.pop("model_theft_probability", None)
                row["detection_model"] = base.get("detection_model") or (
                    "SGCC 30-day consumption profile" if base.get("ready") else "warm-up / rule-based anomaly monitor"
                )
                self._apply_synthetic_scenarios([row])
            self._apply_theft_pattern(row, daily, models)
        return pd.DataFrame(rows)

    def record_theft_pattern_training(
        self, client_id: str, filename: str, sha256: str, result: PatternTraining,
    ) -> str:
        with self.telemetry_lock:
            if result.model is not None:
                models = {**self.theft_pattern_models, result.name: result.model}
                with self.lock:
                    predictions = self.latest_predictions.copy()
                rescored = self._limit_synthetic_baseline_alerts(self._rescore_theft_patterns(predictions, models))
            event_id = tenant_platform.record_live_pattern_trust(
                client_id, filename, sha256, result.name, accepted=result.model is not None,
                score=result.trust_score, validation_auc=result.validation_auc, validation_accuracy=result.validation_accuracy,
            )
            if result.model is not None:
                with self.lock:
                    self.theft_pattern_models = models
                    self.latest_predictions = rescored
            return event_id

    def _live_forecast_payload(self, meter_forecasts: list[dict[str, Any]]) -> dict[str, Any]:
        ready = [item for item in meter_forecasts if item.get("ready") and item.get("predicted_consumption_kwh") is not None]
        area_totals: dict[str, float] = {}
        for item in ready:
            area = str(item.get("area") or "Unassigned")
            area_totals[area] = area_totals.get(area, 0.0) + float(item["predicted_consumption_kwh"])
        next_day = float(sum(float(item["predicted_consumption_kwh"]) for item in ready))
        selected = self.ceew_forecaster.selected_forecaster if self.ceew_forecaster else "unavailable"
        summary = {
            "ready": bool(ready), "model_type": f"CEEW {selected}",
            "next_hour": round(next_day / 24.0, 2), "next_day": round(next_day, 2),
            "next_week": round(next_day * 7.0, 2), "series": [],
        }
        return {
            **summary,
            "status": "Next-day CEEW forecasts are available for meters with seven daily readings; hourly and weekly values are simple averages/extrapolations.",
            "training_dataset": "CEEW Mathura and Bareilly daily aggregates",
            "forecast_task": "next-day consumption forecasting; not theft detection",
            "selected_forecaster": selected, "ready_meter_count": len(ready),
            "area_forecasts": [{"area": area, "predicted_consumption_kwh": round(value, 2)} for area, value in sorted(area_totals.items())],
            "meter_forecasts": meter_forecasts, "ensemble": summary,
            "lstm": {**summary, "model_type": "Not used in live mode"},
            "transformer": {**summary, "model_type": "Not used in live mode"},
            "comparison_series": {"lstm": [], "transformer": []},
        }

    def _dispatch_live_notifications(self, incoming_predictions: pd.DataFrame) -> None:
        if os.getenv("SMARTGRID_ENABLE_ALERTS", "0") != "1":
            return
        with self.lock:
            fleet = self.latest_predictions.copy()
            poles = self.latest_pole_status.copy()
            timestamp = self.current_timestamp
        thefts = incoming_predictions.loc[
            incoming_predictions.get("status", pd.Series(index=incoming_predictions.index, dtype=object)) == "Electricity Theft"
        ].copy()
        pole_alerts = poles.loc[
            pd.to_numeric(poles.get("tamper_flag", pd.Series(0, index=poles.index)), errors="coerce").fillna(0).eq(1)
        ].copy() if not poles.empty else pd.DataFrame()
        alert_frame = pd.concat([thefts, pole_alerts], ignore_index=True, sort=False)
        summary = {
            "timestamp": timestamp.isoformat() if timestamp is not None else "Live",
            "meters": int(fleet["meter_id"].nunique()) if not fleet.empty and "meter_id" in fleet else len(fleet),
            "theft": int((fleet.get("status", pd.Series(index=fleet.index, dtype=object)) == "Electricity Theft").sum()),
            "anomalies": int((fleet.get("status", pd.Series(index=fleet.index, dtype=object)) == "Anomaly").sum()),
            "pole_tamper": len(pole_alerts),
            "areas": int(fleet.get("area", pd.Series(dtype=object)).nunique()),
        }
        try:
            results = dispatch_alerts(alert_frame, limit=None) if not alert_frame.empty else []
            results.append(send_admin_telegram_summary(summary))
        except Exception as error:
            results = [{"provider": "telegram", "status": "error", "detail": str(error)}]
        with self.lock:
            self.cached_alert_results = results
        print(f"Live Telegram notification results: {results}", flush=True)

    def ingest_telemetry_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        with self.telemetry_lock:
            return self._ingest_telemetry_records(records)

    def _ingest_telemetry_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if self.live_detector is None:
            if not self.sgcc_live_model_path.exists() or not self.sgcc_live_metadata_path.exists():
                raise RuntimeError("SGCC live model is not loaded. Start the API bootstrap or train the SGCC live model.")
            self.live_detector = SGCCLiveTheftDetector(self.sgcc_live_model_path, self.sgcc_live_metadata_path)
        if not records:
            raise ValueError("At least one telemetry reading is required.")
        frame = pd.DataFrame(records).copy()
        if "timestamp" not in frame:
            frame["timestamp"] = pd.Timestamp.utcnow().tz_localize(None)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dt.tz_convert(None)
        frame["meter_id"] = frame["meter_id"].astype(str)
        frame["consumption_kwh"] = pd.to_numeric(frame["consumption_kwh"], errors="coerce")
        frame = frame.dropna(subset=["timestamp", "meter_id", "consumption_kwh"])
        if frame.empty:
            raise ValueError("No valid telemetry readings were provided.")
        if (frame["consumption_kwh"] < 0).any():
            raise ValueError("consumption_kwh must be non-negative interval energy.")
        synthetic_batch = "source" in frame and frame["source"].eq("synthetic_live_demo").all()
        synthetic_backfill = synthetic_batch and pd.to_datetime(frame["timestamp"]).max() < pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(hours=1)
        if not synthetic_batch:
            dataframe_to_sqlite(frame, "live_telemetry_readings", if_exists="append", db_path=self.paths.database)
        results = []
        pattern_histories = {}
        meter_forecasts = []
        synthetic_daily_updates = []
        for meter_id, incoming in frame.groupby("meter_id", sort=False):
            previous = self.telemetry_history.get(str(meter_id), pd.DataFrame())
            if synthetic_batch and not previous.empty and "synthetic_daily_total" in incoming:
                totals = incoming.loc[incoming["synthetic_daily_total"].eq(True), "timestamp"].dt.floor("D")
                previous = previous.loc[~previous["timestamp"].dt.floor("D").isin(totals)]
            combined = pd.concat([previous, incoming], ignore_index=True) if not previous.empty else incoming.copy()
            combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
            combined = combined.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            if synthetic_batch:
                combined["_day"] = combined["timestamp"].dt.floor("D")
                daily_energy = combined.groupby("_day")["consumption_kwh"].sum(min_count=1)
                daily_history = combined.drop_duplicates("_day", keep="last").set_index("_day").sort_index()
                daily_history["consumption_kwh"] = daily_energy.reindex(daily_history.index)
                combined = daily_history.reset_index(drop=True).tail(45).reset_index(drop=True)
                updated_days = pd.to_datetime(incoming["timestamp"], errors="coerce").dt.floor("D").dt.strftime("%Y-%m-%d").unique()
                synthetic_daily_updates.append(combined.loc[pd.to_datetime(combined["timestamp"]).dt.strftime("%Y-%m-%d").isin(updated_days)].copy())
            else:
                combined = combined.loc[combined["timestamp"] >= combined["timestamp"].max() - pd.Timedelta(days=365)].tail(20000).reset_index(drop=True)
            self.telemetry_history[str(meter_id)] = combined
            daily = combined.assign(day=combined["timestamp"].dt.floor("D")).groupby("day")["consumption_kwh"].sum(min_count=1)
            latest = incoming.sort_values("timestamp").iloc[-1].to_dict() if synthetic_batch else combined.iloc[-1].to_dict()
            score = self._live_theft_baseline(str(meter_id), latest.get("source"), daily)
            forecast = self.ceew_forecaster.forecast_next_day(daily) if self.ceew_forecaster else {"ready": False, "reason": "CEEW forecast model is unavailable."}
            score = {**score, "forecast": forecast}
            model_probability = score.get("theft_probability")
            if score.get("ready") and model_probability is not None:
                calibrated_threshold = float(score.get("threshold", getattr(self.live_detector, "threshold", 0.5)))
                score.setdefault(
                    "status",
                    "Electricity Theft" if float(model_probability) >= calibrated_threshold else "Normal",
                )
            if forecast.get("ready"):
                meter_forecasts.append({"meter_id": str(meter_id), "area": latest.get("area", "Unassigned"), **forecast})
            # Immediate electrical-quality checks operate before the 30-day
            # classifier warm-up. They are explicitly NOT labelled as theft.
            voltage = pd.to_numeric(pd.Series([latest.get("voltage")]), errors="coerce").iloc[0]
            power_factor = pd.to_numeric(pd.Series([latest.get("power_factor")]), errors="coerce").iloc[0]
            electrical_anomaly_score = _electrical_anomaly_score(latest)
            electrical_anomaly = electrical_anomaly_score >= 0.7
            score = {**score, "anomaly_score": electrical_anomaly_score, "electrical_anomaly": electrical_anomaly}
            if electrical_anomaly and score.get("status") != "Electricity Theft":
                score = {**score, "status": "Anomaly", "electrical_anomaly": True}
            results.append(self._live_prediction_record(str(meter_id), latest, score))
            if synthetic_batch and self.theft_pattern_models:
                pattern_histories[str(meter_id)] = daily
        if not synthetic_backfill:
            self._apply_synthetic_scenarios(results)
        for record in results:
            if record["meter_id"] in pattern_histories:
                self._apply_theft_pattern(record, pattern_histories[record["meter_id"]], self.theft_pattern_models)
        predictions = pd.DataFrame(results)
        incoming_meter_ids = set(frame["meter_id"].astype(str))
        with self.lock:
            if not self.latest_predictions.empty:
                retained = self.latest_predictions.loc[~self.latest_predictions["meter_id"].astype(str).isin(predictions["meter_id"].astype(str))]
                predictions = pd.concat([retained, predictions], ignore_index=True)
            if synthetic_batch:
                predictions = self._limit_synthetic_baseline_alerts(predictions)
            incoming_predictions = predictions.loc[
                predictions["meter_id"].astype(str).isin(incoming_meter_ids)
            ].copy()
            self.latest_predictions = predictions
            self.current_timestamp = pd.to_datetime(frame["timestamp"]).max()
            if not synthetic_backfill:
                self.prediction_buffer.append(incoming_predictions.copy())
            if synthetic_batch:
                forecasts_by_meter = {
                    str(item["meter_id"]): item
                    for item in self.cached_forecast.get("meter_forecasts", [])
                    if item.get("meter_id") is not None
                }
                forecasts_by_meter.update({str(item["meter_id"]): item for item in meter_forecasts})
                meter_forecasts = list(forecasts_by_meter.values())
            self.cached_forecast = self._live_forecast_payload(meter_forecasts)
        if synthetic_batch and synthetic_daily_updates:
            daily_updates = pd.concat(synthetic_daily_updates, ignore_index=True).drop_duplicates(["meter_id", "timestamp"], keep="last")
            if not daily_updates.empty:
                with sqlite3.connect(self.paths.database) as connection:
                    exists = connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_telemetry_readings'"
                    ).fetchone() is not None
                    if exists:
                        for day, day_frame in daily_updates.groupby(pd.to_datetime(daily_updates["timestamp"]).dt.strftime("%Y-%m-%d")):
                            meter_ids = day_frame["meter_id"].astype(str).unique().tolist()
                            placeholders = ",".join("?" for _ in meter_ids)
                            connection.execute(
                                f"DELETE FROM live_telemetry_readings WHERE source = ? AND date(timestamp) = ? AND meter_id IN ({placeholders})",
                                ["synthetic_live_demo", day, *meter_ids],
                            )
                        connection.commit()
                dataframe_to_sqlite(daily_updates, "live_telemetry_readings", if_exists="append", db_path=self.paths.database)
        dataframe_to_sqlite(incoming_predictions, "live_predictions", db_path=self.paths.database)
        if not synthetic_batch:
            dataframe_to_sqlite(incoming_predictions, "live_prediction_events", if_exists="append", db_path=self.paths.database)

        if not synthetic_backfill:
            with self.lock:
                pole_meters = self.latest_predictions.copy()
                previous_poles = self.recent_pole_status.copy()
            if not pole_meters.empty and pole_meters.get("pole_id", pd.Series(dtype=object)).notna().any():
                pole_catalog = build_pole_catalog_from_meters(pole_meters)
                pole_energy = simulate_pole_energy(pole_meters, pole_catalog=pole_catalog)
                history_rows = pd.concat(list(self.telemetry_history.values()), ignore_index=True) if self.telemetry_history else pole_meters
                historical_pole_energy = simulate_pole_energy(history_rows, pole_catalog=pole_catalog)
                pole_status = detect_pole_tampering(
                    current_frame=pole_energy,
                    historical_frame=historical_pole_energy,
                )
                if synthetic_batch:
                    for pole_index, pole in pole_status.iterrows():
                        pole_id = str(pole["pole_id"])
                        detector_probability = float(pole.get("tamper_probability", 0.0) or 0.0)
                        latch = self.synthetic_incident_latches.get(("pole_tamper", pole_id))
                        if int(pole.get("tamper_flag", 0)) == 1 and (latch is None or not latch.get("active")):
                            connected_meters = str(pole.get("connected_meters") or pole_id).split("|")
                            latch = self._get_or_create_synthetic_latch(
                                "pole_tamper", pole_id, connected_meters[0], detector_probability
                            )
                        if latch is not None and latch.get("active"):
                            # Keep the finding latched until inspection, while
                            # showing the detector's current evidence score.
                            self._set_synthetic_latch_probability("pole_tamper", pole_id, detector_probability)
                            pole_status.loc[pole_index, "tamper_flag"] = 1
                            pole_status.loc[pole_index, "tamper_probability"] = detector_probability
                else:
                    for pole_index, pole in pole_status.iterrows():
                        pole_id = str(pole["pole_id"])
                        latch = self.synthetic_incident_latches.get(("pole_tamper", pole_id))
                        if int(pole.get("tamper_flag", 0)) == 1 and latch is None:
                            connected_meters = str(pole.get("connected_meters") or pole_id).split("|")
                            latch = self._get_or_create_synthetic_latch(
                                "pole_tamper", pole_id, connected_meters[0], float(pole.get("tamper_probability", 0.0))
                            )
                        if latch is not None:
                            pole_status.loc[pole_index, "tamper_flag"] = int(latch["active"])
                            if latch["active"]:
                                pole_status.loc[pole_index, "tamper_probability"] = max(
                                    float(pole.get("tamper_probability", 0.0)), float(latch.get("probability", 0.0))
                                )
                with self.lock:
                    self.pole_catalog = pole_catalog
                    self.historical_pole_frame = historical_pole_energy
                    self.latest_pole_status = pole_status
                    recent_poles = pd.concat([previous_poles, pole_status], ignore_index=True) if not previous_poles.empty else pole_status.copy()
                    self.recent_pole_status = recent_poles.tail(4000).reset_index(drop=True)
                dataframe_to_sqlite(pole_status, "live_pole_status", db_path=self.paths.database)
        with self.lock:
            self._health_payload_cache = None
        if not synthetic_backfill and os.getenv("SMARTGRID_ENABLE_ALERTS", "0") == "1":
            Thread(
                target=self._dispatch_live_notifications,
                args=(incoming_predictions,),
                name="live-telegram-notifications",
                daemon=True,
            ).start()
        return {"accepted_readings": int(len(frame)), "meters_scored": int(len(results)),
                "results": records_for_json(incoming_predictions),
                "model_source": "SGCC labelled benchmark", "live_mode": True}

    def predict_payload(self, payload: MeterReading | list[MeterReading]) -> list[dict[str, Any]]:
        request_frame = _prepare_request_frame(payload)
        if self.live_mode:
            result = self.ingest_telemetry_records(request_frame.to_dict(orient="records"))
            return result["results"]
        predictions = calculate_efficiency_metrics(score_meter_risk(classify_meter_events(request_frame)))
        responses: list[dict[str, Any]] = []
        for _, row in predictions.iterrows():
            explanation = explain_prediction(pd.DataFrame([row]))
            responses.append(
                {
                    "meter_id": row["meter_id"],
                    "region": row["region"],
                    "area": row["area"],
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "status": row["status"],
                    "theft_probability": round(float(row["theft_probability"]), 4),
                    "anomaly_score": round(float(row["anomaly_score"]), 4),
                    "risk_score": round(float(row["risk_score"]), 2),
                    "risk_level": row["risk_level"],
                    "efficiency_score": round(float(row["efficiency_score"]), 2),
                    "reason": explanation.get("reason", []),
                }
            )
        return responses


runtime = SmartGridRuntime()


def _current_user(request: Request) -> dict[str, Any] | None:
    return decode_session_token(request.cookies.get(SESSION_COOKIE_NAME))


def _require_user(request: Request) -> dict[str, Any]:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def _require_role(request: Request, role: str) -> dict[str, Any]:
    user = _require_user(request)
    if user.get("role") != role:
        raise HTTPException(status_code=403, detail=f"{role.title()} access required.")
    return user


def _runtime_predictions() -> pd.DataFrame:
    return runtime.latest_predictions.copy() if not runtime.latest_predictions.empty else pd.DataFrame()


def _available_inspection_areas() -> list[str]:
    sources: list[pd.Series] = []
    if not runtime.latest_predictions.empty and "area" in runtime.latest_predictions.columns:
        sources.append(runtime.latest_predictions["area"])
    if not runtime.historical_frame.empty and "area" in runtime.historical_frame.columns:
        sources.append(runtime.historical_frame["area"])
    if sources:
        values = pd.concat(sources, ignore_index=True).dropna().astype(str).str.strip()
        unique_values = sorted({value for value in values if value})
        if unique_values:
            return unique_values
    return sorted(AREA_COORDINATES.keys())


def _inspector_payload_for_request(
    request: Request,
    *,
    detection_class: str | None = None,
    risk_level: str | None = None,
    location: str | None = None,
    status: str | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    user = _require_role(request, "inspector")
    assigned_area = str(user.get("assigned_area") or "").strip() or None
    scoped_predictions = _runtime_predictions()
    scoped_history = runtime.historical_frame.copy()
    pole_tamper_records = runtime.pole_tamper_alerts_payload(limit=500).get("records", [])
    payload = dashboard_payload(
        latest_predictions=scoped_predictions,
        historical_frame=scoped_history,
        inspector_username=str(user.get("username") or ""),
        pole_tamper_records=pole_tamper_records,
        assigned_area=assigned_area,
    )
    filtered_cases = filter_cases(
        payload.get("cases", []),
        detection_class=detection_class,
        risk_level=risk_level,
        location=assigned_area or location,
        status=status,
        date=date,
    )
    payload["cases"] = filtered_cases
    if filtered_cases:
        payload["detail_preview"] = build_case_detail(
            filtered_cases[0]["meter_id"],
            scoped_predictions,
            scoped_history,
        )
    else:
        payload["detail_preview"] = None
    return payload


@asynccontextmanager
async def lifespan(_: FastAPI):
    tenant_platform.init_db()
    runtime.bootstrap()
    await asyncio.to_thread(runtime.send_telegram_status, "Smart Grid backend started", force=True)
    task = asyncio.create_task(runtime.simulation_loop())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(
    title="Smart Grid Electricity Theft Detection API",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("SMARTGRID_CORS_ORIGINS", "http://127.0.0.1:8080,http://localhost:8080,http://127.0.0.1:8000").split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
tenant_platform.init_db()
app.mount("/dashboard", StaticFiles(directory=runtime.paths.dashboard_dir, html=True), name="dashboard")

# Lightweight single-process browser security controls. For multi-worker production,
# move rate-limit counters to a shared store (e.g. Redis) and terminate TLS at the proxy.
_SECURITY_ALLOWED_ORIGINS = {origin.strip().rstrip("/") for origin in os.getenv(
    "SMARTGRID_CORS_ORIGINS", "http://127.0.0.1:8080,http://localhost:8080,http://127.0.0.1:8000,http://localhost:8000"
).split(",") if origin.strip()}
_LOGIN_ATTEMPTS: dict[str, list[float]] = {}
_LOGIN_ATTEMPTS_LOCK = Lock()


@app.middleware("http")
async def browser_security_middleware(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
        # Reject cross-origin browser mutations. Requests without Origin (CLI/test clients)
        # remain usable; deployments should additionally enforce network-level controls.
        if origin.rstrip("/") not in _SECURITY_ALLOWED_ORIGINS:
            return JSONResponse({"detail": "Cross-origin state-changing request rejected."}, status_code=403)
    if request.url.path in {"/auth/login", "/client/auth/login"} and request.method == "POST":
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with _LOGIN_ATTEMPTS_LOCK:
            recent = [stamp for stamp in _LOGIN_ATTEMPTS.get(client_ip, []) if now - stamp < 60.0]
            if len(recent) >= 10:
                _LOGIN_ATTEMPTS[client_ip] = recent
                return JSONResponse({"detail": "Too many login attempts. Try again in one minute."}, status_code=429,
                                    headers={"Retry-After": "60"})
            recent.append(now)
            _LOGIN_ATTEMPTS[client_ip] = recent
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self'")
    return response


@app.get("/", include_in_schema=False)
def read_root(request: Request) -> RedirectResponse:
    user = _current_user(request)
    if user is None:
        ensure_users_file()
        return RedirectResponse(url="/login", status_code=303)
    return RedirectResponse(url=redirect_user(user), status_code=303)


@app.get("/login", include_in_schema=False)
def login_page() -> RedirectResponse:
    ensure_users_file()
    return RedirectResponse(url="/dashboard/login.html", status_code=303)


@app.get("/admin", include_in_schema=False)
def admin_dashboard_entry(request: Request) -> RedirectResponse:
    user = _current_user(request)
    if user is None:
        return RedirectResponse(url="/login", status_code=303)
    if user.get("role") != "admin":
        return RedirectResponse(url=redirect_user(user), status_code=303)
    return RedirectResponse(url="/dashboard/index.html", status_code=303)


@app.get("/inspector", include_in_schema=False)
def inspector_dashboard_entry(request: Request) -> RedirectResponse:
    user = _current_user(request)
    if user is None:
        return RedirectResponse(url="/login", status_code=303)
    if user.get("role") != "inspector":
        return RedirectResponse(url=redirect_user(user), status_code=303)
    return RedirectResponse(url="/dashboard/inspector/index.html", status_code=303)


@app.get("/client", include_in_schema=False)
def client_dashboard_entry(request: Request) -> RedirectResponse:
    user = _current_user(request)
    if user is None or user.get("role") != "client":
        return RedirectResponse(url="/client/login", status_code=303)
    return RedirectResponse(url="/dashboard/client/index.html", status_code=303)


@app.get("/client/login", include_in_schema=False)
def client_login_page():
    return RedirectResponse(url="/dashboard/login.html", status_code=303)


@app.post("/client/auth/login")
def client_login_user(payload: ClientLoginRequest, response: Response) -> dict[str, Any]:
    user = tenant_platform.authenticate_client(payload.identifier, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid client credentials or inactive account.")
    token = create_session_token(user)
    response.set_cookie(key=SESSION_COOKIE_NAME, value=token, httponly=True,
        secure=os.getenv("SMARTGRID_COOKIE_SECURE", "1") == "1", samesite="lax",
        max_age=12*60*60, path="/")
    return {"authenticated": True, "role":"client", "client_id":user["client_id"],
            "name":user["name"], "redirect_to":"/client"}


@app.post("/auth/login")
def login_user(payload: LoginRequest, response: Response) -> dict[str, Any]:
    ensure_users_file()
    user = authenticate_user(payload.identifier, payload.password)
    if user is None:
        user = tenant_platform.authenticate_client(payload.identifier, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email/username/client ID or password, or account inactive.")
    session_token = create_session_token(user)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        secure=os.getenv("SMARTGRID_COOKIE_SECURE", "1") == "1",
        samesite="lax",
        max_age=12 * 60 * 60,
        path="/",
    )
    return {
        "authenticated": True,
        "role": user.get("role"),
        "name": user.get("name"),
        "assigned_area": user.get("assigned_area"),
        "client_id": user.get("client_id"),
        "redirect_to": redirect_user(user),
    }


@app.post("/auth/logout")
def logout_user() -> JSONResponse:
    response = JSONResponse({"authenticated": False})
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return response


@app.get("/auth/session")
def session_status(request: Request) -> dict[str, Any]:
    user = _require_user(request)
    return {
        "authenticated": True,
        "username": user.get("username"),
        "name": user.get("name"),
        "role": user.get("role"),
        "assigned_area": user.get("assigned_area"),
        "expires_at": user.get("expires_at"),
    }


@app.post("/api/clients")
def create_federated_client(payload: ClientCreateRequest, request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    try:
        client = tenant_platform.create_client(**payload.model_dump())
    except Exception as error:
        if "UNIQUE constraint failed" in str(error):
            raise HTTPException(status_code=409, detail="Client email or username already exists.") from error
        raise HTTPException(status_code=400, detail=str(error)) from error
    notification = send_client_welcome_message(client)
    return {
        "client": client,
        "notification": notification,
        "credential_notice": "Copy the client agent secret now; it is displayed only once.",
    }


@app.post("/api/clients/{client_id}/telegram-test")
def send_client_telegram_test(client_id: str, request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    client = next(
        (item for item in tenant_platform.list_clients() if str(item.get("client_id")) == client_id),
        None,
    )
    if client is None:
        raise HTTPException(status_code=404, detail="Client not found.")
    return send_client_welcome_message(client, test=True)


@app.get("/api/clients")
def get_federated_clients(request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    return {"clients":tenant_platform.list_clients()}


@app.patch("/api/clients/{client_id}/status")
def update_federated_client_status(client_id: str, payload: dict[str, str], request: Request):
    _require_role(request, "admin")
    try:
        updated=tenant_platform.set_client_status(client_id,payload.get("status",""))
    except ValueError as error:
        raise HTTPException(status_code=400,detail=str(error)) from error
    if not updated: raise HTTPException(status_code=404,detail="Client not found.")
    return {"client_id":client_id,"status":payload["status"]}

@app.delete("/api/clients/{client_id}")
def delete_federated_client(client_id: str, request: Request):
    admin=_require_role(request,"admin")
    if not tenant_platform.delete_client(client_id,actor_id=admin.get("id", "admin")):
        raise HTTPException(status_code=404,detail="Federated client not found.")
    return {"client_id":client_id,"deleted":True}


@app.get("/api/client/me")
def get_client_me(request: Request):
    user=_require_role(request,"client")
    profile=tenant_platform.client_profile(user["client_id"])
    if not profile or profile["status"]!="active": raise HTTPException(status_code=403,detail="Client account inactive.")
    return {"client":profile,"global_model":tenant_platform.get_global_model(),
            "trust_history":tenant_platform.list_trust(user["client_id"])}


@app.get("/api/client/trust")
def get_client_trust(request: Request):
    user=_require_role(request,"client")
    return {"trust_history":tenant_platform.list_trust(user["client_id"])}


@app.get("/api/client/datasets")
def get_client_datasets(request: Request):
    user=_require_role(request,"client")
    return {"datasets":tenant_platform.list_datasets(user["client_id"])}


@app.post("/api/client/datasets")
def register_client_dataset(payload: ClientDatasetMetadataRequest, request: Request):
    user=_require_role(request,"client")
    try:
        dataset=tenant_platform.register_dataset(user["client_id"],payload.filename,payload.sha256,
            payload.row_count,payload.feature_columns,payload.label_column)
    except ValueError as error: raise HTTPException(status_code=400,detail=str(error)) from error
    profile=tenant_platform.client_profile(user["client_id"]) or user
    notification=send_client_account_message(profile,"Dataset registered",[
        f"File: {dataset['filename']}", f"Rows: {dataset['row_count']}",
        f"Features: {len(dataset['feature_columns'])}",
    ])
    return {"dataset":dataset,"notification":notification}


@app.get("/api/client/updates")
def get_client_updates(request: Request):
    user=_require_role(request,"client")
    return {"updates":tenant_platform.list_client_updates(user["client_id"])}


@app.post("/api/client/theft-patterns")
async def upload_live_theft_pattern(request: Request) -> dict[str, Any]:
    user = _require_role(request, "client")
    profile = tenant_platform.client_profile(user["client_id"])
    if not profile or profile["status"] != "active":
        raise HTTPException(status_code=403, detail="Client account inactive.")
    if not runtime.live_mode:
        raise HTTPException(status_code=409, detail="Theft pattern training is available in live telemetry mode.")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/csv":
        raise HTTPException(status_code=415, detail="Send a text/csv file.")
    contents = bytearray()
    async for chunk in request.stream():
        if len(contents) + len(chunk) > MAX_CSV_BYTES:
            raise HTTPException(status_code=413, detail="The theft pattern CSV must be 512 KB or smaller.")
        contents.extend(chunk)
    try:
        result = await run_in_threadpool(train_pattern, contents.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as error:
        detail = "Save the CSV as UTF-8." if isinstance(error, UnicodeError) else str(error)
        raise HTTPException(status_code=422, detail=detail) from error
    filename = unquote(request.headers.get("x-csv-filename", "")).replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not filename or len(filename) > 255 or not filename.isprintable():
        filename = f"{result.name}.csv"
    event_id = await run_in_threadpool(
        runtime.record_theft_pattern_training, user["client_id"], filename, hashlib.sha256(contents).hexdigest(), result,
    )
    accepted = result.model is not None
    if accepted:
        await runtime.broadcast_snapshot()
    return {
        "event_id": event_id, "filename": filename, "pattern": result.name, "label": THEFT_PATTERNS[result.name],
        "accepted": accepted, "profiles": result.profile_count, "trust_score": result.trust_score,
        "validation_auc": result.validation_auc, "validation_recall": result.validation_recall,
        "reason": "accepted" if accepted else "The pattern did not separate from other profiles in coordinator validation.",
    }


@app.get("/api/client/rounds")
def get_client_rounds(request: Request):
    _require_role(request,"client")
    return {"rounds":tenant_platform.list_collecting_rounds()}


COORDINATOR_VALIDATION_FEATURES = [
    "voltage", "current", "power", "consumption_kwh", "power_factor",
]


def _build_coordinator_validation_frame() -> pd.DataFrame:
    """Build a fixed, coordinator-owned labeled reference for the dashboard's demo schema."""
    seed = 20261102
    np.random.seed(seed)
    meter_catalog = build_meter_catalog(num_meters=120, seed=seed)
    meter_catalog, _ = build_pole_hierarchy(meter_catalog, seed=seed)
    timestamps = pd.date_range("2025-01-01", periods=14 * 24, freq="h")
    weather_by_area = WeatherService().area_weather_frame(timestamps)
    theft_meter_ids = set(meter_catalog["meter_id"].iloc[::4].astype(str))
    theft_profile = LiveTheftProfile(theft_type="meter_bypass", theft_probability=0.94)
    theft_start = timestamps[-(4 * 24)]

    frames = []
    for index, record in enumerate(meter_catalog.to_dict(orient="records")):
        meter = MeterProfile(**record)
        is_theft_meter = meter.meter_id in theft_meter_ids
        frame = simulate_meter_series(
            meter,
            timestamps,
            weather_by_area[meter.area],
            np.random.default_rng(seed + index * 7919),
            live_theft_profile=theft_profile if is_theft_meter else None,
            live_start=theft_start if is_theft_meter else None,
            disable_random_theft=True,
        )
        frames.append(frame[[*COORDINATOR_VALIDATION_FEATURES, "is_theft"]])
    return pd.concat(frames, ignore_index=True)


def _coordinator_validation_metrics(feature_columns: list[str], weights: list[float], bias: float) -> dict[str, float]:
    """Evaluate client model parameters on a stable, coordinator-held labeled sample."""
    from sklearn.metrics import accuracy_score, roc_auc_score
    if len(set(feature_columns)) != len(feature_columns):
        raise HTTPException(status_code=400, detail="Feature columns must not contain duplicates.")
    if len(feature_columns) != len(weights):
        raise HTTPException(status_code=400, detail="Feature column count does not match update weight count.")
    required=[*feature_columns,"is_theft"]
    frame = runtime.historical_frame
    if frame.empty or any(column not in frame.columns for column in required):
        frame = runtime.coordinator_validation_frame
    if frame.empty or any(column not in frame.columns for column in required):
        raise HTTPException(status_code=503, detail="Coordinator labeled validation data is unavailable for these features.")
    sample=frame[required].dropna()
    if len(sample)>10000:
        sample=sample.sample(n=10000,random_state=2026)
    labels=pd.to_numeric(sample["is_theft"],errors="coerce").to_numpy(dtype=float)
    matrix=sample[feature_columns].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float)
    valid=pd.notna(labels) & pd.notna(matrix).all(axis=1)
    labels=labels[valid].astype(int)
    matrix=matrix[valid]
    if len(set(labels.tolist()))<2:
        raise HTTPException(status_code=503, detail="Coordinator validation sample must include both label classes.")
    predictions=matrix @ pd.Series(weights,dtype=float).to_numpy()+float(bias)
    if not __import__("numpy").isfinite(predictions).all():
        raise HTTPException(status_code=400, detail="Model update produced non-finite validation predictions.")
    return {"auc":float(roc_auc_score(labels,predictions)),
            "accuracy":float(accuracy_score(labels,(predictions>=0.0).astype(int)))}


def _coordinator_validation_auc(feature_columns: list[str], weights: list[float], bias: float) -> float:
    return _coordinator_validation_metrics(feature_columns,weights,bias)["auc"]


@app.post("/api/federated/rounds")
def create_federated_round(request: Request):
    _require_role(request,"admin")
    return tenant_platform.create_round()


@app.get("/api/admin/federated/rounds")
def list_admin_federated_rounds(request: Request):
    _require_role(request,"admin")
    return {"rounds": tenant_platform.list_collecting_rounds()}


@app.post("/api/federated/rounds/{round_id}/aggregate")
def aggregate_federated_round(round_id: str, request: Request):
    _require_role(request,"admin")
    try:
        result=tenant_platform.aggregate_round(round_id, validator=_coordinator_validation_metrics)
        if result.get("status") in {"completed","quality_rejected"}:
            for client in tenant_platform.list_clients():
                update=next((item for item in tenant_platform.list_client_updates(client["client_id"])
                             if item.get("round_id")==round_id),None)
                if update is None:
                    continue
                included=client["client_id"] in result.get("client_weights",{})
                send_client_account_message(client,"Federated round result",[
                    f"Round: {round_id}",
                    f"Outcome: {'included in aggregate' if included else 'not included in aggregate'}",
                    f"Update status: {'accepted' if update.get('accepted') else 'rejected'}",
                    f"Trust score: {float(update.get('trust_score') or 0):.2f}",
                    f"Aggregation weight: {float(result.get('client_weights',{}).get(client['client_id'],0)):.4f}",
                ])
        return result
    except ValueError as error: raise HTTPException(status_code=400,detail=str(error)) from error


@app.get("/api/federated/global-model")
def read_global_model(request: Request):
    _require_user(request)
    return tenant_platform.get_global_model()


@app.post("/api/client/federated/update")
def submit_federated_client_update(payload: FederatedUpdateRequest, request: Request):
    user=_require_role(request,"client")
    signature=request.headers.get("x-client-signature","")
    if not signature: raise HTTPException(status_code=401,detail="Client update signature required.")
    try:
        metrics=_coordinator_validation_metrics(payload.feature_columns,payload.weights,payload.bias)
        result=tenant_platform.submit_update_with_secret(user["client_id"],signature,payload.round_id,
            payload.weights,payload.bias,payload.sample_count,validation_auc=metrics["auc"],
            validation_accuracy=metrics["accuracy"],poisoned_row_count=payload.poisoned_row_count,
            feature_columns=payload.feature_columns)
        profile=tenant_platform.client_profile(user["client_id"]) or user
        notification=send_client_account_message(profile,"Federated update submitted",[
            f"Round: {payload.round_id}",f"Status: {'accepted for aggregation' if result.get('accepted') else 'rejected'}",
            f"Trust score: {float(result.get('trust_score') or 0):.2f}",f"Validation accuracy: {metrics['accuracy']:.1%}",
        ])
        return {**result,"notification":notification}
    except PermissionError as error: raise HTTPException(status_code=403,detail=str(error)) from error
    except ValueError as error: raise HTTPException(status_code=400,detail=str(error)) from error


@app.post("/api/client/federated/dashboard-update")
def submit_dashboard_client_update(payload: FederatedUpdateRequest, request: Request):
    user=_require_role(request,"client")
    try:
        metrics=_coordinator_validation_metrics(payload.feature_columns,payload.weights,payload.bias)
        result=tenant_platform.submit_update_for_session(user["client_id"],payload.round_id,
            payload.weights,payload.bias,payload.sample_count,validation_auc=metrics["auc"],
            validation_accuracy=metrics["accuracy"],poisoned_row_count=payload.poisoned_row_count,
            feature_columns=payload.feature_columns)
        profile=tenant_platform.client_profile(user["client_id"]) or user
        notification=send_client_account_message(profile,"Federated update submitted",[
            f"Round: {payload.round_id}",f"Status: {'accepted for aggregation' if result.get('accepted') else 'rejected'}",
            f"Trust score: {float(result.get('trust_score') or 0):.2f}",f"Validation accuracy: {metrics['accuracy']:.1%}",
        ])
        return {**result,"notification":notification}
    except PermissionError as error: raise HTTPException(status_code=403,detail=str(error)) from error
    except ValueError as error: raise HTTPException(status_code=400,detail=str(error)) from error


@app.get("/api/admin/trust")
def get_admin_trust(request: Request):
    _require_role(request,"admin")
    return {"trust_history":tenant_platform.list_trust()}


@app.get("/api/admin/audit")
def get_admin_audit(request: Request):
    _require_role(request,"admin")
    return {"events":tenant_platform.list_audit(),"verification":tenant_platform.verify_audit_chain()}


_case_manager = CaseManager(Path(os.getenv("TRUSTFED_CASE_DB_PATH", str(Path(__file__).resolve().parents[1] / "database" / "investigations.sqlite3"))))


@app.get("/api/admin/investigations")
def list_investigation_cases(request: Request, status: str | None = None, client_id: str | None = None):
    _require_role(request, "admin")
    return {"cases": _case_manager.list(status=status, client_id=client_id)}


@app.post("/api/admin/investigations")
def create_investigation_case(payload: dict[str, Any], request: Request):
    user = _require_role(request, "admin")
    try:
        return _case_manager.create(str(payload.get("meter_id", "")), str(payload.get("summary", "")),
            client_id=payload.get("client_id"), priority=payload.get("priority", "medium"),
            actor=str(user.get("username", "admin")))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/admin/investigations/{case_id}")
def get_investigation_case(case_id: str, request: Request):
    _require_role(request, "admin")
    try: return _case_manager.get(case_id)
    except KeyError as error: raise HTTPException(status_code=404, detail="Case not found") from error


@app.patch("/api/admin/investigations/{case_id}")
def update_investigation_case(case_id: str, payload: dict[str, Any], request: Request):
    user = _require_role(request, "admin")
    try:
        return _case_manager.update(case_id, status=payload.get("status"), assignee=payload.get("assignee"),
            priority=payload.get("priority"), actor=str(user.get("username", "admin")), note=payload.get("note"))
    except KeyError as error: raise HTTPException(status_code=404, detail="Case not found") from error
    except ValueError as error: raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/admin/analytics/summary")
def admin_analytics_summary(request: Request):
    _require_role(request, "admin")
    cases = _case_manager.list()
    counts = {status: sum(1 for case in cases if case["status"] == status)
              for status in sorted(_case_manager.STATUSES)}
    return {"investigation_total": len(cases), "investigations_by_status": counts,
            "client_count": len(tenant_platform.list_clients()),
            "trust_history": tenant_platform.list_trust(),
            "audit_integrity": tenant_platform.verify_audit_chain()}


@app.get("/api/inspectors")
def list_inspectors(request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    return {"inspectors": get_all_inspectors()}


@app.get("/api/inspection-areas")
def list_inspection_areas(request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    return {"areas": _available_inspection_areas()}


@app.post("/api/inspectors")
def add_inspector(payload: InspectorCreateRequest, request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    try:
        inspector = create_inspector(payload.name, payload.username, payload.password, payload.assigned_area, payload.chat_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        notification = send_inspector_welcome_message(inspector)
    except Exception as error:
        notification = {"provider": "telegram", "status": "error", "detail": str(error)}
    return {"inspector": inspector, "notification": notification}


@app.delete("/api/inspectors/{username}")
def remove_inspector(username: str, request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    deleted = delete_inspector(username)
    if not deleted:
        raise HTTPException(status_code=404, detail="Inspector not found.")
    return {"deleted": True, "username": username}


@app.get("/api/inspector/dashboard")
def get_inspector_dashboard(
    request: Request,
    detection_class: str | None = None,
    risk_level: str | None = None,
    location: str | None = None,
    status: str | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    return _inspector_payload_for_request(
        request,
        detection_class=detection_class,
        risk_level=risk_level,
        location=location,
        status=status,
        date=date,
    )


@app.get("/api/inspector/cases/{meter_id}")
def get_inspector_case_detail(meter_id: str, request: Request) -> dict[str, Any]:
    user = _require_role(request, "inspector")
    assigned_area = str(user.get("assigned_area") or "").strip() or None
    return build_case_detail(
        meter_id,
        filter_predictions_for_area(_runtime_predictions(), assigned_area),
        filter_predictions_for_area(runtime.historical_frame.copy(), assigned_area),
    )


@app.post("/api/inspector/tasks/assign")
def assign_case(payload: AssignInspectionRequest, request: Request) -> dict[str, Any]:
    user = _require_role(request, "inspector")
    try:
        task = assign_inspection_task(
            meter_id=payload.meter_id,
            inspection_date=payload.inspection_date,
            inspection_time=payload.inspection_time,
            inspector_username=str(user.get("username") or ""),
            predictions=_runtime_predictions(),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"task": task}


@app.post("/api/inspector/tasks/{task_id}/complete")
def complete_case(task_id: str, payload: CompleteInspectionRequest, request: Request) -> dict[str, Any]:
    user = _require_role(request, "inspector")
    try:
        task = complete_inspection_task(
            task_id=task_id,
            inspector_username=str(user.get("username") or ""),
            remarks=payload.remarks,
        )
        runtime.resolve_synthetic_incidents_for_meter(str(task.get("meter_id") or ""))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"task": task}


@app.get("/health")
def get_health() -> dict[str, Any]:
    return runtime.health_payload()


@app.get("/health/status")
def get_health_status() -> dict[str, Any]:
    """Return only the fast liveness fields used by the dashboard status badge."""
    # This endpoint must not wait behind analytics or telemetry work holding the
    # runtime lock; health is a liveness signal and these references are atomic.
    current_tick = runtime.current_timestamp
    websocket_clients = len(runtime.ws_clients)
    healthy = runtime.sgcc_live_model_path.exists() and runtime.sgcc_live_metadata_path.exists() if runtime.live_mode else True
    return {
        "status": "ok" if healthy else "degraded",
        "timestamp": pd.Timestamp.utcnow().tz_localize(None).isoformat(),
        "current_tick": current_tick.isoformat() if current_tick is not None else None,
        "websocket_clients": websocket_clients,
    }


@app.get("/overview")
def get_overview(request: Request) -> dict[str, Any]:
    _require_user(request)
    return runtime.overview_payload()


@app.get("/model/evaluation")
def get_model_evaluation(request: Request) -> dict[str, Any]:
    """Return the active SGCC classifier's saved, customer-disjoint test metrics."""
    _require_user(request)
    detector = runtime.live_detector
    metadata = detector.metadata if detector is not None else {}
    metrics = metadata.get("test_metrics_customer_aggregated") or {}
    required_metrics = ("accuracy", "precision", "recall", "pr_auc")
    if not all(isinstance(metrics.get(name), (int, float)) for name in required_metrics):
        raise HTTPException(
            status_code=503,
            detail="Held-out evaluation metrics are unavailable. Train the SGCC live model with its labeled benchmark to generate them.",
        )
    main_model_metadata = load_json(runtime.paths.model_metadata, default={}) or {}
    forecast_metadata = load_json(runtime.ceew_forecast_metadata_path, default={}) or {}
    model_cfg = main_model_metadata.get("optimizer_params", {}) or {}
    # Read the saved five-seed federated experiment rather than displaying a
    # hand-entered range. This is a synthetic federation simulation, not a
    # field result or an SGCC-held-out claim.
    federated_report = load_json(
        runtime.paths.reports_dir / "research_runs" / "fl_comparison_five_seed_research.json",
        default={},
    ) or {}
    federated_accuracies = [
        float(metric["accuracy"])
        for record in federated_report.get("records", [])
        for metric in (record.get("metrics", {}) or {}).values()
        if isinstance(metric, dict) and isinstance(metric.get("accuracy"), (int, float))
    ]
    federated_scope = (
        str(federated_report.get("protocol", "Federated experiment"))
        + "; " + str(len(federated_report.get("seeds", []))) + " seeds; "
        + str(len(federated_report.get("scenarios", []))) + " scenarios; simulation only"
        if federated_accuracies else "Saved federated experiment report unavailable"
    )
    return {
        "available": True,
        "model_name": metadata.get("model_name", "SGCC live classifier"),
        "model_source": metadata.get("model_source", "SGCC labelled benchmark"),
        "selected_threshold": metadata.get("selected_threshold"),
        "split_protocol": metadata.get("split_protocol"),
        "scope": "customer_disjoint_held_out_test",
        "metrics": {name: float(metrics[name]) for name in required_metrics},
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc"),
        "test_customer_count": metrics.get("test_customer_count"),
        "confusion_matrix_tn_fp_fn_tp": metrics.get("confusion_matrix_tn_fp_fn_tp"),
        "accuracy_target": 0.85,
        "parameters": {
            "federated_learning": {
                "input_features": ["voltage", "current", "power", "consumption_kwh", "power_factor"],
                "accuracy_range": [min(federated_accuracies), max(federated_accuracies)] if federated_accuracies else [],
                "evaluation_scope": federated_scope,
                "experiment_defaults": {
                    "seed": 42, "clients": 8, "rounds": 8, "local_epochs": 3, "batch_size": 64,
                    "learning_rate": 0.12, "partition": "moderate", "client_participation": 1.0,
                    "samples": 2400, "features": 20, "attack": "none",
                    "malicious_fraction": 0.25, "attack_intensity": 4.0, "label_flip_fraction": 1.0,
                    "benign_shift_strength": 0.0, "max_update_norm": 5.0, "trim_fraction": 0.1,
                    "local_optimizer": "fedavg", "fedprox_mu": 0.01,
                    "trust_evidence": "utility_integrity", "detection_threshold": None,
                    "trust_mad_multiplier": 2.5, "max_false_accusation_rate": 0.10,
                    "trust_recovery_rate": 0.08, "heterogeneity_weight": 0.5,
                    "trust_bad_round_patience": 2, "trust_dp_enabled": False,
                    "trust_dp_noise_multiplier": 2.0, "hatta_trust_weight": 0.5,
                    "attack_start_round": 1, "attack_end_round": None,
                    "aggregation_methods": ["FedAvg", "FedProx", "Trimmed Mean", "Multi-Krum", "Trust", "HATTA"],
                },
            },
            "theft_detection": {
                "active_model": metadata.get("model_name", "HistGradientBoostingClassifier"),
                "window_days": int(metadata.get("window_days", 30)),
                "minimum_valid_days": int(metadata.get("minimum_valid_days", 20)),
                "feature_count": int(metadata.get("feature_count", 26)),
                "selected_probability_threshold": float(metadata.get("selected_threshold", 0.5)),
                "threshold_selection_target_recall": metadata.get("target_validation_recall"),
                "input_features": metadata.get("feature_columns", []),
            },
            "anomaly_detection": {
                "model": "IsolationForest",
                "n_estimators": 220,
                "contamination": float((model_cfg.get("isolation_forest", {}) or {}).get("contamination", 0.05)),
                "score_range": "0–1 severity score",
                "alert_threshold": 0.70,
                "reference_score_quantile": 0.97,
                "training_anomaly_threshold": main_model_metadata.get("anomaly_threshold"),
                "input_feature_families": ["meter consumption", "electrical readings", "usage timing", "weather", "area/profile context"],
                "label_metrics_available": False,
            },
            "pole_tamper": {
                "input_features": ["energy supplied", "meter energy total", "energy gap", "energy gap ratio", "technical loss estimate", "meter count", "historical load change"],
                "tamper_score_alert_threshold": 0.72,
                "energy_gap_ratio_threshold": 0.12,
                "label_metrics_available": False,
            },
            "main_classifier": {
                "random_forest": {"n_estimators": 240, "max_depth": int((model_cfg.get("random_forest", {}) or {}).get("max_depth", 16)), "min_samples_leaf": 2, "class_weight": "balanced_subsample"},
                "boost_model": main_model_metadata.get("boost_model", "configured boost model"),
                "boost_learning_rate": float((model_cfg.get("xgboost", {}) or {}).get("learning_rate", 0.08)),
                "boost_n_estimators": 220,
                "boost_max_depth": 6,
                "boost_subsample": 0.85,
                "boost_column_subsample": 0.90,
                "probability_blend": {"random_forest": 0.45, "boost_model": 0.55},
                "decision_threshold": float(main_model_metadata.get("theft_threshold", 0.5)),
                "feature_count": len(main_model_metadata.get("feature_columns", [])),
                "training_holdout_metrics": main_model_metadata.get("metrics", {}),
                "training_evidence": "Generated application dataset holdout; demo/training result, not held-out SGCC field performance.",
                "input_feature_families": ["electrical measurements", "consumption and usage pattern", "weather", "time", "area and meter profile"],
            },
            "demand_forecast": {
                "target": "next-day consumption in kWh",
                "input_features": forecast_metadata.get("features", []),
                "test_metrics": forecast_metadata.get("test_metrics", {}),
                "test_examples": (forecast_metadata.get("test_metrics", {}) or {}).get("test_examples"),
                "accuracy_percent_available": False,
            },
            "live_meter": {
                "update_interval_seconds": max(int(os.getenv("SMARTGRID_UPDATE_INTERVAL", "4")), 1),
                "current_meter_count": int(runtime.latest_predictions["meter_id"].nunique()) if not runtime.latest_predictions.empty and "meter_id" in runtime.latest_predictions else 0,
                "theft_model_window_days": int(metadata.get("window_days", 30)),
                "minimum_valid_days": int(metadata.get("minimum_valid_days", 20)),
                "inputs": {
                    "consumption_kwh": "interval energy, 0–100000",
                    "voltage": "optional, 0–500 V",
                    "current": "optional, 0–10000 A",
                    "power": "optional, 0–100000 W",
                    "power_factor": "optional, 0–1",
                    "temperature": "optional, -50–70 °C",
                    "humidity": "optional, 0–100%",
                    "rainfall": "optional, 0–1000 mm",
                    "wind_speed": "optional, 0–200",
                    "identity_and_location": ["meter_id", "timestamp", "area", "region", "pole_id", "transformer_id"],
                },
            },
        },
    }


@app.get("/meters")
def get_meters(request: Request, limit: int = Query(50, ge=1, le=10000)) -> list[dict[str, Any]]:
    _require_user(request)
    return runtime.meter_payload(limit=limit)


@app.get("/anomalies")
def get_anomalies(request: Request, limit: int = Query(25, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.anomaly_payload(limit=limit)


@app.get("/theft")
def get_theft(request: Request, limit: int = Query(20, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.theft_payload(limit=limit)


@app.get("/weather-impact")
def get_weather_impact(request: Request) -> dict[str, Any]:
    _require_user(request)
    return runtime.weather_payload()


@app.get("/forecast")
def get_forecast(request: Request) -> dict[str, Any]:
    _require_user(request)
    return runtime.forecast_payload()


@app.get("/risk-scores")
def get_risk_scores(request: Request, limit: int = Query(25, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.risk_scores_payload(limit=limit)


@app.get("/efficiency")
def get_efficiency(request: Request, limit: int = Query(20, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.efficiency_payload(limit=limit)


@app.get("/api/pole-status")
def get_pole_status(request: Request, limit: int = Query(20, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.pole_status_payload(limit=limit)


@app.get("/api/pole-tamper-alerts")
def get_pole_tamper_alerts(request: Request, limit: int = Query(20, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.pole_tamper_alerts_payload(limit=limit)


@app.get("/api/pole-energy-balance")
def get_pole_energy_balance(request: Request, limit: int = Query(120, ge=1, le=500)) -> dict[str, Any]:
    _require_user(request)
    return runtime.pole_energy_balance_payload(limit=limit)


@app.get("/drift-report")
def get_drift_report(request: Request) -> dict[str, Any]:
    _require_user(request)
    return runtime.drift_payload()


def _build_artifact_download(artifact: str) -> tuple[Path, Path]:
    snapshot_dir = runtime.paths.reports_dir / "downloads" / uuid.uuid4().hex
    try:
        generated = runtime.refresh_downloadable_artifacts(snapshot_dir, artifact=artifact)
        return snapshot_dir, generated[artifact]
    except Exception:
        shutil.rmtree(snapshot_dir, ignore_errors=True)
        raise


def _artifact_file_response(
    snapshot_dir: Path,
    path: Path,
    *,
    filename: str,
    media_type: str,
    inline: bool = False,
) -> FileResponse:
    headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
    }
    if inline:
        headers["Content-Disposition"] = f"inline; filename={filename}"
    return FileResponse(
        path,
        filename=None if inline else filename,
        media_type=media_type,
        headers=headers,
        background=BackgroundTask(shutil.rmtree, snapshot_dir, ignore_errors=True),
    )


@app.get("/artifacts/daily-report")
def get_daily_report_artifact(request: Request) -> FileResponse:
    _require_user(request)
    snapshot_dir, path = _build_artifact_download("daily_report")
    return _artifact_file_response(snapshot_dir, path, filename="daily_energy_report.pdf", media_type="application/pdf")


@app.get("/artifacts/drift-report")
def get_drift_report_artifact(request: Request) -> FileResponse:
    _require_user(request)
    snapshot_dir, path = _build_artifact_download("drift_report")
    return _artifact_file_response(snapshot_dir, path, filename="drift_report.json", media_type="application/json")


@app.get("/artifacts/sample-overview")
def get_sample_overview_artifact(request: Request) -> FileResponse:
    _require_user(request)
    snapshot_dir, path = _build_artifact_download("sample_overview")
    return _artifact_file_response(snapshot_dir, path, filename="overview_response.json", media_type="application/json")


@app.get("/artifacts/heatmap")
def get_heatmap_artifact(request: Request) -> FileResponse:
    _require_user(request)
    snapshot_dir, path = _build_artifact_download("heatmap")
    return _artifact_file_response(snapshot_dir, path, filename="theft_heatmap.html", media_type="text/html", inline=True)


@app.post("/api/telemetry/readings")
async def ingest_meter_telemetry(payload: list[TelemetryReading], request: Request) -> dict[str, Any]:
    _require_user(request)
    if len(payload) > 500:
        raise HTTPException(status_code=413, detail="At most 500 telemetry readings may be submitted per request.")
    try:
        # This path performs CPU-heavy per-meter feature extraction, model
        # inference, forecasting, pole analysis, and persistence. Keep it off
        # the ASGI event loop so health checks and WebSocket updates can run
        # while a synthetic/live telemetry batch is being scored.
        result = await run_in_threadpool(
            runtime.ingest_telemetry_records,
            [item.model_dump() for item in payload],
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await runtime.broadcast_snapshot()
    return result


@app.post("/predict")
async def predict_meter_status(payload: MeterReading | list[MeterReading], request: Request) -> list[dict[str, Any]]:
    _require_user(request)
    if isinstance(payload, list) and len(payload) > 256:
        raise HTTPException(status_code=413, detail="At most 256 readings may be submitted per request.")
    result = runtime.predict_payload(payload)
    if runtime.live_mode:
        await runtime.broadcast_snapshot()
    return result


_research_runs: dict[str, dict[str, Any]] = {}


@app.post("/api/research/experiments")
def start_research_experiment(payload: ResearchExperimentRequest, request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    run_id = uuid.uuid4().hex[:12]
    output = runtime.paths.reports_dir / "research_runs" / run_id
    config = payload.model_dump()
    # The application's default federated theft experiment must use the same
    # labelled SGCC benchmark as the primary theft model. Generated
    # make_classification fixtures remain available only to explicit offline
    # tests and controlled robustness experiments.
    sgcc_features_path = runtime.paths.root / "datasets" / "sgcc" / "processed" / "sgcc_meter_features.csv.gz"
    if not sgcc_features_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=("Prepared SGCC feature data is unavailable. Run "
                    "python scripts/prepare_sgcc_dataset.py before starting a research experiment."),
        )
    try:
        sgcc_frame = pd.read_csv(sgcc_features_path, low_memory=False)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=503, detail=f"Unable to load prepared SGCC features: {exc}") from exc
    if "is_theft" not in sgcc_frame.columns or "meter_id" not in sgcc_frame.columns:
        raise HTTPException(status_code=503, detail="Prepared SGCC features must include meter_id and is_theft.")
    label_counts = sgcc_frame["is_theft"].value_counts(dropna=False).to_dict()
    try:
        result = run_experiment(config, output_dir=output, dataframe=sgcc_frame)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["dataset_provenance"] = {
        "dataset": "SGCC labelled historical benchmark",
        "path": "datasets/sgcc/processed/sgcc_meter_features.csv.gz",
        "rows": int(len(sgcc_frame)),
        "unique_meters": int(sgcc_frame["meter_id"].nunique()),
        "numeric_predictors": int(len([c for c in sgcc_frame.select_dtypes(include=["number"]).columns
                                        if c not in {"is_theft", "seeded_theft_probability"}])),
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "synthetic_training": False,
    }
    result["run_id"] = run_id
    result["artifact_dir"] = str(output.relative_to(runtime.paths.root))
    _research_runs[run_id] = result
    return result


@app.get("/api/research/experiments")
def list_research_experiments(request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    return {"runs": [{"run_id": key, "config": value["config"], "metrics": value["metrics"], "privacy": value["privacy"]}
                     for key, value in _research_runs.items()]}


@app.get("/api/research/experiments/{run_id}")
def get_research_experiment(run_id: str, request: Request) -> dict[str, Any]:
    _require_role(request, "admin")
    if run_id not in _research_runs:
        raise HTTPException(status_code=404, detail="Experiment not found in this server session.")
    return _research_runs[run_id]


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    if decode_session_token(websocket.cookies.get(SESSION_COOKIE_NAME)) is None:
        await websocket.close(code=4401, reason="Authentication required")
        return
    try:
        await runtime.register_client(websocket)
        while websocket in runtime.ws_clients:
            await asyncio.sleep(60)
    except WebSocketDisconnect:
        pass
    finally:
        runtime.unregister_client(websocket)
