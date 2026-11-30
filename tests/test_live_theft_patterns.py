from contextlib import closing
from csv import DictReader
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from api import main as api
from scripts.synthetic_live_meter_sender import make_reading, meter_profile, send_warmup
from src.sgcc_live_model import FEATURE_COLUMNS
from src.synthetic_theft_profiles import daily_energy_kwh


EXPECTED_PATTERNS = {
    "flatline": ("SIM-MTR-0003", "Flatline"),
    "alternate_day": ("SIM-MTR-0004", "Alternate-day undercount"),
    "block_dropout": ("SIM-MTR-0007", "Multi-day dropout"),
    "weekend_undercount": ("SIM-MTR-0008", "Weekend undercount"),
    "weekly_decline": ("SIM-MTR-0009", "Recurring weekly decline"),
}

EXPECTED_REGIONS = {
    "SIM-MTR-0003": ("Bengaluru Far East", "Whitefield"),
    "SIM-MTR-0004": ("Bengaluru Outer South", "Electronic City"),
    "SIM-MTR-0007": ("Bengaluru Southeast", "Koramangala"),
    "SIM-MTR-0008": ("Bengaluru East", "Indiranagar"),
    "SIM-MTR-0009": ("Bengaluru North", "Hebbal"),
}


def test_demo_meters_require_the_matching_client_upload_after_every_start(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTFED_DB_PATH", str(tmp_path / "clients.sqlite3"))
    monkeypatch.setenv("SMARTGRID_SESSION_SECRET", "test-session-secret-" * 3)
    monkeypatch.setenv("SMARTGRID_ADMIN_EMAIL", "theft-test-admin@example.com")
    monkeypatch.setenv("SMARTGRID_ADMIN_PASSWORD", "TheftTestAdminPassword123")
    monkeypatch.setenv("SMARTGRID_COOKIE_SECURE", "0")
    monkeypatch.setenv("SMARTGRID_ENABLE_ALERTS", "0")
    monkeypatch.setenv("SMARTGRID_DEMO_MODE", "0")
    monkeypatch.setattr(api, "send_client_welcome_message", lambda _: {"status": "skipped"})
    monkeypatch.setattr(api, "_LOGIN_ATTEMPTS", {})

    runtime = api.SmartGridRuntime()
    runtime.paths = replace(runtime.paths, database=tmp_path / "telemetry.sqlite3")
    use_local_sgcc = os.getenv("SMARTGRID_TEST_LOCAL_SGCC") == "1"
    if not use_local_sgcc:
        runtime.sgcc_live_model_path = tmp_path / "sgcc.pkl"
        runtime.sgcc_live_metadata_path = tmp_path / "sgcc.json"
        # Force positive SGCC predictions to exercise the demo-specific gate.
        model = DummyClassifier(strategy="constant", constant=1).fit(
            np.zeros((2, len(FEATURE_COLUMNS))), [0, 1]
        )
        joblib.dump(model, runtime.sgcc_live_model_path)
        runtime.sgcc_live_metadata_path.write_text(
            json.dumps({
                "model_source": "SGCC only; no synthetic training data",
                "selected_threshold": 0.5,
                "minimum_valid_days": 20,
            }),
            encoding="utf-8",
        )
    runtime.ceew_forecast_model_path = tmp_path / "ceew.pkl"
    runtime.ceew_forecast_metadata_path = tmp_path / "ceew.json"
    runtime.paths = replace(runtime.paths, root=tmp_path)
    monkeypatch.setattr(api, "runtime", runtime)

    profiles = [meter_profile(index, 821_483) for index in range(15)]
    expected = {meter_id: label for meter_id, label in EXPECTED_PATTERNS.values()}
    sample_dir = Path(__file__).resolve().parents[1] / "client csv files" / "teft"

    def admin_login(admin):
        response = admin.post("/auth/login", json={
            "identifier": "theft-test-admin@example.com", "password": "TheftTestAdminPassword123",
        })
        assert response.status_code == 200, response.text

    def detections(admin):
        response = admin.get("/theft")
        assert response.status_code == 200, response.text
        return {
            row["meter_id"]: (row.get("theft_pattern"), row["region"], row["area"])
            for row in response.json()["records"]
            if row["meter_id"] in expected and row["status"] == "Electricity Theft"
        }

    def assert_demo_meter_states(admin, active):
        assert detections(admin) == {
            meter_id: (label, *EXPECTED_REGIONS[meter_id]) for meter_id, label in active.items()
        }
        response = admin.get("/meters")
        assert response.status_code == 200, response.text
        meters = {row["meter_id"]: row for row in response.json()}
        for meter_id in expected:
            meter = meters[meter_id]
            assert (meter["region"], meter["area"]) == EXPECTED_REGIONS[meter_id]
            if meter_id in active:
                assert meter["status"] == "Electricity Theft"
                assert meter["theft_pattern"] == active[meter_id]
            else:
                assert meter["status"] == "Normal"
                assert meter["theft_probability"] == 0
                assert meter.get("theft_pattern") is None
        if not use_local_sgcc:
            assert meters["SIM-MTR-0001"]["status"] == "Electricity Theft"

    path = "/api/client/theft-patterns"
    headers = {"Content-Type": "text/csv"}
    credentials = {"identifier": "pattern-client", "password": "ClientTheftTest123"}

    with TestClient(api.app) as admin, closing(TestClient(api.app)) as client:
        admin_login(admin)
        created = admin.post("/api/clients", json={
            "organization": "Synthetic Utility", "name": "Test Client", "email": "pattern-client@example.com",
            "username": "pattern-client", "password": "ClientTheftTest123",
        })
        assert created.status_code == 200, created.text

        send_warmup(admin, "", profiles, 30)
        assert_demo_meter_states(admin, {})
        latest = datetime.now(timezone.utc).replace(microsecond=0)
        live_rows = [make_reading(profile, latest, 300) for profile in profiles]
        assert admin.post("/api/telemetry/readings", json=live_rows).status_code == 200
        assert_demo_meter_states(admin, {})

        assert client.post(path, headers=headers, content=b"test").status_code == 401
        assert admin.post(path, headers=headers, content=b"test").status_code == 403
        login = client.post("/client/auth/login", json=credentials)
        assert login.status_code == 200, login.text

        active = {}
        live_scores = {}
        for pattern, (meter_id, label) in EXPECTED_PATTERNS.items():
            contents = (sample_dir / f"{pattern}.csv").read_bytes()
            rows = list(DictReader(contents.decode("utf-8").splitlines()))
            assert len(rows) == 720
            assert {row["region"] for row in rows} == {EXPECTED_REGIONS[meter_id][0]}
            response = client.post(path, headers=headers, content=contents)
            assert response.status_code == 200, response.text
            assert response.json()["pattern"] == pattern
            assert response.json()["accepted"] is True
            assert response.json()["profiles"] == 24
            assert response.json()["validation_recall"] >= 0.9
            live_scores[response.json()["event_id"]] = response.json()["trust_score"]
            active[meter_id] = label
            assert_demo_meter_states(admin, active)

        invalid = client.post(path, headers=headers, content=b"meter_id,date\ninvalid,2026-01-03")
        assert invalid.status_code == 422
        assert_demo_meter_states(admin, expected)

        original = (sample_dir / "flatline.csv").read_text(encoding="utf-8")
        flipped = original.replace(",0,normal", ",temp").replace(",1,flatline", ",0,normal").replace(",temp", ",1,flatline")
        rejected = client.post(path, headers={**headers, "X-CSV-Filename": "flipped-flatline.csv"}, content=flipped)
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["accepted"] is False
        assert rejected.json()["trust_score"] < min(live_scores.values())
        assert_demo_meter_states(admin, expected)

        admin_history = admin.get("/api/admin/trust").json()["trust_history"]
        client_history = client.get("/api/client/trust").json()["trust_history"]
        assert client_history == admin_history
        assert {row["round_id"]: row["score"] for row in admin_history[1:]} == live_scores
        assert all(row["source"] == "live_theft" for row in admin_history)
        assert len(set(live_scores.values())) == len(EXPECTED_PATTERNS)
        assert admin_history[0]["filename"] == "flipped-flatline.csv"
        assert admin_history[0]["reason"] == "live_pattern_validation_rejected"

        flatline = profiles[2]
        normal_profile = {**flatline, "theft_pattern": None}
        send_warmup(admin, "", [normal_profile], 30)
        assert_demo_meter_states(admin, {meter_id: label for meter_id, label in expected.items()
                                         if meter_id != flatline["meter_id"]})

        # Refill a day that already has a reading at another timestamp.
        previous_day = datetime.combine(latest.date() - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
        refill = make_reading(profiles[2], previous_day, 86400, daily_total=3.25)
        response = admin.post("/api/telemetry/readings", json=[refill])
        assert response.status_code == 200, response.text
        history = runtime.telemetry_history[profiles[2]["meter_id"]]
        assert history.loc[history["timestamp"].dt.date == previous_day.date(), "consumption_kwh"].tolist() == [3.25]
        send_warmup(admin, "", profiles, 30)
        refresh = [make_reading(profile, latest + timedelta(seconds=300), 300) for profile in profiles]
        response = admin.post("/api/telemetry/readings", json=refresh)
        assert response.status_code == 200, response.text
        assert_demo_meter_states(admin, expected)

    with TestClient(api.app) as restarted, closing(TestClient(api.app)) as client:
        admin_login(restarted)
        assert_demo_meter_states(restarted, {})
        assert len(restarted.get("/api/admin/trust").json()["trust_history"]) == len(EXPECTED_PATTERNS) + 1
        response = restarted.post("/api/telemetry/readings", json=refresh)
        assert response.status_code == 200, response.text
        assert_demo_meter_states(restarted, {})

        login = client.post("/client/auth/login", json=credentials)
        assert login.status_code == 200, login.text
        response = client.post(path, headers=headers, content=(sample_dir / "weekly_decline.csv").read_bytes())
        assert response.status_code == 200, response.text
        assert_demo_meter_states(restarted, dict([EXPECTED_PATTERNS["weekly_decline"]]))


@pytest.mark.parametrize("meter_number", [3, 4, 7, 8, 9])
def test_interval_energy_matches_daily_profile(meter_number):
    profile = meter_profile(meter_number - 1, 73021)
    day = datetime(2026, 1, 1, tzinfo=timezone.utc)
    readings = [make_reading(profile, day + timedelta(minutes=5 * i), 300) for i in range(288)]
    expected = daily_energy_kwh(day.date(), profile["daily_kwh"], profile["seed"], profile["theft_pattern"])
    assert sum(row["consumption_kwh"] for row in readings) == pytest.approx(expected, abs=0.00015)
    assert all("theft_pattern" not in row for row in readings)
