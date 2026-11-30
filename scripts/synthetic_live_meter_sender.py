from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic_theft_profiles import PATTERN_DEMO_METERS, daily_energy_kwh, legacy_decline_factor


AREAS = {
    "Whitefield": ("Bengaluru Far East", 12.9698, 77.7499),
    "Koramangala": ("Bengaluru Southeast", 12.9279, 77.6271),
    "Electronic City": ("Bengaluru Outer South", 12.8452, 77.6602),
    "Indiranagar": ("Bengaluru East", 12.9784, 77.6408),
    "Jayanagar": ("Bengaluru South", 12.9250, 77.5938),
    "Hebbal": ("Bengaluru North", 13.0358, 77.5970),
}
# Exchange pole slots to spread the pattern meters across regions and keep six slots per pole.
METER_SLOT_SWAPS = {4: 13, 13: 4, 8: 19, 19: 8, 9: 31, 31: 9}
ANOMALY_METER_NUMBERS = {5, 15, 25, 35, 45, 55}
THEFT_DEMO_METER_NUMBERS = {1, 2}
REQUIRED_CLASSIFIER_HISTORY_DAYS = 30


def load_local_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def meter_profile(index: int, seed: int) -> dict[str, object]:
    rng = random.Random(seed + index * 7919)
    meter_number = index + 1
    meter_id = f"SIM-MTR-{meter_number:04d}"
    theft_demo = meter_number in THEFT_DEMO_METER_NUMBERS
    slot = METER_SLOT_SWAPS.get(meter_number, meter_number)
    pole_number = (slot - 1) // 6 + 1
    area = list(AREAS)[(pole_number - 1) % len(AREAS)]
    region, latitude, longitude = AREAS[area]
    theft_high_risk_demo = index + 1 == 1
    return {
        "meter_id": meter_id,
        "area": area,
        "region": region,
        "latitude": latitude + rng.uniform(-0.003, 0.003),
        "longitude": longitude + rng.uniform(-0.003, 0.003),
        "daily_kwh": 18.0 if theft_demo else rng.uniform(4.5, 18.0),
        "power_factor": 0.985 if index + 1 == 2 else rng.uniform(0.78, 0.99),
        "voltage": 230.0 if index + 1 == 2 else rng.uniform(222.0, 239.0),
        "transformer_id": f"SIM-TX-{(pole_number - 1) // 10 + 1:02d}",
        "pole_id": f"SIM-POLE-{pole_number:04d}",
        "usage_profile": rng.choice(("residential", "residential", "commercial", "small_industry")),
        "anomaly_demo": index + 1 in ANOMALY_METER_NUMBERS,
        "theft_demo": theft_demo,
        "theft_pattern": PATTERN_DEMO_METERS.get(meter_id),
        "theft_high_risk_demo": theft_high_risk_demo,
        "seed": seed + index * 7919,
    }


def make_reading(profile: dict[str, object], timestamp: datetime, interval_seconds: int, *, daily_total: float | None = None) -> dict[str, object]:
    rng = random.Random(int(profile["seed"]) + int(timestamp.timestamp()))
    if profile["anomaly_demo"] or profile.get("theft_high_risk_demo"):
        voltage = rng.uniform(150.0, 158.0)
        power_factor = rng.uniform(0.42, 0.50)
    else:
        voltage = max(205.0, min(252.0, float(profile["voltage"]) + rng.uniform(-4.0, 4.0)))
        power_factor = max(0.68, min(0.999, float(profile["power_factor"]) + rng.uniform(-0.025, 0.015)))
    if daily_total is None and profile.get("theft_pattern"):
        day = timestamp.astimezone(timezone.utc).date()
        total = daily_energy_kwh(day, float(profile["daily_kwh"]), int(profile["seed"]), profile["theft_pattern"])
        consumption = total * interval_seconds / 86400.0
        power_kw = total / 24.0
    elif daily_total is None:
        hour = timestamp.astimezone(timezone.utc).hour
        daily_shape = 1.0 + 0.48 * math.cos((hour - 18.0) * 2.0 * math.pi / 24.0)
        power_kw = float(profile["daily_kwh"]) / 24.0 * daily_shape * rng.uniform(0.88, 1.12)
        consumption = power_kw * interval_seconds / 3600.0
    else:
        consumption = daily_total
        power_kw = daily_total / 24.0
    current = power_kw * 1000.0 / max(voltage * power_factor, 1.0)
    month = timestamp.month
    temperature = rng.uniform(21.0, 31.0) + (2.0 if month in (3, 4, 5) else 0.0)
    humidity = rng.uniform(42.0, 82.0)
    rainfall = rng.uniform(0.0, 3.5) if humidity > 67.0 else 0.0
    return {
        "meter_id": profile["meter_id"],
        "timestamp": timestamp.isoformat(),
        "consumption_kwh": round(consumption, 6),
        "voltage": round(voltage, 2),
        "current": round(current, 3),
        "power": round(power_kw, 4),
        "power_factor": round(power_factor, 3),
        "temperature": round(temperature, 1),
        "humidity": round(humidity, 1),
        "rainfall": round(rainfall, 2),
        "wind_speed": round(rng.uniform(0.0, 18.0), 1),
        "weather_condition": "rain" if rainfall > 0.4 else "cloudy" if humidity > 70 else "clear",
        "area": profile["area"],
        "region": profile["region"],
        "latitude": profile["latitude"],
        "longitude": profile["longitude"],
        "source": "synthetic_live_demo",
        "synthetic_daily_total": daily_total is not None,
        "pole_id": profile["pole_id"],
        "transformer_id": profile["transformer_id"],
        "usage_profile": profile["usage_profile"],
    }


def post_batches(session: requests.Session, api_base: str, readings: list[dict[str, object]]) -> int:
    accepted = 0
    for offset in range(0, len(readings), 500):
        batch = readings[offset : offset + 500]
        response = session.post(f"{api_base}/api/telemetry/readings", json=batch, timeout=90)
        if response.status_code == 401:
            login(session, api_base)
            response = session.post(f"{api_base}/api/telemetry/readings", json=batch, timeout=90)
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Telemetry batch failed ({response.status_code}): {response.text[:1200]}")
        accepted += int(response.json().get("accepted_readings", len(batch)))
    return accepted


def login(session: requests.Session, api_base: str) -> None:
    email = os.getenv("SMARTGRID_ADMIN_EMAIL", "").strip()
    password = os.getenv("SMARTGRID_ADMIN_PASSWORD", "")
    if not email or not password:
        raise RuntimeError("Set SMARTGRID_ADMIN_EMAIL and SMARTGRID_ADMIN_PASSWORD in the local .env file.")
    response = session.post(
        f"{api_base}/auth/login",
        json={"identifier": email, "password": password},
        timeout=20,
    )
    response.raise_for_status()
    if response.json().get("role") != "admin":
        raise RuntimeError("The configured account did not authenticate as an administrator.")


def send_warmup(session: requests.Session, api_base: str, profiles: list[dict[str, object]], days: int) -> None:
    if days <= 0:
        return
    today = datetime.now(timezone.utc).date()
    history: list[dict[str, object]] = []
    for profile in profiles:
        rng = random.Random(int(profile["seed"]) + 1_000_003)
        for day_offset in range(days, 0, -1):
            day = today - timedelta(days=day_offset)
            weekday_factor = 0.91 if day.weekday() >= 5 else 1.0
            if profile.get("theft_pattern"):
                daily_total = daily_energy_kwh(
                    day, float(profile["daily_kwh"]), int(profile["seed"]), profile["theft_pattern"]
                )
            elif profile.get("theft_demo"):
                progress = (days - day_offset) / max(days - 1, 1)
                consumption_factor = legacy_decline_factor(progress)
                daily_total = float(profile["daily_kwh"]) * consumption_factor * weekday_factor * rng.uniform(0.97, 1.03)
            else:
                daily_total = float(profile["daily_kwh"]) * weekday_factor * rng.uniform(0.9, 1.1)
            timestamp = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=12)
            history.append(make_reading(profile, timestamp, 86400, daily_total=daily_total))
    total = post_batches(session, api_base, history)
    print(f"Synthetic warm-up sent: {total:,} daily readings across {len(profiles)} meters and {days} days.", flush=True)


def synthetic_history_is_complete(health: dict[str, object], meter_count: int, required_days: int) -> bool:
    return (
        int(health.get("synthetic_telemetry_meters", 0)) >= meter_count
        and int(health.get("synthetic_meter_min_valid_days", 0)) >= required_days
        and int(health.get("synthetic_meter_min_history_days", 0)) >= required_days
    )


def run() -> None:
    load_local_env()
    parser = argparse.ArgumentParser(description="Send clearly marked synthetic readings for a local 1,500-meter, 250-pole Bengaluru dashboard demo.")
    parser.add_argument("--api-base", default=os.getenv("SMARTGRID_API_BASE", "http://127.0.0.1:8000").rstrip("/"))
    parser.add_argument("--count", type=int, default=int(os.getenv("SMARTGRID_SYNTHETIC_METER_COUNT", "1500")), help="Number of synthetic meters (default: 1500; six meters per pole).")
    parser.add_argument("--interval-seconds", type=int, default=int(os.getenv("SMARTGRID_SYNTHETIC_METER_INTERVAL_SECONDS", "300")), help="Seconds between fleet snapshots (default: 300).")
    parser.add_argument("--backfill-days", type=int, default=int(os.getenv("SMARTGRID_SYNTHETIC_METER_BACKFILL_DAYS", "30")), help="Synthetic daily warm-up for forecasts and the SGCC model (default: 30).")
    parser.add_argument("--seed", type=int, default=73021)
    parser.add_argument("--once", action="store_true", help="Send warm-up and one live snapshot, then exit.")
    args = parser.parse_args()
    if not 1 <= args.count <= 10000 or args.interval_seconds < 5 or not 0 <= args.backfill_days <= 365:
        parser.error("count must be 1–10000, interval-seconds at least 5, and backfill-days 0–365")

    profiles = [meter_profile(index, args.seed) for index in range(args.count)]
    api_base = args.api_base.rstrip("/")
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})
    for attempt in range(60):
        try:
            login(session, api_base)
            break
        except requests.ConnectionError:
            if attempt == 59:
                raise
            print("Waiting for the API to start before sending synthetic telemetry…", flush=True)
            time.sleep(5)
    print(f"Authenticated synthetic meter sender for {len(profiles)} meters at {api_base}.", flush=True)
    health_response = session.get(f"{api_base}/health", timeout=20)
    health_response.raise_for_status()
    health = health_response.json()
    existing_synthetic_meters = int(health.get("synthetic_telemetry_meters", 0))
    target_history_days = max(args.backfill_days, REQUIRED_CLASSIFIER_HISTORY_DAYS) if args.backfill_days else 0
    minimum_valid_days = int(health.get("synthetic_meter_min_valid_days", 0))
    minimum_history_days = int(health.get("synthetic_meter_min_history_days", 0))
    history_is_complete = synthetic_history_is_complete(health, args.count, target_history_days)
    if target_history_days and not history_is_complete:
        print(
            "Synthetic warm-up incomplete: "
            f"{existing_synthetic_meters}/{args.count} meters, "
            f"minimum {minimum_valid_days} valid days across {minimum_history_days} calendar days; "
            f"filling {target_history_days} days.",
            flush=True,
        )
        send_warmup(session, api_base, profiles, target_history_days)
        health_response = session.get(f"{api_base}/health", timeout=20)
        health_response.raise_for_status()
        health = health_response.json()
        if not synthetic_history_is_complete(health, args.count, target_history_days):
            raise RuntimeError("Synthetic warm-up finished without meeting the configured history requirement.")
        print("Synthetic warm-up verification passed for every configured meter.", flush=True)
    elif target_history_days:
        print(
            f"Synthetic warm-up already meets the {target_history_days}-day history requirement "
            f"for {existing_synthetic_meters} meters; reusing it.",
            flush=True,
        )

    refresh_profiles = [
        profile for meter_number, profile in enumerate(profiles, 1)
        if profile["theft_demo"] or profile["theft_pattern"] or meter_number in METER_SLOT_SWAPS
    ]
    if history_is_complete and target_history_days and refresh_profiles:
        print("Refreshing the synthetic theft scenario and relocated meter histories.", flush=True)
        send_warmup(session, api_base, refresh_profiles, REQUIRED_CLASSIFIER_HISTORY_DAYS)

    pattern_profiles = [profile for profile in profiles if profile.get("theft_pattern")]
    completed_through = datetime.now(timezone.utc).date() - timedelta(days=1)
    while True:
        timestamp = datetime.now(timezone.utc).replace(microsecond=0)
        readings = [make_reading(profile, timestamp, args.interval_seconds) for profile in profiles]
        try:
            yesterday = timestamp.date() - timedelta(days=1)
            if target_history_days and pattern_profiles and yesterday > completed_through:
                send_warmup(session, api_base, pattern_profiles, min((yesterday - completed_through).days, target_history_days))
                completed_through = yesterday
            accepted = post_batches(session, api_base, readings)
            print(f"{timestamp.isoformat()} synthetic live readings accepted: {accepted:,}/{len(profiles):,}.", flush=True)
        except (requests.RequestException, RuntimeError) as error:
            print(f"{timestamp.isoformat()} sender will retry after an API error: {error}", flush=True)
        if args.once:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    run()
