from __future__ import annotations

import os
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
import requests

from utils.helpers import AREA_COORDINATES


@dataclass
class WeatherSnapshot:
    temperature: float
    humidity: float
    rainfall: float
    wind_speed: float
    weather_condition: str
    source: str


class WeatherService:
    """Fetches live and recent weather, using synthetic current conditions only as fallback."""

    def __init__(self, api_key: str | None = None, timeout: int = 10) -> None:
        self.api_key = api_key or os.getenv("OPENWEATHER_API_KEY")
        self.timeout = timeout
        self.session = requests.Session()
        self._cache_lock = Lock()
        self._bundle_cache: tuple[pd.Timestamp, dict[str, Any]] | None = None
        self.cache_seconds = 300

    def fetch_live_weather(self, latitude: float, longitude: float) -> WeatherSnapshot:
        if not self.api_key:
            raise RuntimeError("OPENWEATHER_API_KEY is not configured.")
        response = self.session.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={
                "lat": latitude,
                "lon": longitude,
                "appid": self.api_key,
                "units": "metric",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        rainfall = float(payload.get("rain", {}).get("1h", 0.0))
        return WeatherSnapshot(
            temperature=float(payload["main"]["temp"]),
            humidity=float(payload["main"]["humidity"]),
            rainfall=rainfall,
            wind_speed=float(payload.get("wind", {}).get("speed", 0.0)),
            weather_condition=str(payload["weather"][0]["main"]),
            source="openweather",
        )

    def synthetic_hourly_weather(self, timestamps: pd.DatetimeIndex, area: str) -> pd.DataFrame:
        if area not in AREA_COORDINATES:
            raise KeyError(f"Unknown Bengaluru area: {area}")

        rng = np.random.default_rng(
            sum((index + 1) * ord(char) for index, char in enumerate(area))
            + int(timestamps[0].value // 3_600_000_000_000 if len(timestamps) else 0)
        )
        hour = timestamps.hour.to_numpy()
        dayofyear = timestamps.dayofyear.to_numpy()
        month = timestamps.month.to_numpy()

        base_temp = 23 + 5 * np.sin((dayofyear / 365.0) * 2 * np.pi) + 4 * np.sin(((hour - 13) / 24.0) * 2 * np.pi)
        humidity = 68 + 16 * np.sin((dayofyear / 365.0) * 2 * np.pi + 0.9) - 8 * np.sin((hour / 24.0) * 2 * np.pi)
        monthly_rain_factor = np.select(
            [np.isin(month, [6, 7, 8]), month == 9, month == 10, month == 11,
             np.isin(month, [4, 5]), np.isin(month, [1, 2, 3]), month == 12],
            [1.0, 0.8, 0.65, 0.35, 0.45, 0.18, 0.12],
            default=0.2,
        )
        rain_hour_probability = np.clip(0.025 + 0.10 * monthly_rain_factor, 0.0, 0.14)
        rain_occurs = rng.random(len(timestamps)) < rain_hour_probability
        rainfall = np.where(
            rain_occurs,
            rng.gamma(shape=1.8, scale=0.9, size=len(timestamps)) * monthly_rain_factor,
            0.0,
        )
        wind_speed = np.maximum(0.5, 1.8 + 1.2 * np.sin((hour / 24.0) * 2 * np.pi + 0.4) + rng.normal(0, 0.35, len(timestamps)))

        temperature = base_temp + rng.normal(0, 1.1, len(timestamps))
        humidity = np.clip(humidity + rng.normal(0, 4.5, len(timestamps)), 35, 98)

        conditions = np.where(
            rainfall > 3.5,
            "Thunderstorm",
            np.where(rainfall > 1.1, "Rain", np.where(humidity > 82, "Clouds", np.where(temperature > 31, "Clear", "Haze"))),
        )

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "temperature": np.round(temperature, 2),
                "humidity": np.round(humidity, 2),
                "rainfall": np.round(rainfall, 2),
                "wind_speed": np.round(wind_speed, 2),
                "weather_condition": conditions,
                "weather_source": "synthetic",
            }
        )

    def area_weather_frame(self, timestamps: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
        weather_frames: dict[str, pd.DataFrame] = {}
        for area in AREA_COORDINATES:
            weather_frames[area] = self.synthetic_hourly_weather(timestamps, area)
        return weather_frames

    @staticmethod
    def _condition_for_code(code: Any) -> str:
        try:
            numeric = int(code)
        except (TypeError, ValueError):
            return "Unknown"
        if numeric == 0:
            return "Clear"
        if numeric in {1, 2, 3}:
            return "Clouds"
        if numeric in {45, 48}:
            return "Fog"
        if 51 <= numeric <= 57:
            return "Drizzle"
        if 61 <= numeric <= 67 or 80 <= numeric <= 82:
            return "Rain"
        if 71 <= numeric <= 77 or numeric == 85 or numeric == 86:
            return "Snow"
        if numeric in {95, 96, 99}:
            return "Thunderstorm"
        return "Clouds"

    def _fetch_area_bundle(
        self,
        area: str,
        latitude: float,
        longitude: float,
        days: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], str | None]:
        try:
            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
                    "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
                    "past_days": int(days),
                    "forecast_days": 1,
                    "timezone": "Asia/Kolkata",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            current = payload["current"]
            current_row = {
                "area": area,
                "timestamp": current.get("time"),
                "latitude": latitude,
                "longitude": longitude,
                "temperature": float(current["temperature_2m"]),
                "humidity": float(current["relative_humidity_2m"]),
                "rainfall": float(current.get("precipitation", 0.0) or 0.0),
                "wind_speed": float(current.get("wind_speed_10m", 0.0) or 0.0),
                "weather_condition": self._condition_for_code(current.get("weather_code")),
                "source": "open-meteo",
            }

            hourly = payload.get("hourly", {})
            hourly_frame = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(hourly.get("time", []), errors="coerce"),
                    "temperature": pd.to_numeric(hourly.get("temperature_2m", []), errors="coerce"),
                    "humidity": pd.to_numeric(hourly.get("relative_humidity_2m", []), errors="coerce"),
                    "rainfall": pd.to_numeric(hourly.get("precipitation", []), errors="coerce"),
                    "wind_speed": pd.to_numeric(hourly.get("wind_speed_10m", []), errors="coerce"),
                    "weather_code": pd.to_numeric(hourly.get("weather_code", []), errors="coerce"),
                }
            )
            local_now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
            start = local_now - pd.Timedelta(days=int(days))
            if not hourly_frame.empty:
                hourly_frame = hourly_frame.loc[
                    hourly_frame["timestamp"].between(start, local_now, inclusive="both")
                ].copy()
                hourly_frame["date"] = hourly_frame["timestamp"].dt.strftime("%Y-%m-%d")
                daily = (
                    hourly_frame.groupby("date", as_index=False)
                    .agg(
                        temperature=("temperature", "mean"),
                        humidity=("humidity", "mean"),
                        rainfall=("rainfall", "sum"),
                        wind_speed=("wind_speed", "mean"),
                        weather_code=("weather_code", "last"),
                    )
                )
            else:
                daily = pd.DataFrame()

            history = [
                {
                    "timestamp": row.date,
                    "area": area,
                    "latitude": latitude,
                    "longitude": longitude,
                    "temperature": round(float(row.temperature), 2),
                    "humidity": round(float(row.humidity), 2),
                    "rainfall": round(float(row.rainfall), 2),
                    "wind_speed": round(float(row.wind_speed), 2),
                    "weather_condition": self._condition_for_code(row.weather_code),
                    "source": "open-meteo",
                }
                for row in daily.itertuples(index=False)
                if pd.notna(row.temperature) and pd.notna(row.humidity) and pd.notna(row.rainfall)
            ]
            return current_row, history, None
        except Exception as error:
            now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("h")
            try:
                live = self.fetch_live_weather(latitude, longitude)
                current_row = {
                    "area": area,
                    "timestamp": now.isoformat(),
                    "latitude": latitude,
                    "longitude": longitude,
                    **live.__dict__,
                }
            except Exception:
                fallback = self.synthetic_hourly_weather(pd.date_range(now, periods=1, freq="h"), area).iloc[0].to_dict()
                current_row = {
                    "area": area,
                    "timestamp": now.isoformat(),
                    "latitude": latitude,
                    "longitude": longitude,
                    "temperature": float(fallback["temperature"]),
                    "humidity": float(fallback["humidity"]),
                    "rainfall": float(fallback["rainfall"]),
                    "wind_speed": float(fallback["wind_speed"]),
                    "weather_condition": str(fallback["weather_condition"]),
                    "source": "synthetic",
                }
            # Keep the 30-day panel usable during an upstream outage, while
            # marking every generated daily value as synthetic in the payload.
            timestamps = pd.date_range(end=now, periods=int(days) * 24 + 1, freq="h")
            hourly = self.synthetic_hourly_weather(timestamps, area)
            hourly["date"] = pd.to_datetime(hourly["timestamp"]).dt.strftime("%Y-%m-%d")
            daily = hourly.groupby("date", as_index=False).agg(
                temperature=("temperature", "mean"),
                humidity=("humidity", "mean"),
                rainfall=("rainfall", "sum"),
                wind_speed=("wind_speed", "mean"),
                weather_condition=("weather_condition", lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"),
            )
            history = [
                {
                    "timestamp": row.date,
                    "area": area,
                    "latitude": latitude,
                    "longitude": longitude,
                    "temperature": round(float(row.temperature), 2),
                    "humidity": round(float(row.humidity), 2),
                    "rainfall": round(float(row.rainfall), 2),
                    "wind_speed": round(float(row.wind_speed), 2),
                    "weather_condition": str(row.weather_condition),
                    "source": "synthetic",
                }
                for row in daily.itertuples(index=False)
            ]
            return current_row, history, str(error)

    def current_weather_bundle(self, days: int = 30) -> dict[str, Any]:
        now = pd.Timestamp.now(tz="UTC")
        with self._cache_lock:
            if self._bundle_cache is not None:
                cached_at, cached = self._bundle_cache
                if (now - cached_at).total_seconds() < self.cache_seconds and cached.get("requested_days") == days:
                    return cached

            areas = list(AREA_COORDINATES.items())
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(areas)))) as pool:
                results = list(
                    pool.map(
                        lambda item: self._fetch_area_bundle(item[0], *item[1], days),
                        areas,
                    )
                )

            current = [result[0] for result in results]
            history = [row for result in results for row in result[1]]
            areas_with_history = len({row["area"] for row in history})
            error_count = sum(result[2] is not None for result in results)
            real_areas_with_history = len({
                row["area"] for row in history if row.get("source") == "open-meteo"
            })
            if areas_with_history == len(areas) and error_count == 0:
                status = "available"
                message = f"Recent weather history loaded for {areas_with_history} areas."
            elif real_areas_with_history:
                status = "partial"
                message = (f"Observed weather history loaded for {real_areas_with_history} of {len(areas)} areas; "
                           f"synthetic fallback used for the remaining areas.")
            elif areas_with_history:
                status = "synthetic_fallback"
                message = (f"Live weather service is unavailable; synthetic 30-day estimates are shown for "
                           f"{areas_with_history} areas and are not observed weather.")
            else:
                status = "unavailable"
                message = "The weather service could not be reached; 30-day weather history is unavailable."
            bundle = {
                "current": current,
                "history": history,
                "requested_days": int(days),
                "status": status,
                "message": message,
                "areas_with_history": areas_with_history,
                "real_areas_with_history": real_areas_with_history,
                "area_count": len(areas),
                "errors": error_count,
                "updated_at": now.isoformat(),
            }
            self._bundle_cache = (now, bundle)
            return bundle

    def current_area_weather(self) -> list[dict[str, Any]]:
        return self.current_weather_bundle(days=30)["current"]

    def recent_area_weather(self, days: int = 30) -> list[dict[str, Any]]:
        return self.current_weather_bundle(days=days)["history"]
