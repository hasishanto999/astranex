"""Open-Meteo weather client with CC BY 4.0 attribution and safe fallback."""

from __future__ import annotations

from datetime import datetime, timezone

import requests

from orbitlink.models import GroundStation, WeatherNowcast

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"


def fetch_open_meteo_weather(
    station: GroundStation,
    timeout_s: float = 5.0,
) -> WeatherNowcast:
    """Fetch current surface meteorology and freezing-level height for ``station``.

    On any network, timeout, HTTP, or parsing error, returns ``WeatherNowcast(available=False, ...)``
    so callers can report the outage and retain the long-term ITU-R P.618 design result.
    """
    params = {
        "latitude": station.latitude_deg,
        "longitude": station.longitude_deg,
        "hourly": (
            "temperature_2m,relative_humidity_2m,surface_pressure,"
            "precipitation,freezing_level_height"
        ),
        "forecast_days": 1,
        "timezone": "UTC",
    }

    try:
        response = requests.get(OPEN_METEO_URL, params=params, timeout=timeout_s)
        response.raise_for_status()
        payload = response.json()
        hourly = payload["hourly"]
        times: list[str] = hourly["time"]

        # Select the hourly slot closest to current UTC time
        now_utc = datetime.now(timezone.utc)
        parsed_times = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in times]
        idx = min(range(len(parsed_times)), key=lambda i: abs((parsed_times[i] - now_utc).total_seconds()))

        return WeatherNowcast(
            available=True,
            station_name=station.name,
            observed_utc=parsed_times[idx],
            temperature_c=float(hourly["temperature_2m"][idx]),
            relative_humidity_pct=float(hourly["relative_humidity_2m"][idx]),
            surface_pressure_hpa=float(hourly["surface_pressure"][idx]),
            precipitation_mm_h=float(hourly["precipitation"][idx]),
            freezing_level_m=float(hourly["freezing_level_height"][idx]),
            source=ATTRIBUTION,
            message="Live hourly nowcast estimate (not ground-measured; dish sizing uses P.618).",
        )
    except Exception as exc:  # noqa: BLE001 — intentionally convert any API failure into fallback state
        return WeatherNowcast(
            available=False,
            station_name=station.name,
            observed_utc=None,
            source=ATTRIBUTION,
            message=f"Weather service unavailable ({exc}); retaining statistical ITU-R P.618 value.",
        )
