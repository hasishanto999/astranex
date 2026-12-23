"""Verify Open-Meteo fallback behavior and (when itur is installed) Table IV values."""

from __future__ import annotations

import importlib.util

import pytest
import requests

from orbitlink.models import GroundStation
from orbitlink.weather.open_meteo import ATTRIBUTION, fetch_open_meteo_weather

DHAKA = GroundStation(name="Dhaka", latitude_deg=23.81, longitude_deg=90.41, altitude_m=10.0)


def test_weather_service_failure_reports_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args, **kwargs):
        raise requests.ConnectionError("Simulated network outage")

    monkeypatch.setattr(requests, "get", _fail)

    nowcast = fetch_open_meteo_weather(DHAKA, timeout_s=1.0)
    assert nowcast.available is False
    assert "unavailable" in nowcast.message.lower()
    assert "p.618" in nowcast.message.lower()
    assert nowcast.source == ATTRIBUTION


@pytest.mark.skipif(importlib.util.find_spec("itur") is None, reason="itur not installed")
@pytest.mark.parametrize(
    ("freq_ghz", "p_pct", "expected_db", "tol_db"),
    [
        (2.0, 1.0, 0.24, 0.15),
        (2.0, 0.1, 0.34, 0.15),
        (12.0, 1.0, 3.1, 1.0),
        (12.0, 0.1, 8.3, 1.5),
        (20.0, 1.0, 10.3, 2.0),
        (20.0, 0.1, 24.7, 3.5),
    ],
)
def test_table_iv_dhaka_p618(freq_ghz: float, p_pct: float, expected_db: float, tol_db: float) -> None:
    from orbitlink.rf.atmosphere import p618_total_loss_db

    loss_db = p618_total_loss_db(
        station=DHAKA,
        frequency_hz=freq_ghz * 1e9,
        elevation_deg=30.0,
        unavailability_pct=p_pct,
        dish_diameter_m=1.2,
    )
    assert loss_db == pytest.approx(expected_db, abs=tol_db)


@pytest.mark.skipif(importlib.util.find_spec("itur") is None, reason="itur not installed")
def test_nowcast_attenuation_dry_and_rainy() -> None:
    from datetime import datetime, timezone

    from orbitlink.models import WeatherNowcast
    from orbitlink.rf.atmosphere import nowcast_attenuation_db

    dry = WeatherNowcast(
        available=True,
        station_name="Dhaka",
        observed_utc=datetime(2026, 12, 23, 6, 0, tzinfo=timezone.utc),
        temperature_c=23.7,
        relative_humidity_pct=55.0,
        surface_pressure_hpa=1014.8,
        precipitation_mm_h=0.0,
        freezing_level_m=5120.0,
    )
    rainy = WeatherNowcast(
        available=True,
        station_name="Dhaka",
        observed_utc=datetime(2026, 12, 23, 6, 0, tzinfo=timezone.utc),
        temperature_c=23.7,
        relative_humidity_pct=90.0,
        surface_pressure_hpa=1008.0,
        precipitation_mm_h=25.0,
        freezing_level_m=5120.0,
    )

    dry_loss = nowcast_attenuation_db(DHAKA, 12.0e9, 30.0, dry)
    rain_loss = nowcast_attenuation_db(DHAKA, 12.0e9, 30.0, rainy)
    assert 0.01 < dry_loss < 1.0
    assert rain_loss > dry_loss + 1.0
