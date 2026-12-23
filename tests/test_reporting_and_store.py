"""Verify SQLite persistence, CSV exports, and PDF engineering report generation."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orbitlink.models import GroundStation, LinkConfig, WeatherNowcast
from orbitlink.orbit.engine import analyze_pass, build_satellite_from_omm, get_timescale, predict_passes
from orbitlink.orbit.ingest import omm_dict_to_record
from orbitlink.reporting.csv_export import pass_samples_to_csv_bytes, passes_to_csv_bytes
from orbitlink.rf.antenna import size_receiving_antenna
from orbitlink.store.db import list_runs, load_run_summary, save_run

DHAKA = GroundStation(name="Dhaka", latitude_deg=23.81, longitude_deg=90.41, altitude_m=10.0)
CONFIG = LinkConfig(
    frequency_hz=2.0e9,
    tx_power_dbm=30.0,
    tx_gain_dbi=10.0,
    rx_gain_dbi=20.0,
    bandwidth_hz=1.0e6,
    noise_figure_db=3.0,
    required_snr_db=10.0,
    other_loss_db=3.0,
)
DEMO_OMM = {
    "OBJECT_NAME": "ORBITLINK-TEST-550",
    "OBJECT_ID": "2026-001A",
    "EPOCH": "2026-12-22T00:00:00.000000",
    "MEAN_MOTION": 15.055,
    "ECCENTRICITY": 0.0001,
    "INCLINATION": 53.0,
    "RA_OF_ASC_NODE": 120.0,
    "ARG_OF_PERICENTER": 0.0,
    "MEAN_ANOMALY": 0.0,
    "EPHEMERIS_TYPE": 0,
    "CLASSIFICATION_TYPE": "U",
    "NORAD_CAT_ID": 100001,
    "ELEMENT_SET_NO": 1,
    "REV_AT_EPOCH": 1,
    "BSTAR": 0.0,
    "MEAN_MOTION_DOT": 0.0,
    "MEAN_MOTION_DDOT": 0.0,
}


def _sample_analyses():
    ts = get_timescale()
    sat = build_satellite_from_omm(DEMO_OMM, ts=ts)
    start_utc = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
    passes = predict_passes(sat, DHAKA, start_utc, duration_hours=24.0, min_elevation_deg=10.0, ts=ts)
    analyses = [analyze_pass(sat, DHAKA, pw, CONFIG, step_s=10.0, ts=ts) for pw in passes[:2]]
    return analyses, start_utc


def test_sqlite_save_list_and_load(tmp_path: Path) -> None:
    analyses, start_utc = _sample_analyses()
    db_path = tmp_path / "test_orbitlink.db"
    omm_rec = omm_dict_to_record(DEMO_OMM)
    dish = size_receiving_antenna(CONFIG, 550_000.0, 30.0, design_margin_db=3.0, atm_loss_db=0.34)

    run_id = save_run(
        db_path=db_path,
        satellite_name="ORBITLINK-TEST-550",
        norad_cat_id=100001,
        station=DHAKA,
        link_config=CONFIG,
        analyses=analyses,
        atm_mode="Clear-sky",
        min_elevation_deg=10.0,
        duration_hours=24.0,
        omm_record=omm_rec,
        reference_utc=start_utc,
        dish_sizing=dish,
    )
    assert run_id == 1

    runs = list_runs(db_path)
    assert len(runs) == 1
    assert runs[0]["satellite_name"] == "ORBITLINK-TEST-550"
    assert runs[0]["station_name"] == "Dhaka"
    assert runs[0]["pass_count"] == len(analyses)

    loaded = load_run_summary(db_path, run_id)
    assert loaded is not None
    assert len(loaded["passes"]) == len(analyses)


def test_csv_exports_produce_headers_and_rows() -> None:
    analyses, _ = _sample_analyses()
    summary_csv = passes_to_csv_bytes(analyses).decode("utf-8")
    assert "AOS (UTC)" in summary_csv
    assert "Usable (min)" in summary_csv
    assert len(summary_csv.strip().splitlines()) == len(analyses) + 1

    detail_csv = pass_samples_to_csv_bytes(analyses[0]).decode("utf-8")
    assert "doppler_khz" in detail_csv
    assert "fspl_db" in detail_csv
    assert len(detail_csv.strip().splitlines()) > 5


@pytest.mark.skipif(importlib.util.find_spec("reportlab") is None, reason="reportlab not installed")
def test_pdf_report_generates_valid_pdf_bytes() -> None:
    from orbitlink.reporting.pdf_report import generate_pdf_report_bytes

    analyses, start_utc = _sample_analyses()
    omm_rec = omm_dict_to_record(DEMO_OMM)
    dish = size_receiving_antenna(CONFIG, 550_000.0, 30.0, design_margin_db=3.0, atm_loss_db=0.34)
    weather = WeatherNowcast(
        available=False,
        station_name="Dhaka",
        observed_utc=None,
        message="Weather service unavailable; retaining statistical ITU-R P.618 value.",
    )

    pdf_bytes = generate_pdf_report_bytes(
        satellite_name="ORBITLINK-TEST-550",
        norad_cat_id=100001,
        station=DHAKA,
        link_config=CONFIG,
        analyses=analyses,
        omm_record=omm_rec,
        reference_utc=start_utc,
        dish_sizing=dish,
        weather=weather,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000
