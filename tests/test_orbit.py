"""Verify offline OMM ingestion, epoch age, pass prediction, and Doppler sign."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orbitlink.models import GroundStation, LinkConfig
from orbitlink.orbit.engine import (
    analyze_pass,
    build_satellite_from_omm,
    build_satellite_from_tle,
    get_timescale,
    predict_passes,
)
from orbitlink.orbit.ingest import load_omm_from_file, omm_dict_to_record, parse_tle_lines

DHAKA = GroundStation(name="Dhaka", latitude_deg=23.81, longitude_deg=90.41, altitude_m=10.0)

SYNTHETIC_LEO_OMM = {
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
    "NORAD_CAT_ID": 100001,  # 6-digit post-July-2026 catalog ID (OMM only!)
    "ELEMENT_SET_NO": 999,
    "REV_AT_EPOCH": 1,
    "BSTAR": 0.0,
    "MEAN_MOTION_DOT": 0.0,
    "MEAN_MOTION_DDOT": 0.0,
}

EXAMPLE_CONFIG = LinkConfig(
    frequency_hz=2.0e9,
    tx_power_dbm=30.0,
    tx_gain_dbi=10.0,
    rx_gain_dbi=20.0,
    bandwidth_hz=1.0e6,
    noise_figure_db=3.0,
    required_snr_db=10.0,
    other_loss_db=3.0,
)


def test_omm_record_handles_6_digit_id_and_epoch_age(tmp_path: Path) -> None:
    omm_file = tmp_path / "test_omm.json"
    omm_file.write_text(json.dumps([SYNTHETIC_LEO_OMM]), encoding="utf-8")

    records = load_omm_from_file(omm_file)
    assert len(records) == 1
    rec = records[0]
    assert rec.norad_cat_id == 100001
    ref_time = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    assert rec.age_hours(ref_time) == pytest.approx(24.0, abs=1e-6)


def test_tle_validation_rejects_bad_lines() -> None:
    with pytest.raises(ValueError):
        parse_tle_lines("BAD", "INVALID LINE 1", "INVALID LINE 2")


def test_pass_prediction_and_doppler_over_dhaka() -> None:
    ts = get_timescale()
    sat = build_satellite_from_omm(SYNTHETIC_LEO_OMM, ts=ts)
    start_utc = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)

    t0 = time.perf_counter()
    passes = predict_passes(sat, DHAKA, start_utc, duration_hours=24.0, min_elevation_deg=10.0, ts=ts)
    elapsed_s = time.perf_counter() - t0

    # Proposal Table VIII acceptance target: 24 h prediction under 10 s
    assert elapsed_s < 10.0
    assert len(passes) >= 1

    best_pass = max(passes, key=lambda p: p.max_elevation_deg)
    assert best_pass.duration_s > 60.0
    assert best_pass.aos_utc < best_pass.tca_utc < best_pass.los_utc

    analysis = analyze_pass(sat, DHAKA, best_pass, EXAMPLE_CONFIG, step_s=2.0, ts=ts)
    assert analysis.elevation_deg[0] == pytest.approx(10.0, abs=0.5)
    assert analysis.elevation_deg[-1] == pytest.approx(10.0, abs=0.5)
    # Approaching at AOS -> positive Doppler; receding at LOS -> negative Doppler
    assert analysis.budget.doppler_hz[0] > 0.0
    assert analysis.budget.doppler_hz[-1] < 0.0
    assert analysis.usable_duration_s <= analysis.visible_duration_s
    assert 0.0 <= analysis.usable_fraction <= 1.0


def test_legacy_tle_fallback_builds_satellite() -> None:
    # Well-known ISS-style valid checksum TLE format check
    name = "ISS (ZARYA)"
    l1 = "1 25544U 98067A   26356.00000000  .00016717  00000-0  29812-3 0  9990"
    l2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350400000"
    sat = build_satellite_from_tle(name, l1, l2)
    t_start = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
    passes = predict_passes(sat, DHAKA, t_start, duration_hours=24.0, min_elevation_deg=10.0)
    assert isinstance(passes, list)
    assert len(passes) >= 1
    assert passes[0].los_utc > passes[0].aos_utc
