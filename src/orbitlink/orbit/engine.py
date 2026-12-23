"""Skyfield/SGP4 orbit propagation, pass prediction, and time-series link analysis."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import numpy as np
from sgp4 import omm as sgp4_omm
from sgp4.api import Satrec
from skyfield.api import EarthSatellite, load, wgs84

from orbitlink.models import GroundStation, LinkConfig, PassAnalysis, PassWindow
from orbitlink.orbit.ingest import parse_tle_lines
from orbitlink.rf.link_budget import compute_link_budget


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_timescale():
    """Return a Skyfield timescale using built-in tables (no network required)."""
    return load.timescale(builtin=True)


def build_satellite_from_omm(omm_dict: dict[str, Any], ts=None) -> EarthSatellite:
    """Build a Skyfield EarthSatellite from a CCSDS OMM dict via SGP4."""
    ts = ts or get_timescale()
    satrec = Satrec()
    sgp4_omm.initialize(satrec, omm_dict)
    return EarthSatellite.from_satrec(satrec, ts)


def build_satellite_from_tle(name: str, line1: str, line2: str, ts=None) -> EarthSatellite:
    """Build a Skyfield EarthSatellite from legacy TLE lines."""
    ts = ts or get_timescale()
    clean_name, l1, l2 = parse_tle_lines(name, line1, line2)
    return EarthSatellite(l1, l2, clean_name, ts)


def _station_to_topos(station: GroundStation):
    return wgs84.latlon(
        latitude_degrees=station.latitude_deg,
        longitude_degrees=station.longitude_deg,
        elevation_m=station.altitude_m,
    )


def predict_passes(
    satellite: EarthSatellite,
    station: GroundStation,
    start_utc: datetime,
    duration_hours: float = 24.0,
    min_elevation_deg: float = 10.0,
    ts=None,
) -> list[PassWindow]:
    """Predict AOS/TCA/LOS pass windows above ``min_elevation_deg`` using Skyfield root finding."""
    if not (0.0 <= min_elevation_deg < 90.0):
        raise ValueError("min_elevation_deg must be in [0, 90)")
    if duration_hours <= 0:
        raise ValueError("duration_hours must be positive")

    ts = ts or get_timescale()
    t_start_dt = _ensure_utc(start_utc)
    t_end_dt = t_start_dt + timedelta(hours=duration_hours)
    t0 = ts.from_datetime(t_start_dt)
    t1 = ts.from_datetime(t_end_dt)

    observer = _station_to_topos(station)
    times, events = satellite.find_events(observer, t0, t1, altitude_degrees=min_elevation_deg)

    passes: list[PassWindow] = []
    aos_dt: datetime | None = None
    tca_dt: datetime | None = None
    max_el_deg: float | None = None

    for ti, event in zip(times, events):
        evt_dt = ti.utc_datetime()
        if event == 0:  # AOS (rise)
            aos_dt = evt_dt
            tca_dt = None
            max_el_deg = None
        elif event == 1:  # TCA (culmination)
            if aos_dt is not None:
                tca_dt = evt_dt
                alt, _, _ = (satellite - observer).at(ti).altaz()
                max_el_deg = float(alt.degrees)
        elif event == 2:  # LOS (set)
            if aos_dt is not None:
                if tca_dt is None or max_el_deg is None:
                    mid_dt = aos_dt + (evt_dt - aos_dt) / 2
                    t_mid = ts.from_datetime(mid_dt)
                    alt, _, _ = (satellite - observer).at(t_mid).altaz()
                    tca_dt = mid_dt
                    max_el_deg = float(alt.degrees)
                passes.append(
                    PassWindow(
                        aos_utc=aos_dt,
                        tca_utc=tca_dt,
                        los_utc=evt_dt,
                        max_elevation_deg=max_el_deg,
                    )
                )
            aos_dt = None
            tca_dt = None
            max_el_deg = None

    return passes


def sample_pass(
    satellite: EarthSatellite,
    station: GroundStation,
    pass_window: PassWindow,
    step_s: float = 5.0,
    ts=None,
) -> dict[str, Any]:
    """Sample azimuth, elevation, slant range, range rate, and ground track across a pass."""
    if step_s <= 0:
        raise ValueError("step_s must be positive")

    ts = ts or get_timescale()
    total_s = pass_window.duration_s
    offsets_s = np.arange(0.0, total_s, step_s, dtype=float)
    if offsets_s.size == 0 or offsets_s[-1] < total_s:
        offsets_s = np.append(offsets_s, total_s)

    timestamps_utc = [pass_window.aos_utc + timedelta(seconds=float(s)) for s in offsets_s]
    t = ts.from_datetimes(timestamps_utc)

    observer = _station_to_topos(station)
    topocentric = (satellite - observer).at(t)

    alt, az, distance = topocentric.altaz()
    # frame_latlon_and_rates returns (lat, lon, range, lat_rate, lon_rate, range_rate)
    _, _, _, _, _, range_rate = topocentric.frame_latlon_and_rates(observer)

    geocentric = satellite.at(t)
    subpoint = wgs84.subpoint(geocentric)

    return {
        "timestamps_utc": timestamps_utc,
        "azimuth_deg": np.asarray(az.degrees, dtype=float),
        "elevation_deg": np.asarray(alt.degrees, dtype=float),
        "slant_range_m": np.asarray(distance.m, dtype=float),
        "range_rate_m_s": np.asarray(range_rate.m_per_s, dtype=float),
        "sub_lat_deg": np.asarray(subpoint.latitude.degrees, dtype=float),
        "sub_lon_deg": np.asarray(subpoint.longitude.degrees, dtype=float),
    }


def analyze_pass(
    satellite: EarthSatellite,
    station: GroundStation,
    pass_window: PassWindow,
    config: LinkConfig,
    step_s: float = 5.0,
    atm_loss_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    atm_loss_source: str = "Neglected (clear-sky)",
    ts=None,
) -> PassAnalysis:
    """Combine orbit sampling with link-budget analysis for a single pass window."""
    samples = sample_pass(satellite, station, pass_window, step_s=step_s, ts=ts)
    el_deg = samples["elevation_deg"]

    if atm_loss_fn is not None:
        atm_loss = np.asarray(atm_loss_fn(el_deg), dtype=float)
    else:
        atm_loss = np.zeros_like(el_deg, dtype=float)

    budget = compute_link_budget(
        config=config,
        slant_range_m=samples["slant_range_m"],
        atm_loss_db=atm_loss,
        range_rate_m_s=samples["range_rate_m_s"],
        atm_loss_source=atm_loss_source,
    )

    timestamps = samples["timestamps_utc"]
    dt_s = np.array(
        [(timestamps[i + 1] - timestamps[i]).total_seconds() for i in range(len(timestamps) - 1)],
        dtype=float,
    )
    margin = np.asarray(budget.margin_db, dtype=float)
    # Trapezoidal-style interval integration: interval counts as usable if both endpoints close
    interval_usable = (margin[:-1] >= 0.0) & (margin[1:] >= 0.0)
    visible_duration_s = float(pass_window.duration_s)
    usable_duration_s = float(np.sum(dt_s[interval_usable]))
    usable_fraction = (usable_duration_s / visible_duration_s) if visible_duration_s > 0 else 0.0

    return PassAnalysis(
        pass_window=pass_window,
        timestamps_utc=timestamps,
        azimuth_deg=samples["azimuth_deg"],
        elevation_deg=el_deg,
        slant_range_m=samples["slant_range_m"],
        range_rate_m_s=samples["range_rate_m_s"],
        sub_lat_deg=samples["sub_lat_deg"],
        sub_lon_deg=samples["sub_lon_deg"],
        budget=budget,
        visible_duration_s=visible_duration_s,
        usable_duration_s=usable_duration_s,
        usable_fraction=usable_fraction,
    )
