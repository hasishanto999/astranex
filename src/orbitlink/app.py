r"""OrbitLink Streamlit Dashboard (v1.0).

Run from E:\orbitlink:
    python -m streamlit run src/orbitlink/app.py
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure src/ is importable when launched directly (e.g., Streamlit Community Cloud)
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from orbitlink.models import (
    DishSizingResult,
    GroundStation,
    LinkConfig,
    OMMRecord,
    PassAnalysis,
    WeatherNowcast,
)
from orbitlink.orbit.engine import (
    analyze_pass,
    build_satellite_from_omm,
    build_satellite_from_tle,
    get_timescale,
    predict_passes,
)
from orbitlink.orbit.ingest import fetch_celestrak_omm, omm_dict_to_record
from orbitlink.reporting.csv_export import (
    pass_samples_to_csv_bytes,
    pass_samples_to_dataframe,
    passes_to_csv_bytes,
    passes_to_dataframe,
)
from orbitlink.reporting.pdf_report import generate_pdf_report_bytes
from orbitlink.rf.antenna import size_receiving_antenna
from orbitlink.rf.atmosphere import nowcast_attenuation_db, p618_total_loss_db
from orbitlink.store.db import DEFAULT_DB_PATH, list_runs, save_run
from orbitlink.weather.open_meteo import ATTRIBUTION as WEATHER_ATTRIBUTION
from orbitlink.weather.open_meteo import fetch_open_meteo_weather

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
LOGO_IMG = str(ASSETS_DIR / "astranex_logo.png")
ICON_IMG = str(ASSETS_DIR / "astranex_icon.png")

# Cohesive aerospace palette (readable in both light and dark modes)
COL_PRIMARY = "#1D4ED8"
COL_TEAL = "#0D9488"
COL_VIOLET = "#6D28D9"
COL_AMBER = "#D97706"
COL_ALERT = "#DC2626"
COL_SLATE = "#64748B"

# Built-in offline demo satellite (matches proposal 550 km circular LEO example)
DEMO_OMM: dict[str, Any] = {
    "OBJECT_NAME": "ASTRANEX-DEMO-550",
    "OBJECT_ID": "2026-001A",
    "EPOCH": datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00.000000"),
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

STATION_PRESETS: dict[str, tuple[float, float, float]] = {
    "Dhaka (AIUB area)": (23.8223, 90.4274, 10.0),
    "Dhaka (Proposal ref)": (23.81, 90.41, 10.0),
    "Kaliakoir, Gazipur": (24.0667, 90.2167, 15.0),
    "Chattogram": (22.3569, 91.7832, 12.0),
}

st.set_page_config(
    page_title="AstraNex — LEO satellite pass & link intelligence",
    page_icon=ICON_IMG if Path(ICON_IMG).exists() else ":material/satellite_alt:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_celestrak_omm(catnr: int) -> list[dict[str, Any]]:
    records = fetch_celestrak_omm(catnr=catnr, cache_dir=Path("data/cache"), max_age_hours=12.0)
    return [r.raw for r in records]


@st.cache_data(ttl=900, show_spinner=False)
def _cached_weather(name: str, lat: float, lon: float, alt_m: float) -> WeatherNowcast:
    return fetch_open_meteo_weather(GroundStation(name, lat, lon, alt_m), timeout_s=5.0)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_p618_curve(
    lat: float,
    lon: float,
    alt_m: float,
    freq_hz: float,
    unavail_pct: float,
    dish_d_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    station = GroundStation("station", lat, lon, alt_m)
    grid = np.arange(5.0, 91.0, 2.0)
    losses = np.array(
        [
            p618_total_loss_db(station, freq_hz, float(el), unavailability_pct=unavail_pct, dish_diameter_m=dish_d_m)
            for el in grid
        ],
        dtype=float,
    )
    return grid, losses


def _estimate_altitude_m(mean_motion_rev_day: float | None) -> float:
    """Estimate circular-orbit altitude (m) from mean motion (rev/day)."""
    if not mean_motion_rev_day or mean_motion_rev_day <= 0:
        return 550_000.0
    mu = 3.986_004_418e14
    n_rad_s = (mean_motion_rev_day * 2.0 * math.pi) / 86400.0
    r_sat = (mu / (n_rad_s**2)) ** (1.0 / 3.0)
    return max(r_sat - 6_371_000.0, 150_000.0)


def _render_sidebar() -> dict[str, Any]:
    if Path(LOGO_IMG).exists() and Path(ICON_IMG).exists():
        st.logo(LOGO_IMG, icon_image=ICON_IMG, size="large")

    with st.sidebar:
        st.caption("Configure your orbit, ground station, and RF budget, then run an analysis.")

        with st.expander("Orbital data", icon=":material/satellite_alt:", expanded=True):
            orbit_source = st.selectbox(
                "Element source",
                [
                    "Demo 550 km LEO (Offline)",
                    "CelesTrak OMM (NORAD ID)",
                    "Upload OMM JSON",
                    "Paste legacy TLE",
                ],
                index=0,
            )
            catnr = 25544
            uploaded_omm = None
            tle_name, tle_l1, tle_l2 = "ISS (ZARYA)", "", ""
            if orbit_source == "CelesTrak OMM (NORAD ID)":
                catnr = int(st.number_input("NORAD catalog ID", min_value=1, value=25544, step=1))
            elif orbit_source == "Upload OMM JSON":
                uploaded_omm = st.file_uploader("CCSDS OMM JSON file", type=["json"])
            elif orbit_source == "Paste legacy TLE":
                tle_name = st.text_input("Satellite name", value="ISS (ZARYA)")
                tle_l1 = st.text_input(
                    "TLE line 1",
                    value="1 25544U 98067A   26356.00000000  .00016717  00000-0  29812-3 0  9990",
                )
                tle_l2 = st.text_input(
                    "TLE line 2",
                    value="2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350400000",
                )

        with st.expander("Ground station", icon=":material/location_on:", expanded=True):
            preset = st.selectbox("Site preset", [*STATION_PRESETS.keys(), "Custom"], index=1)
            if preset == "Custom":
                st_name = st.text_input("Station name", value="Custom station")
                lat = st.number_input("Latitude (°)", min_value=-90.0, max_value=90.0, value=23.81, format="%.4f")
                lon = st.number_input("Longitude (°)", min_value=-180.0, max_value=180.0, value=90.41, format="%.4f")
                alt_m = st.number_input("Altitude (m)", min_value=-100.0, max_value=9000.0, value=10.0, step=1.0)
            else:
                st_name = preset
                lat, lon, alt_m = STATION_PRESETS[preset]
                st.caption(f":material/my_location: {lat:.4f}°, {lon:.4f}° · {alt_m:.0f} m ASL")

        with st.expander("RF link parameters", icon=":material/cell_tower:", expanded=False):
            c_f, c_b = st.columns(2)
            with c_f:
                freq_ghz = st.number_input("Frequency (GHz)", min_value=0.1, max_value=100.0, value=2.0, step=0.5)
            with c_b:
                bandwidth_mhz = st.number_input("Bandwidth (MHz)", min_value=0.001, max_value=5000.0, value=1.0, step=0.5)

            c_pt, c_gt = st.columns(2)
            with c_pt:
                tx_power_dbm = st.number_input("Tx power (dBm)", value=30.0, step=1.0)
            with c_gt:
                tx_gain_dbi = st.number_input("Tx gain (dBi)", value=10.0, step=0.5)

            rx_mode = st.segmented_control(
                "Receive antenna gain",
                options=["Manual", "Auto-size dish"],
                default="Manual",
                required=True,
                width="stretch",
            )
            rx_gain_manual_dbi = st.number_input(
                "Manual Rx gain (dBi)",
                value=20.0,
                step=0.5,
                disabled=(rx_mode != "Manual"),
            )

            c_nf, c_snr = st.columns(2)
            with c_nf:
                noise_figure_db = st.number_input("Noise figure (dB)", min_value=0.0, max_value=30.0, value=3.0, step=0.5)
            with c_snr:
                required_snr_db = st.number_input("Required SNR (dB)", value=10.0, step=0.5)

            other_loss_db = st.number_input("Other losses (dB)", min_value=0.0, max_value=30.0, value=3.0, step=0.5)

        with st.expander("Atmosphere & dish sizing", icon=":material/thunderstorm:", expanded=False):
            atm_mode = st.selectbox(
                "Atmospheric model",
                ["ITU-R P.618 (long-term)", "Clear-sky (0 dB)"],
                index=0,
            )
            unavail_pct = st.selectbox("Annual unavailability (%)", [0.01, 0.1, 1.0, 5.0], index=1)
            c_el, c_md = st.columns(2)
            with c_el:
                design_el_deg = st.number_input("Design el. (°)", min_value=5.0, max_value=85.0, value=30.0, step=5.0)
            with c_md:
                design_margin_db = st.number_input("Design margin (dB)", min_value=0.0, max_value=20.0, value=3.0, step=0.5)
            dish_eff = st.number_input("Dish efficiency (η)", min_value=0.1, max_value=0.95, value=0.55, step=0.05)
            use_weather = st.toggle("Check live weather (Open-Meteo)", value=False)

        with st.expander("Prediction window", icon=":material/schedule:", expanded=False):
            now_utc = datetime.now(timezone.utc)
            start_date = st.date_input("Start date (UTC)", value=now_utc.date())
            start_hour = st.slider("Start hour (UTC)", 0, 23, value=0)
            c_dur, c_mask = st.columns(2)
            with c_dur:
                duration_hours = st.number_input("Duration (h)", min_value=1.0, max_value=168.0, value=24.0, step=6.0)
            with c_mask:
                min_el_deg = st.number_input("El. mask (°)", min_value=0.0, max_value=85.0, value=10.0, step=1.0)
            step_s = st.number_input("Sample step (s)", min_value=1.0, max_value=60.0, value=5.0, step=1.0)
            save_to_db = st.toggle("Save run to SQLite", value=True)

        st.space("small")
        run_clicked = st.button("Run analysis", type="primary", icon=":material/rocket_launch:", width="stretch")

    start_utc = datetime(start_date.year, start_date.month, start_date.day, start_hour, 0, tzinfo=timezone.utc)
    return {
        "orbit_source": orbit_source,
        "catnr": catnr,
        "uploaded_omm": uploaded_omm,
        "tle": (tle_name, tle_l1, tle_l2),
        "station": GroundStation(st_name, float(lat), float(lon), float(alt_m)),
        "freq_hz": float(freq_ghz) * 1e9,
        "tx_power_dbm": float(tx_power_dbm),
        "tx_gain_dbi": float(tx_gain_dbi),
        "rx_mode": "Auto-Size Dish" if rx_mode == "Auto-size dish" else "Manual",
        "rx_gain_manual_dbi": float(rx_gain_manual_dbi),
        "bandwidth_hz": float(bandwidth_mhz) * 1e6,
        "noise_figure_db": float(noise_figure_db),
        "required_snr_db": float(required_snr_db),
        "other_loss_db": float(other_loss_db),
        "atm_mode": atm_mode,
        "unavail_pct": float(unavail_pct),
        "design_el_deg": float(design_el_deg),
        "design_margin_db": float(design_margin_db),
        "dish_eff": float(dish_eff),
        "use_weather": use_weather,
        "start_utc": start_utc,
        "duration_hours": float(duration_hours),
        "min_el_deg": float(min_el_deg),
        "step_s": float(step_s),
        "save_to_db": save_to_db,
        "run_clicked": run_clicked,
    }


def _execute_analysis(params: dict[str, Any]) -> dict[str, Any]:
    ts = get_timescale()
    station: GroundStation = params["station"]
    orbit_source = params["orbit_source"]

    omm_record: OMMRecord | None = None
    orbit_alt_m = 550_000.0
    if orbit_source == "Demo 550 km LEO (Offline)":
        omm_dict = dict(DEMO_OMM)
        omm_record = omm_dict_to_record(omm_dict, source="Built-in demo OMM (550 km circular)")
        sat = build_satellite_from_omm(omm_dict, ts=ts)
        sat_name, norad_id = omm_record.object_name, omm_record.norad_cat_id
    elif orbit_source == "CelesTrak OMM (NORAD ID)":
        raw_list = _cached_celestrak_omm(params["catnr"])
        omm_dict = raw_list[0]
        omm_record = omm_dict_to_record(omm_dict, source="CelesTrak GP JSON (OMM)")
        sat = build_satellite_from_omm(omm_dict, ts=ts)
        sat_name, norad_id = omm_record.object_name, omm_record.norad_cat_id
        orbit_alt_m = _estimate_altitude_m(omm_dict.get("MEAN_MOTION"))
    elif orbit_source == "Upload OMM JSON":
        uploaded = params["uploaded_omm"]
        if uploaded is None:
            raise ValueError("Please upload a CCSDS OMM JSON file first.")
        payload = json.loads(uploaded.getvalue().decode("utf-8"))
        omm_dict = payload[0] if isinstance(payload, list) else payload
        omm_record = omm_dict_to_record(omm_dict, source=f"Uploaded OMM ({uploaded.name})")
        sat = build_satellite_from_omm(omm_dict, ts=ts)
        sat_name, norad_id = omm_record.object_name, omm_record.norad_cat_id
        orbit_alt_m = _estimate_altitude_m(omm_dict.get("MEAN_MOTION"))
    else:
        tle_name, tle_l1, tle_l2 = params["tle"]
        sat = build_satellite_from_tle(tle_name, tle_l1, tle_l2, ts=ts)
        sat_name = tle_name.strip() or "TLE-SAT"
        norad_id = tle_l1.split()[1] if len(tle_l1.split()) > 1 else "LEGACY"

    base_config = LinkConfig(
        frequency_hz=params["freq_hz"],
        tx_power_dbm=params["tx_power_dbm"],
        tx_gain_dbi=params["tx_gain_dbi"],
        rx_gain_dbi=params["rx_gain_manual_dbi"],
        bandwidth_hz=params["bandwidth_hz"],
        noise_figure_db=params["noise_figure_db"],
        required_snr_db=params["required_snr_db"],
        other_loss_db=params["other_loss_db"],
    )

    use_p618 = params["atm_mode"].startswith("ITU-R P.618")

    def _sizing_loss(d_m: float) -> float:
        if not use_p618:
            return 0.0
        return p618_total_loss_db(
            station=station,
            frequency_hz=params["freq_hz"],
            elevation_deg=params["design_el_deg"],
            unavailability_pct=params["unavail_pct"],
            dish_diameter_m=d_m,
        )

    dish_sizing: DishSizingResult = size_receiving_antenna(
        config=base_config,
        orbit_altitude_m=orbit_alt_m,
        design_elevation_deg=params["design_el_deg"],
        design_margin_db=params["design_margin_db"],
        efficiency=params["dish_eff"],
        atm_loss_fn=_sizing_loss if use_p618 else None,
        atm_loss_db=0.0,
    )

    if params["rx_mode"] == "Auto-Size Dish":
        effective_rx_gain = dish_sizing.required_gain_dbi
        rx_source = (
            f"Auto-sized ({dish_sizing.recommended_antenna}) for "
            f"{params['design_el_deg']:.0f}° el., M_d={params['design_margin_db']:.1f} dB"
        )
    else:
        effective_rx_gain = params["rx_gain_manual_dbi"]
        rx_source = "User input (manual ground station antenna gain)"

    final_config = LinkConfig(
        frequency_hz=params["freq_hz"],
        tx_power_dbm=params["tx_power_dbm"],
        tx_gain_dbi=params["tx_gain_dbi"],
        rx_gain_dbi=effective_rx_gain,
        bandwidth_hz=params["bandwidth_hz"],
        noise_figure_db=params["noise_figure_db"],
        required_snr_db=params["required_snr_db"],
        other_loss_db=params["other_loss_db"],
        rx_source=rx_source,
    )

    dish_d_for_p618 = dish_sizing.chosen_diameter_m or 1.2
    if use_p618:
        grid, losses = _cached_p618_curve(
            station.latitude_deg,
            station.longitude_deg,
            station.altitude_m,
            params["freq_hz"],
            params["unavail_pct"],
            dish_d_for_p618,
        )

        def atm_loss_fn(els: np.ndarray) -> np.ndarray:
            return np.interp(np.clip(np.asarray(els, dtype=float), grid[0], grid[-1]), grid, losses)

        atm_source = f"ITU-R P.618 (p={params['unavail_pct']}%, D={dish_d_for_p618:.2f} m via ITU-Rpy)"
    else:
        atm_loss_fn = None
        atm_source = "Neglected (clear-sky)"

    passes = predict_passes(
        satellite=sat,
        station=station,
        start_utc=params["start_utc"],
        duration_hours=params["duration_hours"],
        min_elevation_deg=params["min_el_deg"],
        ts=ts,
    )
    analyses: list[PassAnalysis] = [
        analyze_pass(
            satellite=sat,
            station=station,
            pass_window=pw,
            config=final_config,
            step_s=params["step_s"],
            atm_loss_fn=atm_loss_fn,
            atm_loss_source=atm_source,
            ts=ts,
        )
        for pw in passes
    ]

    weather: WeatherNowcast | None = None
    weather_loss_db: float | None = None
    weather_error: str | None = None
    if params["use_weather"]:
        weather = _cached_weather(station.name, station.latitude_deg, station.longitude_deg, station.altitude_m)
        if weather.available:
            try:
                weather_loss_db = nowcast_attenuation_db(
                    station=station,
                    frequency_hz=params["freq_hz"],
                    elevation_deg=params["design_el_deg"],
                    weather=weather,
                )
            except Exception as exc:  # noqa: BLE001
                weather_loss_db = None
                weather_error = f"Nowcast attenuation calculation failed ({exc}); keeping P.618 design loss."

    run_id: int | None = None
    if params["save_to_db"]:
        run_id = save_run(
            db_path=DEFAULT_DB_PATH,
            satellite_name=sat_name,
            norad_cat_id=norad_id,
            station=station,
            link_config=final_config,
            analyses=analyses,
            atm_mode=atm_source,
            min_elevation_deg=params["min_el_deg"],
            duration_hours=params["duration_hours"],
            omm_record=omm_record,
            reference_utc=params["start_utc"],
            dish_sizing=dish_sizing,
            weather=weather,
        )

    tradeoff_rows = []
    for el_opt in (10.0, 20.0, 30.0):
        res = size_receiving_antenna(
            config=base_config,
            orbit_altitude_m=orbit_alt_m,
            design_elevation_deg=el_opt,
            design_margin_db=params["design_margin_db"],
            efficiency=params["dish_eff"],
            atm_loss_fn=(
                (lambda d_m, el_v=el_opt: p618_total_loss_db(station, params["freq_hz"], el_v, params["unavail_pct"], d_m))
                if use_p618
                else None
            ),
        )
        tradeoff_rows.append(
            {
                "Design el. (°)": el_opt,
                "Atm. loss (dB)": round(res.atm_loss_db, 2),
                "Req. gain (dBi)": round(res.required_gain_dbi, 2),
                "Min. D (m)": round(res.min_diameter_m, 2),
                "Chosen dish": f"{res.chosen_diameter_m:.2f} m" if res.chosen_diameter_m else "Patch/Helix",
                "Chosen D (m)": float(res.chosen_diameter_m) if res.chosen_diameter_m else 0.0,
                "HPBW (°)": round(res.hpbw_deg, 1) if res.hpbw_deg else 0.0,
            }
        )

    return {
        "sat_name": sat_name,
        "norad_id": norad_id,
        "station": station,
        "config": final_config,
        "omm_record": omm_record,
        "reference_utc": params["start_utc"],
        "atm_source": atm_source,
        "use_p618": use_p618,
        "dish_sizing": dish_sizing,
        "tradeoff_df": pd.DataFrame(tradeoff_rows),
        "weather": weather,
        "weather_loss_db": weather_loss_db,
        "weather_error": weather_error,
        "analyses": analyses,
        "run_id": run_id,
    }


def _build_rf_figure(sel: PassAnalysis, required_snr_db: float) -> go.Figure:
    times = sel.timestamps_utc
    snr = np.asarray(sel.budget.snr_db, dtype=float)
    doppler_khz = np.asarray(sel.budget.doppler_hz, dtype=float) / 1000.0
    fspl = np.asarray(sel.budget.fspl_db, dtype=float)
    atm = np.asarray(sel.budget.atm_loss_db, dtype=float)
    margin = np.asarray(sel.budget.margin_db, dtype=float)

    fig = make_subplots(
        rows=2,
        cols=2,
        horizontal_spacing=0.09,
        vertical_spacing=0.14,
        subplot_titles=(
            "SNR & link margin vs. time (UTC)",
            "SNR vs. elevation angle",
            "Doppler shift (kHz) vs. time",
            "Path & atmospheric losses (dB)",
        ),
    )

    # 1) SNR vs time with green usable zone above threshold
    req_line = np.full_like(snr, required_snr_db)
    snr_above = np.where(snr >= required_snr_db, snr, required_snr_db)
    fig.add_trace(
        go.Scatter(
            x=times,
            y=req_line,
            mode="lines",
            line=dict(color=COL_ALERT, width=1.4, dash="dash"),
            name="Required SNR",
            hovertemplate="%{y:.2f} dB<extra>Required SNR</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=snr_above,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(13, 148, 136, 0.18)",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=snr,
            mode="lines",
            line=dict(color=COL_PRIMARY, width=2.4),
            name="Computed SNR",
            customdata=margin,
            hovertemplate="SNR: %{y:.2f} dB<br>Margin: %{customdata:+.2f} dB<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # 2) SNR vs elevation
    order = np.argsort(sel.elevation_deg)
    el_s = sel.elevation_deg[order]
    snr_s = snr[order]
    fig.add_trace(
        go.Scatter(
            x=el_s,
            y=snr_s,
            mode="lines",
            line=dict(color=COL_TEAL, width=2.4),
            name="SNR vs. elevation",
            hovertemplate="El: %{x:.1f}°<br>SNR: %{y:.2f} dB<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=required_snr_db, line_dash="dash", line_color=COL_ALERT, line_width=1.3, row=1, col=2)

    # Mark closing elevation if crossed
    above_idx = np.where(snr_s >= required_snr_db)[0]
    if above_idx.size > 0 and above_idx[0] > 0:
        cross_el = float(el_s[above_idx[0]])
        fig.add_vline(
            x=cross_el,
            line_dash="dot",
            line_color=COL_SLATE,
            annotation_text=f"Closes {cross_el:.1f}°",
            annotation_position="top left",
            row=1,
            col=2,
        )

    # 3) Doppler shift
    fig.add_trace(
        go.Scatter(
            x=times,
            y=doppler_khz,
            mode="lines",
            line=dict(color=COL_VIOLET, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(109, 40, 217, 0.10)",
            name="Doppler shift",
            hovertemplate="%{y:+.2f} kHz<extra>Doppler</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color=COL_SLATE, line_width=1.0, row=2, col=1)

    # 4) Losses
    fig.add_trace(
        go.Scatter(
            x=times,
            y=fspl,
            mode="lines",
            line=dict(color=COL_AMBER, width=2.2),
            name="FSPL (P.525)",
            hovertemplate="%{y:.2f} dB<extra>FSPL</extra>",
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=atm,
            mode="lines",
            line=dict(color="#0284C7", width=2.2),
            name="Atm. loss",
            hovertemplate="%{y:.2f} dB<extra>Atm. loss</extra>",
        ),
        row=2,
        col=2,
    )

    fig.update_yaxes(title_text="dB", row=1, col=1)
    fig.update_yaxes(title_text="dB", row=1, col=2)
    fig.update_xaxes(title_text="Elevation (°)", row=1, col=2)
    fig.update_yaxes(title_text="kHz", row=2, col=1)
    fig.update_yaxes(title_text="dB", row=2, col=2)

    fig.update_layout(
        height=610,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
        margin=dict(l=48, r=20, t=42, b=72),
    )
    return fig


def _build_polar_sky_plot(sel: PassAnalysis) -> go.Figure:
    """Radar-style Azimuth/Elevation sky plot (zenith at center, horizon at rim)."""
    margin = np.asarray(sel.budget.margin_db, dtype=float)
    usable = margin >= 0.0
    r_vals = 90.0 - sel.elevation_deg  # 0 at zenith, 90 at horizon

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=r_vals,
            theta=sel.azimuth_deg,
            mode="lines",
            line=dict(color=COL_SLATE, width=2.5),
            name="Visible pass",
            customdata=np.column_stack([sel.elevation_deg, margin]),
            hovertemplate="Az: %{theta:.1f}°<br>El: %{customdata[0]:.1f}°<br>Margin: %{customdata[1]:+.1f} dB<extra></extra>",
        )
    )
    if np.any(usable):
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals[usable],
                theta=sel.azimuth_deg[usable],
                mode="markers",
                marker=dict(size=6, color=COL_TEAL),
                name="Usable (M ≥ 0 dB)",
                customdata=np.column_stack([sel.elevation_deg[usable], margin[usable]]),
                hovertemplate="Az: %{theta:.1f}°<br>El: %{customdata[0]:.1f}°<br>Margin: %{customdata[1]:+.1f} dB<extra>Usable</extra>",
            )
        )
    # AOS, TCA, LOS markers
    tca_idx = int(np.argmax(sel.elevation_deg))
    fig.add_trace(
        go.Scatterpolar(
            r=[r_vals[0]],
            theta=[sel.azimuth_deg[0]],
            mode="markers+text",
            text=["AOS"],
            textposition="top center",
            marker=dict(size=9, color=COL_PRIMARY, symbol="triangle-up"),
            name="AOS (start)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[r_vals[tca_idx]],
            theta=[sel.azimuth_deg[tca_idx]],
            mode="markers+text",
            text=[f"TCA {sel.elevation_deg[tca_idx]:.0f}°"],
            textposition="top center",
            marker=dict(size=9, color=COL_AMBER, symbol="diamond"),
            name="TCA (peak)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[r_vals[-1]],
            theta=[sel.azimuth_deg[-1]],
            mode="markers+text",
            text=["LOS"],
            textposition="bottom center",
            marker=dict(size=9, color=COL_ALERT, symbol="square"),
            name="LOS (end)",
        )
    )

    fig.update_layout(
        title="Sky plot (azimuth / elevation)",
        height=440,
        margin=dict(l=30, r=30, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        polar=dict(
            radialaxis=dict(
                range=[0, 90],
                tickvals=[0, 30, 60, 90],
                ticktext=["90°", "60°", "30°", "0°"],
            ),
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                tickvals=[0, 90, 180, 270],
                ticktext=["N", "E", "S", "W"],
            ),
        ),
    )
    return fig


def _build_ground_track(sel: PassAnalysis, station: GroundStation) -> go.Figure:
    margin = np.asarray(sel.budget.margin_db, dtype=float)
    usable = margin >= 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lat=sel.sub_lat_deg,
            lon=sel.sub_lon_deg,
            mode="lines",
            line=dict(color=COL_SLATE, width=2.5),
            name="Visible track",
        )
    )
    if np.any(usable):
        fig.add_trace(
            go.Scattergeo(
                lat=sel.sub_lat_deg[usable],
                lon=sel.sub_lon_deg[usable],
                mode="markers",
                marker=dict(size=6, color=COL_TEAL),
                name="Usable (M ≥ 0 dB)",
            )
        )
    fig.add_trace(
        go.Scattergeo(
            lat=[station.latitude_deg],
            lon=[station.longitude_deg],
            mode="markers+text",
            text=[station.name],
            textposition="top center",
            marker=dict(size=11, color=COL_ALERT, symbol="star"),
            name="Ground station",
        )
    )
    fig.update_geos(
        showcountries=True,
        showcoastlines=True,
        showland=True,
        landcolor="rgba(148, 163, 184, 0.18)",
        oceancolor="rgba(56, 189, 248, 0.08)",
        showocean=True,
        countrycolor="rgba(100, 116, 139, 0.45)",
        center=dict(lat=station.latitude_deg, lon=station.longitude_deg),
        projection_scale=3.4,
    )
    fig.update_layout(
        title="Sub-satellite ground track",
        height=440,
        margin=dict(l=10, r=10, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    return fig


def _build_tradeoff_chart(tradeoff_df: pd.DataFrame) -> go.Figure:
    labels = [f"{int(v)}°" for v in tradeoff_df["Design el. (°)"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=labels,
            y=tradeoff_df["Chosen D (m)"],
            name="Chosen dish diameter (m)",
            marker_color=COL_PRIMARY,
            text=[f"{v:.2f} m" if v > 0 else "Patch" for v in tradeoff_df["Chosen D (m)"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=tradeoff_df["HPBW (°)"],
            mode="lines+markers",
            name="Beamwidth HPBW (°)",
            line=dict(color=COL_TEAL, width=2.5),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Dish diameter (m)", secondary_y=False)
    fig.update_yaxes(title_text="HPBW (°)", secondary_y=True)
    fig.update_layout(
        title="Dish size vs. tracking beamwidth",
        height=310,
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=46, b=64),
    )
    return fig


def _render_dashboard(result: dict[str, Any]) -> None:
    analyses: list[PassAnalysis] = result["analyses"]
    station: GroundStation = result["station"]
    config: LinkConfig = result["config"]
    omm_record: OMMRecord | None = result["omm_record"]
    dish: DishSizingResult = result["dish_sizing"]
    weather: WeatherNowcast | None = result["weather"]

    # Branded header
    header_col, meta_col = st.columns([3, 2], vertical_alignment="center")
    with header_col:
        if Path(ICON_IMG).exists():
            icon_col, text_col = st.columns([0.55, 4.45], vertical_alignment="center")
            with icon_col:
                st.image(ICON_IMG, width=54, alt="AstraNex emblem")
            with text_col:
                st.markdown("## **AstraNex**  \nLEO satellite pass & link intelligence")
        else:
            st.markdown("## **AstraNex**  \nLEO satellite pass & link intelligence")
        st.caption(
            f":material/satellite_alt: **{result['sat_name']}** (NORAD `{result['norad_id']}`)  "
            f":material/arrow_forward:  :material/location_on: **{station.name}**"
        )
    with meta_col:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge(
                "ITU-R P.618" if result["use_p618"] else "Clear-sky",
                icon=":material/cloud:" if result["use_p618"] else ":material/wb_sunny:",
                color="blue" if result["use_p618"] else "gray",
            )
            if omm_record is not None:
                age_h = omm_record.age_hours(result["reference_utc"])
                st.badge(
                    f"OMM {age_h:.0f}h old",
                    icon=":material/schedule:",
                    color="orange" if age_h > 48.0 else "green",
                )
            if result.get("run_id") is not None:
                st.badge(f"Run #{result['run_id']}", icon=":material/database:", color="violet")

    if omm_record is not None and omm_record.age_hours(result["reference_utc"]) > 48.0:
        st.warning(
            f"Epoch is {omm_record.epoch_utc.strftime('%Y-%m-%d %H:%M UTC')} "
            f"({omm_record.age_hours(result['reference_utc']) / 24.0:.1f} days old). "
            "SGP4 error typically grows 1–3 km/day—refresh orbital elements for mission planning.",
            title="Orbital data may be stale",
            icon=":material/warning:",
        )

    if result.get("weather_error"):
        st.warning(result["weather_error"], title="Weather model fallback", icon=":material/cloud_off:")

    # Equal-height bordered KPI cards
    total_vis_min = sum(a.visible_duration_s for a in analyses) / 60.0
    total_use_min = sum(a.usable_duration_s for a in analyses) / 60.0
    usable_pct = (total_use_min / total_vis_min * 100.0) if total_vis_min > 0 else 0.0
    best_el = max((a.pass_window.max_elevation_deg for a in analyses), default=0.0)
    rec_dish = f"{dish.chosen_diameter_m:.2f} m" if dish.chosen_diameter_m else "Patch/Helix"

    k1, k2, k3, k4 = st.columns(4)
    with k1, st.container(border=True, height="stretch"):
        st.metric("Predicted passes", f"{len(analyses)}", border=False)
        st.caption(f"In window · {config.frequency_hz / 1e9:.2f} GHz")
    with k2, st.container(border=True, height="stretch"):
        st.metric("Usable contact time", f"{total_use_min:.1f} min", border=False)
        st.caption(f"{usable_pct:.0f}% of {total_vis_min:.1f} min visible")
    with k3, st.container(border=True, height="stretch"):
        st.metric("Best max elevation", f"{best_el:.1f}°", border=False)
        st.caption(f"Target SNR ≥ {config.required_snr_db:.1f} dB")
    with k4, st.container(border=True, height="stretch"):
        st.metric("Recommended dish", rec_dish, border=False)
        st.caption(f"HPBW {dish.hpbw_deg:.1f}°" if dish.hpbw_deg else "Compact (< 5λ) antenna")

    st.space("small")

    tab_passes, tab_rf, tab_sky, tab_ant, tab_export = st.tabs(
        [
            ":material/table_chart: Passes",
            ":material/monitoring: Link budget & Doppler",
            ":material/radar: Sky plot & ground track",
            ":material/settings_input_antenna: Antenna & weather",
            ":material/download: Exports & history",
        ]
    )

    selected_idx = 0
    with tab_passes:
        if not analyses:
            st.info(
                "Try lowering the elevation mask or extending the prediction window in the sidebar.",
                title="No passes found",
                icon=":material/search_off:",
            )
        else:
            df_passes = passes_to_dataframe(analyses)
            st.dataframe(
                df_passes,
                width="stretch",
                hide_index=True,
                column_config={
                    "Usable (%)": st.column_config.ProgressColumn(
                        "Usable (%)",
                        min_value=0,
                        max_value=100,
                        format="%.0f%%",
                    ),
                    "Max El (deg)": st.column_config.NumberColumn("Max el. (°)", format="%.1f°"),
                    "Max Margin (dB)": st.column_config.NumberColumn("Peak margin (dB)", format="%+.1f dB"),
                },
                alt="Summary table of predicted satellite passes with visible and usable durations",
            )

            options = [
                f"Pass #{i + 1} · {a.pass_window.aos_utc.strftime('%Y-%m-%d %H:%M UTC')} "
                f"(Max {a.pass_window.max_elevation_deg:.1f}°, usable {a.usable_duration_s / 60.0:.2f} min)"
                for i, a in enumerate(analyses)
            ]
            selected_label = st.selectbox("Selected pass for charts and exports", options, index=0)
            selected_idx = options.index(selected_label)

    with tab_rf:
        if analyses:
            sel = analyses[selected_idx]
            margin = np.asarray(sel.budget.margin_db, dtype=float)
            with st.container(border=True):
                st.plotly_chart(
                    _build_rf_figure(sel, config.required_snr_db),
                    width="stretch",
                    theme="streamlit",
                    alt="Four-panel chart showing SNR vs time, SNR vs elevation, Doppler shift, and path plus atmospheric losses",
                )
            st.caption(
                f"Margin range: **{float(np.min(margin)):+.2f} dB** to **{float(np.max(margin)):+.2f} dB** · "
                f"Usable: **{sel.usable_duration_s / 60.0:.2f} min ({sel.usable_fraction * 100.0:.1f}%)**"
            )

            with st.expander("Gain & loss source ledger", icon=":material/fact_check:"):
                ledger = [{"Budget term": k, "Source / model": v} for k, v in sel.budget.sources.items()]
                st.dataframe(pd.DataFrame(ledger), width="stretch", hide_index=True)

    with tab_sky:
        if analyses:
            sel = analyses[selected_idx]
            c_polar, c_geo = st.columns(2)
            with c_polar, st.container(border=True):
                st.plotly_chart(
                    _build_polar_sky_plot(sel),
                    width="stretch",
                    theme="streamlit",
                    alt="Polar radar sky plot showing azimuth and elevation across the selected satellite pass",
                )
            with c_geo, st.container(border=True):
                st.plotly_chart(
                    _build_ground_track(sel, station),
                    width="stretch",
                    theme="streamlit",
                    alt="Geographic map showing the satellite ground track and usable link segment over the ground station",
                )

    with tab_ant:
        st.subheader("Automatic receiving antenna sizing", icon=":material/settings_input_antenna:")
        c1, c2, c3, c4 = st.columns(4)
        with c1, st.container(border=True):
            st.metric("Required gain", f"{dish.required_gain_dbi:.2f} dBi", border=False)
        with c2, st.container(border=True):
            st.metric("Minimum diameter", f"{dish.min_diameter_m:.2f} m", border=False)
        with c3, st.container(border=True):
            st.metric(
                "Standard dish",
                f"{dish.chosen_diameter_m:.2f} m" if dish.chosen_diameter_m else "Patch / helix",
                border=False,
            )
        with c4, st.container(border=True):
            st.metric("Beamwidth (HPBW)", f"{dish.hpbw_deg:.1f}°" if dish.hpbw_deg else "N/A", border=False)

        st.caption(
            f"**{dish.recommended_antenna}** at {dish.design_elevation_deg:.1f}° design elevation "
            f"(atmospheric loss used: {dish.atm_loss_db:.2f} dB, λ = {dish.wavelength_m * 100:.1f} cm)."
        )

        col_tbl, col_cht = st.columns([1.1, 1.0], vertical_alignment="center")
        with col_tbl:
            st.dataframe(
                result["tradeoff_df"].drop(columns=["Chosen D (m)"]),
                width="stretch",
                hide_index=True,
                alt="Design elevation trade-off table comparing 10, 20, and 30 degree dish sizes and beamwidths",
            )
        with col_cht, st.container(border=True):
            st.plotly_chart(
                _build_tradeoff_chart(result["tradeoff_df"]),
                width="stretch",
                theme="streamlit",
                alt="Bar and line chart comparing dish diameter and half-power beamwidth across design elevations",
            )

        st.subheader("Live weather nowcast check", icon=":material/cloud:")
        if weather is None:
            st.info(
                "Enable **Check live weather (Open-Meteo)** in the sidebar to compare current weather attenuation against the P.618 design loss.",
                icon=":material/wb_sunny:",
            )
        elif not weather.available:
            st.warning(
                f"{weather.message} ({weather.source})",
                title="Weather service unavailable — using P.618 fallback",
                icon=":material/cloud_off:",
            )
        else:
            w1, w2, w3, w4, w5 = st.columns(5)
            with w1, st.container(border=True):
                st.metric("Temp", f"{weather.temperature_c:.1f} °C", border=False)
            with w2, st.container(border=True):
                st.metric("Humidity", f"{weather.relative_humidity_pct:.0f}%", border=False)
            with w3, st.container(border=True):
                st.metric("Pressure", f"{weather.surface_pressure_hpa:.0f} hPa", border=False)
            with w4, st.container(border=True):
                st.metric("Rain rate", f"{weather.precipitation_mm_h:.2f} mm/h", border=False)
            with w5, st.container(border=True):
                st.metric("Freezing level", f"{weather.freezing_level_m:.0f} m", border=False)
            if result["weather_loss_db"] is not None:
                st.success(
                    f"Estimated current loss (ITU-R P.676 + P.838 at {dish.design_elevation_deg:.0f}°): "
                    f"**{result['weather_loss_db']:.2f} dB** vs. P.618 design loss **{dish.atm_loss_db:.2f} dB**.",
                    icon=":material/check_circle:",
                )
            st.caption(f"{weather.message} Attribution: {weather.source}")

    with tab_export:
        st.subheader("Download engineering reports", icon=":material/download:")
        if analyses:
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.download_button(
                    "Pass summary (CSV)",
                    data=passes_to_csv_bytes(analyses),
                    file_name=f"astranex_{result['norad_id']}_passes.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                    width="stretch",
                )
            with col_b:
                st.download_button(
                    f"Pass #{selected_idx + 1} samples (CSV)",
                    data=pass_samples_to_csv_bytes(analyses[selected_idx]),
                    file_name=f"astranex_{result['norad_id']}_pass_{selected_idx + 1}.csv",
                    mime="text/csv",
                    icon=":material/timeline:",
                    width="stretch",
                )
            with col_c:
                pdf_bytes = generate_pdf_report_bytes(
                    satellite_name=result["sat_name"],
                    norad_cat_id=result["norad_id"],
                    station=station,
                    link_config=config,
                    analyses=analyses,
                    selected_pass_index=selected_idx,
                    omm_record=omm_record,
                    reference_utc=result["reference_utc"],
                    atm_loss_source=result["atm_source"],
                    dish_sizing=dish,
                    weather=weather,
                    weather_nowcast_loss_db=result["weather_loss_db"],
                )
                st.download_button(
                    "Engineering report (PDF)",
                    data=pdf_bytes,
                    file_name=f"astranex_{result['norad_id']}_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                )

            with st.expander("Preview selected pass time series", icon=":material/visibility:"):
                st.dataframe(
                    pass_samples_to_dataframe(analyses[selected_idx]),
                    width="stretch",
                    hide_index=True,
                )

        st.subheader("Saved runs history", icon=":material/history:")
        history = list_runs(DEFAULT_DB_PATH, limit=25)
        if history:
            st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
        else:
            st.caption("No saved runs yet.")


def main() -> None:
    params = _render_sidebar()

    if params["run_clicked"] or "orbitlink_result" not in st.session_state:
        try:
            with st.spinner("Propagating orbit and computing link budgets..."):
                st.session_state["orbitlink_result"] = _execute_analysis(params)
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc), title="Analysis failed", icon=":material/error:")
            return

    _render_dashboard(st.session_state["orbitlink_result"])
    st.space("small")
    st.caption(
        f"AstraNex v1.0 · LEO satellite pass & link intelligence (academic and planning use only). "
        f"{WEATHER_ATTRIBUTION}. Orbital data from CelesTrak GP/OMM (cached locally)."
    )


if __name__ == "__main__":
    main()
