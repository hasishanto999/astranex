"""CSV export helpers for pass summaries and time-series link budgets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orbitlink.models import PassAnalysis


def passes_to_dataframe(analyses: list[PassAnalysis]) -> pd.DataFrame:
    """Convert a list of PassAnalysis objects into a summary DataFrame."""
    rows = []
    for idx, a in enumerate(analyses, start=1):
        pw = a.pass_window
        margin = np.asarray(a.budget.margin_db, dtype=float)
        snr = np.asarray(a.budget.snr_db, dtype=float)
        doppler = np.asarray(a.budget.doppler_hz, dtype=float)
        rows.append(
            {
                "Pass": idx,
                "AOS (UTC)": pw.aos_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "TCA (UTC)": pw.tca_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "LOS (UTC)": pw.los_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "Max El (deg)": round(pw.max_elevation_deg, 2),
                "Visible (min)": round(a.visible_duration_s / 60.0, 2),
                "Usable (min)": round(a.usable_duration_s / 60.0, 2),
                "Usable (%)": round(a.usable_fraction * 100.0, 1),
                "Min SNR (dB)": round(float(np.min(snr)), 2) if snr.size else 0.0,
                "Max SNR (dB)": round(float(np.max(snr)), 2) if snr.size else 0.0,
                "Max Margin (dB)": round(float(np.max(margin)), 2) if margin.size else 0.0,
                "Max |Doppler| (kHz)": round(float(np.max(np.abs(doppler))) / 1000.0, 2) if doppler.size else 0.0,
            }
        )
    return pd.DataFrame(rows)


def pass_samples_to_dataframe(analysis: PassAnalysis) -> pd.DataFrame:
    """Convert a single PassAnalysis time series into a DataFrame."""
    b = analysis.budget
    return pd.DataFrame(
        {
            "timestamp_utc": [ts.isoformat() for ts in analysis.timestamps_utc],
            "azimuth_deg": np.round(analysis.azimuth_deg, 3),
            "elevation_deg": np.round(analysis.elevation_deg, 3),
            "slant_range_km": np.round(analysis.slant_range_m / 1000.0, 3),
            "range_rate_m_s": np.round(analysis.range_rate_m_s, 2),
            "sub_lat_deg": np.round(analysis.sub_lat_deg, 4),
            "sub_lon_deg": np.round(analysis.sub_lon_deg, 4),
            "fspl_db": np.round(np.asarray(b.fspl_db, dtype=float), 3),
            "atm_loss_db": np.round(np.asarray(b.atm_loss_db, dtype=float), 3),
            "other_loss_db": round(float(b.other_loss_db), 3),
            "received_power_dbm": np.round(np.asarray(b.received_power_dbm, dtype=float), 3),
            "noise_power_dbm": round(float(b.noise_power_dbm), 3),
            "snr_db": np.round(np.asarray(b.snr_db, dtype=float), 3),
            "margin_db": np.round(np.asarray(b.margin_db, dtype=float), 3),
            "doppler_khz": np.round(np.asarray(b.doppler_hz, dtype=float) / 1000.0, 3),
        }
    )


def passes_to_csv_bytes(analyses: list[PassAnalysis]) -> bytes:
    """Serialize pass summary table to UTF-8 CSV bytes."""
    return passes_to_dataframe(analyses).to_csv(index=False).encode("utf-8")


def pass_samples_to_csv_bytes(analysis: PassAnalysis) -> bytes:
    """Serialize single-pass time-series samples to UTF-8 CSV bytes."""
    return pass_samples_to_dataframe(analysis).to_csv(index=False).encode("utf-8")
