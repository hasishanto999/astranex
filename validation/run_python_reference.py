"""Generate Python reference CSVs for the shared MATLAB cross-check case."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from orbitlink.models import GroundStation, LinkConfig
from orbitlink.orbit.engine import analyze_pass, build_satellite_from_tle, get_timescale, predict_passes

VALIDATION_DIR = Path(__file__).resolve().parent


def _parse_utc(ts_str: str) -> datetime:
    cleaned = ts_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    return datetime.fromisoformat(cleaned).astimezone(timezone.utc)


def generate_python_reference(
    config_path: Path | None = None,
    out_dir: Path | None = None,
) -> tuple[Path, Path, float]:
    """Run AstraNex on ``reference_case.json`` and export passes + samples CSVs."""
    cfg_path = config_path or (VALIDATION_DIR / "reference_case.json")
    target_dir = out_dir or VALIDATION_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tle_lines = [
        line.strip()
        for line in (cfg_path.parent / cfg["tle_file"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sat_name, tle_l1, tle_l2 = tle_lines[0], tle_lines[1], tle_lines[2]

    station = GroundStation(**cfg["station"])
    rf = cfg["rf"]
    link_cfg = LinkConfig(
        frequency_hz=rf["frequency_hz"],
        tx_power_dbm=rf["tx_power_dbm"],
        tx_gain_dbi=rf["tx_gain_dbi"],
        rx_gain_dbi=rf["rx_gain_dbi"],
        bandwidth_hz=rf["bandwidth_hz"],
        noise_figure_db=rf["noise_figure_db"],
        required_snr_db=rf["required_snr_db"],
        other_loss_db=rf["other_loss_db"],
    )

    win = cfg["window"]
    start_utc = _parse_utc(win["start_utc"])

    ts = get_timescale()
    sat = build_satellite_from_tle(sat_name, tle_l1, tle_l2, ts=ts)

    t0 = time.perf_counter()
    passes = predict_passes(
        satellite=sat,
        station=station,
        start_utc=start_utc,
        duration_hours=win["duration_hours"],
        min_elevation_deg=win["min_elevation_deg"],
        ts=ts,
    )
    elapsed_s = time.perf_counter() - t0

    pass_rows = []
    sample_rows = []
    for p_idx, pw in enumerate(passes, start=1):
        pass_rows.append(
            {
                "pass_index": p_idx,
                "aos_utc": pw.aos_utc.isoformat().replace("+00:00", "Z"),
                "los_utc": pw.los_utc.isoformat().replace("+00:00", "Z"),
                "duration_s": round(pw.duration_s, 3),
            }
        )
        analysis = analyze_pass(
            satellite=sat,
            station=station,
            pass_window=pw,
            config=link_cfg,
            step_s=win["sample_step_s"],
            ts=ts,
        )
        fspl = np.asarray(analysis.budget.fspl_db, dtype=float)
        snr = np.asarray(analysis.budget.snr_db, dtype=float)
        margin = np.asarray(analysis.budget.margin_db, dtype=float)
        for i, dt in enumerate(analysis.timestamps_utc):
            sample_rows.append(
                {
                    "pass_index": p_idx,
                    "timestamp_utc": dt.isoformat().replace("+00:00", "Z"),
                    "azimuth_deg": float(analysis.azimuth_deg[i]),
                    "elevation_deg": float(analysis.elevation_deg[i]),
                    "slant_range_m": float(analysis.slant_range_m[i]),
                    "fspl_db": float(fspl[i]),
                    "snr_db": float(snr[i]),
                    "margin_db": float(margin[i]),
                }
            )

    passes_csv = target_dir / "python_passes.csv"
    samples_csv = target_dir / "python_samples.csv"
    pd.DataFrame(pass_rows).to_csv(passes_csv, index=False)
    pd.DataFrame(sample_rows).to_csv(samples_csv, index=False)
    return passes_csv, samples_csv, elapsed_s


if __name__ == "__main__":
    p_csv, s_csv, dt_s = generate_python_reference()
    n_passes = len(pd.read_csv(p_csv))
    n_samples = len(pd.read_csv(s_csv))
    print(f"Generated {p_csv.name} ({n_passes} passes) and {s_csv.name} ({n_samples} samples) in {dt_s:.3f} s.")
