"""Compare AstraNex Python outputs against MATLAB reference CSVs (Table VIII targets)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

VALIDATION_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ValidationReport:
    matched_passes: int
    max_aos_error_s: float
    max_los_error_s: float
    max_elevation_error_deg: float
    max_fspl_error_db: float
    max_snr_error_db: float
    max_margin_error_db: float
    passed: bool
    failures: list[str]


def _to_epoch_s(series: pd.Series) -> np.ndarray:
    return pd.to_datetime(series, utc=True).astype("int64").to_numpy() / 1e9


def compare_csvs(
    py_passes_csv: Path,
    py_samples_csv: Path,
    ml_passes_csv: Path,
    ml_samples_csv: Path,
    *,
    max_link_budget_error_db: float = 0.1,
    max_pass_time_error_s: float = 5.0,
    max_elevation_error_deg: float = 0.2,
) -> ValidationReport:
    """Match passes by closest AOS time and compute worst-case errors across all targets."""
    py_p = pd.read_csv(py_passes_csv)
    ml_p = pd.read_csv(ml_passes_csv)
    py_s = pd.read_csv(py_samples_csv)
    ml_s = pd.read_csv(ml_samples_csv)

    if py_p.empty or ml_p.empty:
        return ValidationReport(
            matched_passes=0,
            max_aos_error_s=float("inf"),
            max_los_error_s=float("inf"),
            max_elevation_error_deg=float("inf"),
            max_fspl_error_db=float("inf"),
            max_snr_error_db=float("inf"),
            max_margin_error_db=float("inf"),
            passed=False,
            failures=["One or both pass tables are empty."],
        )

    py_aos = _to_epoch_s(py_p["aos_utc"])
    py_los = _to_epoch_s(py_p["los_utc"])
    ml_aos = _to_epoch_s(ml_p["aos_utc"])
    ml_los = _to_epoch_s(ml_p["los_utc"])

    aos_errs: list[float] = []
    los_errs: list[float] = []
    el_errs: list[float] = []
    fspl_errs: list[float] = []
    snr_errs: list[float] = []
    margin_errs: list[float] = []
    matched = 0

    for j in range(len(ml_p)):
        diffs = np.abs(py_aos - ml_aos[j])
        i = int(np.argmin(diffs))
        if diffs[i] > 120.0:
            continue
        matched += 1
        aos_errs.append(float(abs(py_aos[i] - ml_aos[j])))
        los_errs.append(float(abs(py_los[i] - ml_los[j])))

        py_idx = int(py_p.iloc[i]["pass_index"])
        ml_idx = int(ml_p.iloc[j]["pass_index"])
        sub_py = py_s[py_s["pass_index"] == py_idx].copy()
        sub_ml = ml_s[ml_s["pass_index"] == ml_idx].copy()
        if sub_py.empty or sub_ml.empty:
            continue

        t_py = _to_epoch_s(sub_py["timestamp_utc"])
        t_ml = _to_epoch_s(sub_ml["timestamp_utc"])
        # Restrict interpolation to overlapping time interval
        t_lo = max(float(t_py[0]), float(t_ml[0]))
        t_hi = min(float(t_py[-1]), float(t_ml[-1]))
        mask = (t_ml >= t_lo) & (t_ml <= t_hi)
        if not np.any(mask):
            continue
        t_eval = t_ml[mask]

        el_errs.append(float(np.max(np.abs(np.interp(t_eval, t_py, sub_py["elevation_deg"]) - sub_ml["elevation_deg"].to_numpy()[mask]))))
        fspl_errs.append(float(np.max(np.abs(np.interp(t_eval, t_py, sub_py["fspl_db"]) - sub_ml["fspl_db"].to_numpy()[mask]))))
        snr_errs.append(float(np.max(np.abs(np.interp(t_eval, t_py, sub_py["snr_db"]) - sub_ml["snr_db"].to_numpy()[mask]))))
        margin_errs.append(float(np.max(np.abs(np.interp(t_eval, t_py, sub_py["margin_db"]) - sub_ml["margin_db"].to_numpy()[mask]))))

    max_aos = max(aos_errs) if aos_errs else float("inf")
    max_los = max(los_errs) if los_errs else float("inf")
    max_el = max(el_errs) if el_errs else float("inf")
    max_fspl = max(fspl_errs) if fspl_errs else float("inf")
    max_snr = max(snr_errs) if snr_errs else float("inf")
    max_margin = max(margin_errs) if margin_errs else float("inf")

    failures: list[str] = []
    if matched == 0:
        failures.append("No matching passes found within 120 s of MATLAB AOS times.")
    if max_aos > max_pass_time_error_s:
        failures.append(f"AOS error {max_aos:.2f} s exceeds {max_pass_time_error_s:.1f} s target.")
    if max_los > max_pass_time_error_s:
        failures.append(f"LOS error {max_los:.2f} s exceeds {max_pass_time_error_s:.1f} s target.")
    if max_el > max_elevation_error_deg:
        failures.append(f"Elevation error {max_el:.3f} deg exceeds {max_elevation_error_deg:.2f} deg target.")
    for label, val in (("FSPL", max_fspl), ("SNR", max_snr), ("Margin", max_margin)):
        if val > max_link_budget_error_db:
            failures.append(f"{label} error {val:.3f} dB exceeds {max_link_budget_error_db:.2f} dB target.")

    return ValidationReport(
        matched_passes=matched,
        max_aos_error_s=max_aos,
        max_los_error_s=max_los,
        max_elevation_error_deg=max_el,
        max_fspl_error_db=max_fspl,
        max_snr_error_db=max_snr,
        max_margin_error_db=max_margin,
        passed=(len(failures) == 0),
        failures=failures,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare AstraNex Python vs. MATLAB reference CSVs.")
    parser.add_argument("--dir", type=Path, default=VALIDATION_DIR, help="Directory containing CSV files")
    args = parser.parse_args()

    cfg = json.loads((VALIDATION_DIR / "reference_case.json").read_text(encoding="utf-8"))
    targets = cfg["targets"]

    py_p = args.dir / "python_passes.csv"
    py_s = args.dir / "python_samples.csv"
    ml_p = args.dir / "matlab_passes.csv"
    ml_s = args.dir / "matlab_samples.csv"

    for p in (py_p, py_s, ml_p, ml_s):
        if not p.exists():
            print(f"Missing required file: {p}", file=sys.stderr)
            print("Run `python validation/run_python_reference.py` and `matlab_reference.m` first.", file=sys.stderr)
            return 2

    report = compare_csvs(
        py_p,
        py_s,
        ml_p,
        ml_s,
        max_link_budget_error_db=targets["max_link_budget_error_db"],
        max_pass_time_error_s=targets["max_pass_time_error_s"],
        max_elevation_error_deg=targets["max_elevation_error_deg"],
    )

    print("=== AstraNex vs. MATLAB Validation Report (Table VIII) ===")
    print(f"Matched passes : {report.matched_passes}")
    print(f"Max AOS error  : {report.max_aos_error_s:.3f} s   (limit <= {targets['max_pass_time_error_s']:.1f} s)")
    print(f"Max LOS error  : {report.max_los_error_s:.3f} s   (limit <= {targets['max_pass_time_error_s']:.1f} s)")
    print(f"Max El. error  : {report.max_elevation_error_deg:.3f} deg (limit <= {targets['max_elevation_error_deg']:.2f} deg)")
    print(f"Max FSPL error : {report.max_fspl_error_db:.4f} dB  (limit <= {targets['max_link_budget_error_db']:.2f} dB)")
    print(f"Max SNR error  : {report.max_snr_error_db:.4f} dB  (limit <= {targets['max_link_budget_error_db']:.2f} dB)")
    print(f"Max Margin err : {report.max_margin_error_db:.4f} dB  (limit <= {targets['max_link_budget_error_db']:.2f} dB)")
    print(f"Status         : {'PASS' if report.passed else 'FAIL'}")
    for msg in report.failures:
        print(f"  - {msg}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
