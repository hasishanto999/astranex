"""Verify Python baseline generator and MATLAB comparator logic (Table VIII targets)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

VALIDATION_DIR = Path(__file__).resolve().parents[1] / "validation"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_python_reference_generates_under_10s(tmp_path: Path) -> None:
    run_ref = _load_module("run_python_reference", VALIDATION_DIR / "run_python_reference.py")
    p_csv, s_csv, elapsed_s = run_ref.generate_python_reference(out_dir=tmp_path)

    assert elapsed_s < 10.0
    passes_df = pd.read_csv(p_csv)
    samples_df = pd.read_csv(s_csv)
    assert len(passes_df) >= 1
    assert len(samples_df) > 10
    assert {"pass_index", "aos_utc", "los_utc", "duration_s"}.issubset(passes_df.columns)
    assert {"pass_index", "timestamp_utc", "elevation_deg", "fspl_db", "snr_db", "margin_db"}.issubset(samples_df.columns)


def test_compare_matlab_passes_within_tolerance_and_catches_drift(tmp_path: Path) -> None:
    run_ref = _load_module("run_python_reference", VALIDATION_DIR / "run_python_reference.py")
    cmp_mod = _load_module("compare_matlab", VALIDATION_DIR / "compare_matlab.py")

    p_csv, s_csv, _ = run_ref.generate_python_reference(out_dir=tmp_path)
    ml_p = tmp_path / "matlab_passes.csv"
    ml_s = tmp_path / "matlab_samples.csv"

    # Synthetic MATLAB output within Table VIII tolerances (+1.2 s AOS, +0.05 deg el, +0.04 dB SNR)
    p_df = pd.read_csv(p_csv)
    s_df = pd.read_csv(s_csv)
    p_df["aos_utc"] = (pd.to_datetime(p_df["aos_utc"], utc=True) + pd.Timedelta(seconds=1.2)).dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )
    p_df.to_csv(ml_p, index=False)
    s_df_ok = s_df.copy()
    s_df_ok["elevation_deg"] = s_df_ok["elevation_deg"] + 0.05
    s_df_ok["snr_db"] = s_df_ok["snr_db"] + 0.04
    s_df_ok["margin_db"] = s_df_ok["margin_db"] + 0.04
    s_df_ok.to_csv(ml_s, index=False)

    ok_report = cmp_mod.compare_csvs(p_csv, s_csv, ml_p, ml_s)
    assert ok_report.passed is True
    assert ok_report.matched_passes >= 1

    # Now inject a 0.25 dB error -> comparator must fail
    s_df_bad = s_df.copy()
    s_df_bad["snr_db"] = s_df_bad["snr_db"] + 0.25
    s_df_bad.to_csv(ml_s, index=False)

    bad_report = cmp_mod.compare_csvs(p_csv, s_csv, ml_p, ml_s)
    assert bad_report.passed is False
    assert any("SNR" in msg for msg in bad_report.failures)
