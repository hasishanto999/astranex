"""SQLite results store for reproducible OrbitLink runs, passes, and link samples."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from orbitlink.models import (
    DishSizingResult,
    GroundStation,
    LinkConfig,
    OMMRecord,
    PassAnalysis,
    WeatherNowcast,
)

DEFAULT_DB_PATH = Path("data/orbitlink.db")


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create OrbitLink SQLite tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_utc TEXT NOT NULL,
                satellite_name TEXT NOT NULL,
                norad_cat_id TEXT NOT NULL,
                omm_epoch_utc TEXT,
                epoch_age_hours REAL,
                station_json TEXT NOT NULL,
                link_config_json TEXT NOT NULL,
                dish_sizing_json TEXT,
                weather_json TEXT,
                atm_mode TEXT NOT NULL,
                min_elevation_deg REAL NOT NULL,
                duration_hours REAL NOT NULL,
                pass_count INTEGER NOT NULL,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS passes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                pass_index INTEGER NOT NULL,
                aos_utc TEXT NOT NULL,
                tca_utc TEXT NOT NULL,
                los_utc TEXT NOT NULL,
                max_elevation_deg REAL NOT NULL,
                visible_duration_s REAL NOT NULL,
                usable_duration_s REAL NOT NULL,
                usable_fraction REAL NOT NULL,
                min_margin_db REAL NOT NULL,
                max_margin_db REAL NOT NULL,
                max_abs_doppler_hz REAL NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS link_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pass_id INTEGER NOT NULL,
                timestamp_utc TEXT NOT NULL,
                azimuth_deg REAL NOT NULL,
                elevation_deg REAL NOT NULL,
                slant_range_m REAL NOT NULL,
                range_rate_m_s REAL NOT NULL,
                sub_lat_deg REAL NOT NULL,
                sub_lon_deg REAL NOT NULL,
                fspl_db REAL NOT NULL,
                atm_loss_db REAL NOT NULL,
                received_power_dbm REAL NOT NULL,
                snr_db REAL NOT NULL,
                margin_db REAL NOT NULL,
                doppler_hz REAL NOT NULL,
                FOREIGN KEY (pass_id) REFERENCES passes(id) ON DELETE CASCADE
            );
            """
        )


def save_run(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    satellite_name: str,
    norad_cat_id: int | str,
    station: GroundStation,
    link_config: LinkConfig,
    analyses: list[PassAnalysis],
    atm_mode: str,
    min_elevation_deg: float,
    duration_hours: float,
    omm_record: OMMRecord | None = None,
    reference_utc: datetime | None = None,
    dish_sizing: DishSizingResult | None = None,
    weather: WeatherNowcast | None = None,
    notes: str = "",
) -> int:
    """Persist a complete analysis run (inputs, pass summaries, and sample rows)."""
    init_db(db_path)
    created_utc = datetime.now(timezone.utc)
    ref_dt = reference_utc or created_utc

    omm_epoch_iso = omm_record.epoch_utc.isoformat() if omm_record is not None else None
    epoch_age_h = omm_record.age_hours(ref_dt) if omm_record is not None else None

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (
                created_utc, satellite_name, norad_cat_id, omm_epoch_utc, epoch_age_hours,
                station_json, link_config_json, dish_sizing_json, weather_json,
                atm_mode, min_elevation_deg, duration_hours, pass_count, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_utc.isoformat(),
                satellite_name,
                str(norad_cat_id),
                omm_epoch_iso,
                epoch_age_h,
                json.dumps(asdict(station), default=_json_default),
                json.dumps(asdict(link_config), default=_json_default),
                json.dumps(asdict(dish_sizing), default=_json_default) if dish_sizing else None,
                json.dumps(asdict(weather), default=_json_default) if weather else None,
                atm_mode,
                float(min_elevation_deg),
                float(duration_hours),
                len(analyses),
                notes,
            ),
        )
        run_id = int(cur.lastrowid)

        for idx, analysis in enumerate(analyses, start=1):
            pw = analysis.pass_window
            margin = np.asarray(analysis.budget.margin_db, dtype=float)
            doppler = np.asarray(analysis.budget.doppler_hz, dtype=float)
            p_cur = conn.execute(
                """
                INSERT INTO passes (
                    run_id, pass_index, aos_utc, tca_utc, los_utc, max_elevation_deg,
                    visible_duration_s, usable_duration_s, usable_fraction,
                    min_margin_db, max_margin_db, max_abs_doppler_hz
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    idx,
                    pw.aos_utc.isoformat(),
                    pw.tca_utc.isoformat(),
                    pw.los_utc.isoformat(),
                    float(pw.max_elevation_deg),
                    float(analysis.visible_duration_s),
                    float(analysis.usable_duration_s),
                    float(analysis.usable_fraction),
                    float(np.min(margin)) if margin.size else 0.0,
                    float(np.max(margin)) if margin.size else 0.0,
                    float(np.max(np.abs(doppler))) if doppler.size else 0.0,
                ),
            )
            pass_id = int(p_cur.lastrowid)

            fspl = np.asarray(analysis.budget.fspl_db, dtype=float)
            atm = np.asarray(analysis.budget.atm_loss_db, dtype=float)
            p_rx = np.asarray(analysis.budget.received_power_dbm, dtype=float)
            snr = np.asarray(analysis.budget.snr_db, dtype=float)

            sample_rows = [
                (
                    pass_id,
                    ts.isoformat(),
                    float(analysis.azimuth_deg[i]),
                    float(analysis.elevation_deg[i]),
                    float(analysis.slant_range_m[i]),
                    float(analysis.range_rate_m_s[i]),
                    float(analysis.sub_lat_deg[i]),
                    float(analysis.sub_lon_deg[i]),
                    float(fspl[i]),
                    float(atm[i]),
                    float(p_rx[i]),
                    float(snr[i]),
                    float(margin[i]),
                    float(doppler[i]),
                )
                for i, ts in enumerate(analysis.timestamps_utc)
            ]
            conn.executemany(
                """
                INSERT INTO link_samples (
                    pass_id, timestamp_utc, azimuth_deg, elevation_deg, slant_range_m,
                    range_rate_m_s, sub_lat_deg, sub_lon_deg, fspl_db, atm_loss_db,
                    received_power_dbm, snr_db, margin_db, doppler_hz
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                sample_rows,
            )

    return run_id


def list_runs(db_path: str | Path = DEFAULT_DB_PATH, limit: int = 25) -> list[dict[str, Any]]:
    """Return recent saved runs ordered newest first."""
    path = Path(db_path)
    if not path.exists():
        return []
    init_db(path)
    with _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_utc, satellite_name, norad_cat_id, epoch_age_hours,
                   atm_mode, min_elevation_deg, duration_hours, pass_count, station_json
            FROM runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        station = json.loads(row["station_json"])
        results.append(
            {
                "id": row["id"],
                "created_utc": row["created_utc"],
                "satellite_name": row["satellite_name"],
                "norad_cat_id": row["norad_cat_id"],
                "station_name": station.get("name", "Unknown"),
                "epoch_age_hours": row["epoch_age_hours"],
                "atm_mode": row["atm_mode"],
                "min_elevation_deg": row["min_elevation_deg"],
                "duration_hours": row["duration_hours"],
                "pass_count": row["pass_count"],
            }
        )
    return results


def load_run_summary(db_path: str | Path = DEFAULT_DB_PATH, run_id: int = 1) -> dict[str, Any] | None:
    """Load run metadata and its saved pass rows."""
    path = Path(db_path)
    if not path.exists():
        return None
    init_db(path)
    with _connect(path) as conn:
        run_row = conn.execute("SELECT * FROM runs WHERE id = ?", (int(run_id),)).fetchone()
        if run_row is None:
            return None
        pass_rows = conn.execute(
            "SELECT * FROM passes WHERE run_id = ? ORDER BY pass_index ASC",
            (int(run_id),),
        ).fetchall()

    return {
        "run": dict(run_row),
        "passes": [dict(p) for p in pass_rows],
    }
