"""CelesTrak OMM JSON ingestion with local caching, epoch-age tracking, and TLE fallback."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from orbitlink.models import OMMRecord

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"


def parse_omm_epoch_utc(epoch_str: str) -> datetime:
    """Parse CCSDS OMM ISO-8601 epoch string into a UTC-aware datetime."""
    cleaned = epoch_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def omm_dict_to_record(omm_dict: dict[str, Any], source: str = "CelesTrak GP JSON (OMM)") -> OMMRecord:
    """Convert a single CCSDS OMM dictionary to an OMMRecord."""
    if "EPOCH" not in omm_dict:
        raise ValueError("OMM record is missing required 'EPOCH' field")
    return OMMRecord(
        object_name=str(omm_dict.get("OBJECT_NAME", "UNKNOWN")),
        norad_cat_id=omm_dict.get("NORAD_CAT_ID", "UNKNOWN"),
        epoch_utc=parse_omm_epoch_utc(str(omm_dict["EPOCH"])),
        raw=dict(omm_dict),
        source=source,
    )


def load_omm_from_file(path: str | Path) -> list[OMMRecord]:
    """Load one or more OMM records from a local JSON file."""
    file_path = Path(path)
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    items = payload if isinstance(payload, list) else [payload]
    return [omm_dict_to_record(item, source=f"Local OMM file ({file_path.name})") for item in items]


def fetch_celestrak_omm(
    *,
    catnr: int | str | None = None,
    name: str | None = None,
    group: str | None = None,
    cache_dir: str | Path = "data/cache",
    max_age_hours: float = 12.0,
    timeout_s: float = 10.0,
) -> list[OMMRecord]:
    """Fetch OMM JSON from CelesTrak with disk caching to respect usage policy.

    Exactly one of ``catnr``, ``name``, or ``group`` must be specified.
    """
    selectors = [(k, v) for k, v in (("CATNR", catnr), ("NAME", name), ("GROUP", group)) if v is not None]
    if len(selectors) != 1:
        raise ValueError("Specify exactly one of: catnr, name, or group")

    param_key, param_val = selectors[0]
    safe_val = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(param_val))
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / f"omm_{param_key.lower()}_{safe_val}.json"

    if cache_file.exists():
        file_age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
        if file_age_hours <= max_age_hours:
            return load_omm_from_file(cache_file)

    response = requests.get(
        CELESTRAK_GP_URL,
        params={param_key: str(param_val), "FORMAT": "json"},
        timeout=timeout_s,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"No OMM records returned for {param_key}={param_val}")

    cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return [omm_dict_to_record(item, source="CelesTrak GP JSON (OMM)") for item in payload]


def parse_tle_lines(name: str, line1: str, line2: str) -> tuple[str, str, str]:
    """Validate basic 3-line TLE structure for legacy 5-digit catalog objects."""
    l1 = line1.strip()
    l2 = line2.strip()
    if not l1.startswith("1 ") or len(l1) < 69:
        raise ValueError("Invalid TLE line 1 format")
    if not l2.startswith("2 ") or len(l2) < 69:
        raise ValueError("Invalid TLE line 2 format")
    return name.strip(), l1, l2
