"""Strict-unit data models shared across OrbitLink modules.

Unit conventions:
- Frequencies: Hz (converted to GHz only when calling ITU-Rpy)
- Distances, altitudes, diameters: m
- Powers (Pt, Pr, N): dBm
- Gains, losses, SNR, margin: dBi / dB
- Bandwidth: Hz
- Timestamps: UTC-aware datetime
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GroundStation:
    name: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float = 0.0

    def __post_init__(self) -> None:
        if not (-90.0 <= self.latitude_deg <= 90.0):
            raise ValueError(f"latitude_deg must be in [-90, 90], got {self.latitude_deg}")
        if not (-180.0 <= self.longitude_deg <= 180.0):
            raise ValueError(f"longitude_deg must be in [-180, 180], got {self.longitude_deg}")


@dataclass(frozen=True)
class LinkConfig:
    frequency_hz: float
    tx_power_dbm: float
    tx_gain_dbi: float
    rx_gain_dbi: float
    bandwidth_hz: float
    noise_figure_db: float
    required_snr_db: float
    other_loss_db: float = 0.0
    other_loss_source: str = "User input (implementation/pointing/cable losses)"
    tx_source: str = "User input (spacecraft RF configuration)"
    rx_source: str = "User input (ground station antenna)"

    def __post_init__(self) -> None:
        if self.frequency_hz <= 0:
            raise ValueError("frequency_hz must be positive")
        if self.bandwidth_hz <= 0:
            raise ValueError("bandwidth_hz must be positive")


@dataclass(frozen=True)
class OMMRecord:
    object_name: str
    norad_cat_id: int | str
    epoch_utc: datetime
    raw: dict[str, Any]
    source: str = "CelesTrak GP JSON (OMM)"

    def age_hours(self, reference_utc: datetime) -> float:
        return (reference_utc - self.epoch_utc).total_seconds() / 3600.0


@dataclass(frozen=True)
class PassWindow:
    aos_utc: datetime
    tca_utc: datetime
    los_utc: datetime
    max_elevation_deg: float

    @property
    def duration_s(self) -> float:
        return (self.los_utc - self.aos_utc).total_seconds()


@dataclass(frozen=True)
class LinkBudgetResult:
    fspl_db: float | np.ndarray
    atm_loss_db: float | np.ndarray
    other_loss_db: float
    received_power_dbm: float | np.ndarray
    noise_power_dbm: float
    snr_db: float | np.ndarray
    margin_db: float | np.ndarray
    doppler_hz: float | np.ndarray
    sources: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DishSizingResult:
    design_elevation_deg: float
    slant_range_m: float
    atm_loss_db: float
    required_gain_dbi: float
    min_diameter_m: float
    chosen_diameter_m: float | None
    hpbw_deg: float | None
    recommended_antenna: str
    wavelength_m: float
    iterations: int


@dataclass(frozen=True)
class WeatherNowcast:
    available: bool
    station_name: str
    observed_utc: datetime | None
    temperature_c: float | None = None
    relative_humidity_pct: float | None = None
    surface_pressure_hpa: float | None = None
    precipitation_mm_h: float | None = None
    freezing_level_m: float | None = None
    source: str = "Weather data by Open-Meteo.com (CC BY 4.0)"
    message: str = ""


@dataclass(frozen=True)
class PassAnalysis:
    pass_window: PassWindow
    timestamps_utc: list[datetime]
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    slant_range_m: np.ndarray
    range_rate_m_s: np.ndarray
    sub_lat_deg: np.ndarray
    sub_lon_deg: np.ndarray
    budget: LinkBudgetResult
    visible_duration_s: float
    usable_duration_s: float
    usable_fraction: float
