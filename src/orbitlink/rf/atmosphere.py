"""ITU-R P.618 long-term atmospheric loss and live P.676/P.838 nowcast helpers."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from orbitlink.models import GroundStation, WeatherNowcast


def _require_itur():
    try:
        import itur  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ITU-Rpy ('itur') is required for atmospheric attenuation modeling. "
            "Install dependencies with: pip install -e ."
        ) from exc
    return itur


def p618_total_loss_db(
    station: GroundStation,
    frequency_hz: float,
    elevation_deg: float,
    unavailability_pct: float = 0.1,
    dish_diameter_m: float = 1.2,
) -> float:
    """Compute total slant-path atmospheric attenuation (dB) via ITU-R P.618."""
    if not (0.0 < unavailability_pct < 100.0):
        raise ValueError("unavailability_pct must be in (0, 100)")
    if not (0.0 < elevation_deg <= 90.0):
        raise ValueError("elevation_deg must be in (0, 90]")
    if dish_diameter_m <= 0:
        raise ValueError("dish_diameter_m must be positive")

    itur = _require_itur()
    f_ghz = frequency_hz / 1e9
    att = itur.atmospheric_attenuation_slant_path(
        lat=station.latitude_deg,
        lon=station.longitude_deg,
        f=f_ghz,
        el=elevation_deg,
        p=unavailability_pct,
        D=dish_diameter_m,
    )
    return float(att.value if hasattr(att, "value") else att)


def make_p618_interpolator(
    station: GroundStation,
    frequency_hz: float,
    unavailability_pct: float = 0.1,
    dish_diameter_m: float = 1.2,
    el_min_deg: float = 5.0,
    el_max_deg: float = 90.0,
    step_deg: float = 2.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a fast interpolated ITU-R P.618 loss function over elevation (deg)."""
    grid = np.arange(el_min_deg, el_max_deg + step_deg * 0.5, step_deg)
    grid = np.clip(grid, el_min_deg, el_max_deg)
    losses = np.array(
        [
            p618_total_loss_db(
                station=station,
                frequency_hz=frequency_hz,
                elevation_deg=float(el),
                unavailability_pct=unavailability_pct,
                dish_diameter_m=dish_diameter_m,
            )
            for el in grid
        ],
        dtype=float,
    )

    def _interp(elevations_deg: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(elevations_deg, dtype=float), grid[0], grid[-1])
        return np.interp(clipped, grid, losses)

    return _interp


def nowcast_attenuation_db(
    station: GroundStation,
    frequency_hz: float,
    elevation_deg: float,
    weather: WeatherNowcast,
    polarization_tilt_deg: float = 45.0,
) -> float:
    """Estimate current slant-path gaseous + rain loss using P.676 and P.838.

    Uses Open-Meteo hourly surface weather and freezing-level height.
    Raises ValueError if weather data is unavailable.
    """
    if not weather.available:
        raise ValueError(f"Live weather unavailable: {weather.message}")
    if (
        weather.temperature_c is None
        or weather.relative_humidity_pct is None
        or weather.surface_pressure_hpa is None
        or weather.precipitation_mm_h is None
        or weather.freezing_level_m is None
    ):
        raise ValueError("Weather nowcast is missing required meteorological fields")

    itur = _require_itur()
    f_ghz = frequency_hz / 1e9
    el_rad = math.radians(max(elevation_deg, 1.0))

    # Gaseous attenuation (ITU-R P.676 + P.453 water vapour density)
    t_c = weather.temperature_c
    t_k = t_c + 273.15
    e_hpa = itur.models.itu453.water_vapour_pressure(t_c, weather.surface_pressure_hpa, weather.relative_humidity_pct)
    e_val = float(e_hpa.value if hasattr(e_hpa, "value") else e_hpa)
    rho_g_m3 = 216.7 * e_val / t_k

    gaseous = itur.models.itu676.gaseous_attenuation_slant_path(
        f=f_ghz,
        el=max(elevation_deg, 1.0),
        rho=rho_g_m3,
        P=weather.surface_pressure_hpa,
        T=t_k,
    )
    a_gas_db = float(gaseous.value if hasattr(gaseous, "value") else gaseous)

    # Rain specific attenuation (ITU-R P.838) over shortened slant path up to rain height
    rain_rate_mm_h = max(weather.precipitation_mm_h, 0.0)
    if rain_rate_mm_h <= 0.0:
        return a_gas_db

    # ITU-R P.839 approximation: rain height = freezing level + 0.36 km
    rain_height_km = max((weather.freezing_level_m / 1000.0) + 0.36 - (station.altitude_m / 1000.0), 0.1)
    slant_path_km = rain_height_km / math.sin(el_rad)
    # Effective path reduction factor (simple horizontal scaling)
    effective_path_km = slant_path_km / (1.0 + slant_path_km / 35.0)

    gamma_r = itur.models.itu838.rain_specific_attenuation(
        R=rain_rate_mm_h,
        f=f_ghz,
        el=max(elevation_deg, 1.0),
        tau=polarization_tilt_deg,
    )
    gamma_val = float(gamma_r.value if hasattr(gamma_r, "value") else gamma_r)
    return a_gas_db + gamma_val * effective_path_km
