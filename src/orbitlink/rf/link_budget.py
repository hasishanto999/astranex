"""Link-budget equations (1)–(5) from the OrbitLink proposal."""

from __future__ import annotations

import math

import numpy as np

from orbitlink.models import LinkBudgetResult, LinkConfig

SPEED_OF_LIGHT_M_S = 299_792_458.0
DEFAULT_EARTH_RADIUS_M = 6_371_000.0
THERMAL_NOISE_FLOOR_DBM_HZ = -174.0  # k*T0 at T0 = 290 K in dBm/Hz


def free_space_path_loss_db(
    slant_range_m: float | np.ndarray,
    frequency_hz: float,
) -> float | np.ndarray:
    """Eq. (1): L_fs = 20 log10(4 * pi * d * f / c) in dB (ITU-R P.525)."""
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    arr = np.asarray(slant_range_m, dtype=float)
    if np.any(arr <= 0):
        raise ValueError("slant_range_m must be strictly positive")
    result = 20.0 * np.log10((4.0 * math.pi * arr * frequency_hz) / SPEED_OF_LIGHT_M_S)
    return float(result) if np.ndim(slant_range_m) == 0 else result


def noise_power_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    """Eq. (3): N = -174 + 10 log10(B) + NF in dBm."""
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive")
    return THERMAL_NOISE_FLOOR_DBM_HZ + 10.0 * math.log10(bandwidth_hz) + noise_figure_db


def received_power_dbm(
    tx_power_dbm: float,
    tx_gain_dbi: float,
    rx_gain_dbi: float,
    fspl_db: float | np.ndarray,
    atm_loss_db: float | np.ndarray = 0.0,
    other_loss_db: float = 0.0,
) -> float | np.ndarray:
    """Eq. (2): P_r = P_t + G_t + G_r - L_fs - L_atm - L_other in dBm."""
    result = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - fspl_db - atm_loss_db - other_loss_db
    if np.ndim(fspl_db) == 0 and np.ndim(atm_loss_db) == 0:
        return float(result)
    return result


def doppler_shift_hz(
    frequency_hz: float,
    range_rate_m_s: float | np.ndarray,
) -> float | np.ndarray:
    """Eq. (5): f_D = -(f / c) * (dd / dt) in Hz.

    Positive range_rate_m_s (receding satellite) yields negative Doppler shift.
    """
    result = -(frequency_hz / SPEED_OF_LIGHT_M_S) * np.asarray(range_rate_m_s, dtype=float)
    return float(result) if np.ndim(range_rate_m_s) == 0 else result


def circular_orbit_slant_range_m(
    elevation_deg: float | np.ndarray,
    altitude_m: float,
    earth_radius_m: float = DEFAULT_EARTH_RADIUS_M,
) -> float | np.ndarray:
    """Geometric slant range to a spherical-Earth circular orbit at given elevation."""
    el_rad = np.radians(np.asarray(elevation_deg, dtype=float))
    sin_el = np.sin(el_rad)
    r_sat = earth_radius_m + altitude_m
    result = np.sqrt((earth_radius_m * sin_el) ** 2 + r_sat**2 - earth_radius_m**2) - earth_radius_m * sin_el
    return float(result) if np.ndim(elevation_deg) == 0 else result


def circular_orbit_contact_time_s(
    altitude_m: float,
    min_elevation_deg: float,
    earth_radius_m: float = DEFAULT_EARTH_RADIUS_M,
    mu_m3_s2: float = 3.986_004_418e14,
) -> float:
    """Ideal overhead pass duration above min_elevation_deg (neglecting Earth rotation)."""
    el_rad = math.radians(min_elevation_deg)
    r_sat = earth_radius_m + altitude_m
    central_half_angle_rad = math.acos((earth_radius_m / r_sat) * math.cos(el_rad)) - el_rad
    orbital_period_s = 2.0 * math.pi * math.sqrt(r_sat**3 / mu_m3_s2)
    return orbital_period_s * (2.0 * central_half_angle_rad) / (2.0 * math.pi)


def closing_elevation_deg(
    config: LinkConfig,
    altitude_m: float,
    atm_loss_db: float = 0.0,
    earth_radius_m: float = DEFAULT_EARTH_RADIUS_M,
) -> float | None:
    """Return the minimum elevation (deg) where link margin >= 0 for a circular orbit."""
    n_dbm = noise_power_dbm(config.bandwidth_hz, config.noise_figure_db)
    max_fspl_db = (
        config.tx_power_dbm
        + config.tx_gain_dbi
        + config.rx_gain_dbi
        - atm_loss_db
        - config.other_loss_db
        - n_dbm
        - config.required_snr_db
    )
    max_range_m = (10.0 ** (max_fspl_db / 20.0)) * SPEED_OF_LIGHT_M_S / (4.0 * math.pi * config.frequency_hz)
    r_sat = earth_radius_m + altitude_m
    sin_el = (r_sat**2 - earth_radius_m**2 - max_range_m**2) / (2.0 * earth_radius_m * max_range_m)
    if sin_el > 1.0:
        return None  # Link never closes even at zenith
    if sin_el < 0.0:
        return 0.0
    return math.degrees(math.asin(sin_el))


def compute_link_budget(
    config: LinkConfig,
    slant_range_m: float | np.ndarray,
    atm_loss_db: float | np.ndarray = 0.0,
    range_rate_m_s: float | np.ndarray = 0.0,
    atm_loss_source: str = "Neglected (clear-sky)",
) -> LinkBudgetResult:
    """Evaluate Eqs. (1)–(5) and return a result with full source attribution."""
    fspl = free_space_path_loss_db(slant_range_m, config.frequency_hz)
    p_rx = received_power_dbm(
        tx_power_dbm=config.tx_power_dbm,
        tx_gain_dbi=config.tx_gain_dbi,
        rx_gain_dbi=config.rx_gain_dbi,
        fspl_db=fspl,
        atm_loss_db=atm_loss_db,
        other_loss_db=config.other_loss_db,
    )
    n_dbm = noise_power_dbm(config.bandwidth_hz, config.noise_figure_db)
    snr = p_rx - n_dbm
    margin = snr - config.required_snr_db
    doppler = doppler_shift_hz(config.frequency_hz, range_rate_m_s)

    if np.ndim(slant_range_m) == 0 and np.ndim(atm_loss_db) == 0 and np.ndim(range_rate_m_s) == 0:
        snr_out: float | np.ndarray = float(snr)
        margin_out: float | np.ndarray = float(margin)
        p_rx_out: float | np.ndarray = float(p_rx)
    else:
        snr_out = np.asarray(snr, dtype=float)
        margin_out = np.asarray(margin, dtype=float)
        p_rx_out = np.asarray(p_rx, dtype=float)

    sources = {
        "tx_power_and_gain": config.tx_source,
        "rx_gain": config.rx_source,
        "fspl_db": "ITU-R P.525 free-space path loss, Eq. (1)",
        "atm_loss_db": atm_loss_source,
        "other_loss_db": config.other_loss_source,
        "noise_power_dbm": "Thermal noise k*T0*B*F at T0=290 K, Eq. (3)",
        "doppler_hz": "First-order relativistic/range-rate shift, Eq. (5)",
    }

    return LinkBudgetResult(
        fspl_db=fspl,
        atm_loss_db=atm_loss_db,
        other_loss_db=config.other_loss_db,
        received_power_dbm=p_rx_out,
        noise_power_dbm=n_dbm,
        snr_db=snr_out,
        margin_db=margin_out,
        doppler_hz=doppler,
        sources=sources,
    )
