"""Automatic receiving antenna sizing, Eqs. (6)–(7) from the OrbitLink proposal."""

from __future__ import annotations

import math
from typing import Callable

from orbitlink.models import DishSizingResult, LinkConfig
from orbitlink.rf.link_budget import (
    SPEED_OF_LIGHT_M_S,
    circular_orbit_slant_range_m,
    free_space_path_loss_db,
    noise_power_dbm,
)

STANDARD_DISH_DIAMETERS_M: tuple[float, ...] = (0.45, 0.6, 0.9, 1.2, 1.8, 2.4, 3.0, 3.7, 4.5)


def required_rx_gain_dbi(
    config: LinkConfig,
    design_margin_db: float,
    fspl_db: float,
    atm_loss_db: float = 0.0,
) -> float:
    """Eq. (6): G_r,req = SNR_req + M_d + N - P_t - G_t + L_fs + L_atm + L_other."""
    n_dbm = noise_power_dbm(config.bandwidth_hz, config.noise_figure_db)
    return (
        config.required_snr_db
        + design_margin_db
        + n_dbm
        - config.tx_power_dbm
        - config.tx_gain_dbi
        + fspl_db
        + atm_loss_db
        + config.other_loss_db
    )


def minimum_dish_diameter_m(
    gain_dbi: float,
    frequency_hz: float,
    efficiency: float = 0.55,
) -> float:
    """Eq. (7): D_min = (lambda / pi) * sqrt(10^(G/10) / eta)."""
    if not (0.0 < efficiency <= 1.0):
        raise ValueError("efficiency must be in (0, 1]")
    wavelength_m = SPEED_OF_LIGHT_M_S / frequency_hz
    linear_gain = 10.0 ** (gain_dbi / 10.0)
    return (wavelength_m / math.pi) * math.sqrt(linear_gain / efficiency)


def select_standard_dish_m(
    min_diameter_m: float,
    standard_sizes_m: tuple[float, ...] = STANDARD_DISH_DIAMETERS_M,
) -> float:
    """Select the smallest standard dish diameter >= min_diameter_m."""
    for size in sorted(standard_sizes_m):
        if size >= min_diameter_m:
            return float(size)
    return float(max(standard_sizes_m))


def half_power_beamwidth_deg(diameter_m: float, frequency_hz: float) -> float:
    """Approximate parabolic dish HPBW ≈ 70 * lambda / D (degrees)."""
    if diameter_m <= 0:
        raise ValueError("diameter_m must be positive")
    wavelength_m = SPEED_OF_LIGHT_M_S / frequency_hz
    return 70.0 * wavelength_m / diameter_m


def size_receiving_antenna(
    config: LinkConfig,
    orbit_altitude_m: float,
    design_elevation_deg: float,
    design_margin_db: float = 3.0,
    efficiency: float = 0.55,
    atm_loss_db: float = 0.0,
    atm_loss_fn: Callable[[float], float] | None = None,
    standard_sizes_m: tuple[float, ...] = STANDARD_DISH_DIAMETERS_M,
    max_iterations: int = 4,
) -> DishSizingResult:
    """Automatically size a parabolic dish (or recommend patch/helix below 5*lambda).

    If ``atm_loss_fn`` is provided, it receives the current dish diameter (m) and returns
    ITU-R P.618 loss (dB); the sizer iterates until the diameter stabilizes.
    """
    wavelength_m = SPEED_OF_LIGHT_M_S / config.frequency_hz
    slant_range_m = float(circular_orbit_slant_range_m(design_elevation_deg, orbit_altitude_m))
    fspl_db = float(free_space_path_loss_db(slant_range_m, config.frequency_hz))

    diameter_guess_m = 1.2
    current_atm_loss_db = atm_loss_db
    g_req_dbi = 0.0
    d_min_m = 0.0
    iterations = 1

    for i in range(1, max_iterations + 1):
        iterations = i
        if atm_loss_fn is not None:
            current_atm_loss_db = float(atm_loss_fn(diameter_guess_m))
        g_req_dbi = required_rx_gain_dbi(
            config=config,
            design_margin_db=design_margin_db,
            fspl_db=fspl_db,
            atm_loss_db=current_atm_loss_db,
        )
        d_min_m = minimum_dish_diameter_m(g_req_dbi, config.frequency_hz, efficiency=efficiency)
        if atm_loss_fn is None or abs(d_min_m - diameter_guess_m) < 0.01:
            break
        diameter_guess_m = d_min_m

    if d_min_m < 5.0 * wavelength_m:
        return DishSizingResult(
            design_elevation_deg=design_elevation_deg,
            slant_range_m=slant_range_m,
            atm_loss_db=current_atm_loss_db,
            required_gain_dbi=g_req_dbi,
            min_diameter_m=d_min_m,
            chosen_diameter_m=None,
            hpbw_deg=None,
            recommended_antenna="Patch or helix antenna (required dish < 5λ)",
            wavelength_m=wavelength_m,
            iterations=iterations,
        )

    chosen_m = select_standard_dish_m(d_min_m, standard_sizes_m=standard_sizes_m)
    hpbw_deg = half_power_beamwidth_deg(chosen_m, config.frequency_hz)
    return DishSizingResult(
        design_elevation_deg=design_elevation_deg,
        slant_range_m=slant_range_m,
        atm_loss_db=current_atm_loss_db,
        required_gain_dbi=g_req_dbi,
        min_diameter_m=d_min_m,
        chosen_diameter_m=chosen_m,
        hpbw_deg=hpbw_deg,
        recommended_antenna=f"{chosen_m:.2f} m parabolic dish",
        wavelength_m=wavelength_m,
        iterations=iterations,
    )
