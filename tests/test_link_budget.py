"""Verify link-budget calculations against Proposal Table III, Fig. 2, and Section III-D."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orbitlink.models import LinkConfig
from orbitlink.rf.link_budget import (
    circular_orbit_contact_time_s,
    circular_orbit_slant_range_m,
    closing_elevation_deg,
    compute_link_budget,
    doppler_shift_hz,
    noise_power_dbm,
)


EXAMPLE_CONFIG = LinkConfig(
    frequency_hz=2.0e9,
    tx_power_dbm=30.0,
    tx_gain_dbi=10.0,
    rx_gain_dbi=20.0,
    bandwidth_hz=1.0e6,
    noise_figure_db=3.0,
    required_snr_db=10.0,
    other_loss_db=3.0,
)
ORBIT_ALT_M = 550_000.0


def test_noise_power_matches_example() -> None:
    assert noise_power_dbm(EXAMPLE_CONFIG.bandwidth_hz, EXAMPLE_CONFIG.noise_figure_db) == pytest.approx(
        -111.0, abs=0.05
    )


@pytest.mark.parametrize(
    ("elevation_deg", "range_km", "fspl_db", "snr_db", "margin_db"),
    [
        (10.0, 1815.0, 163.6, 4.4, -5.6),
        (30.0, 993.0, 158.4, 9.6, -0.4),
        (60.0, 627.0, 154.4, 13.6, 3.6),
        (90.0, 550.0, 153.3, 14.7, 4.7),
    ],
)
def test_table_iii_example_link_budget(
    elevation_deg: float,
    range_km: float,
    fspl_db: float,
    snr_db: float,
    margin_db: float,
) -> None:
    slant_range_m = circular_orbit_slant_range_m(elevation_deg, ORBIT_ALT_M)
    result = compute_link_budget(EXAMPLE_CONFIG, slant_range_m, atm_loss_db=0.0)

    # Proposal Table VIII acceptance target: link budget within 0.1 dB
    assert slant_range_m / 1000.0 == pytest.approx(range_km, abs=2.0)
    assert result.fspl_db == pytest.approx(fspl_db, abs=0.1)
    assert result.snr_db == pytest.approx(snr_db, abs=0.1)
    assert result.margin_db == pytest.approx(margin_db, abs=0.1)
    assert "fspl_db" in result.sources
    assert "atm_loss_db" in result.sources


def test_vectorized_link_budget_matches_scalar() -> None:
    elevations = np.array([10.0, 30.0, 60.0, 90.0])
    ranges_m = circular_orbit_slant_range_m(elevations, ORBIT_ALT_M)
    vec = compute_link_budget(EXAMPLE_CONFIG, ranges_m, atm_loss_db=np.zeros_like(ranges_m))
    assert vec.snr_db.shape == (4,)
    assert vec.margin_db[0] == pytest.approx(-5.6, abs=0.1)
    assert vec.margin_db[-1] == pytest.approx(4.7, abs=0.1)


def test_fig_2_closing_elevation_and_contact_time() -> None:
    el_close = closing_elevation_deg(EXAMPLE_CONFIG, ORBIT_ALT_M, atm_loss_db=0.0)
    assert el_close is not None
    assert el_close == pytest.approx(32.1, abs=0.2)

    vis_min = circular_orbit_contact_time_s(ORBIT_ALT_M, 10.0) / 60.0
    usable_min = circular_orbit_contact_time_s(ORBIT_ALT_M, el_close) / 60.0
    assert vis_min == pytest.approx(7.9, abs=0.15)
    assert usable_min == pytest.approx(3.5, abs=0.15)
    assert vis_min / usable_min > 2.0


def test_doppler_shift_magnitude_and_sign() -> None:
    # For a 550 km circular orbit, v_sat ~ 7.58 km/s; at 10 deg elevation radial speed ~ 6.9 km/s
    r_e = 6_371_000.0
    r_s = r_e + ORBIT_ALT_M
    mu = 3.986_004_418e14
    v_sat = math.sqrt(mu / r_s)
    v_radial = v_sat * (r_e / r_s) * math.cos(math.radians(10.0))

    f_d_approaching = doppler_shift_hz(EXAMPLE_CONFIG.frequency_hz, -v_radial)
    f_d_receding = doppler_shift_hz(EXAMPLE_CONFIG.frequency_hz, +v_radial)

    assert f_d_approaching > 0.0
    assert f_d_receding < 0.0
    assert abs(f_d_approaching) / 1000.0 == pytest.approx(46.0, abs=1.0)
