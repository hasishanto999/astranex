"""Verify automatic antenna sizing against Proposal Table V and patch/helix rule."""

from __future__ import annotations

import importlib.util

import pytest

from orbitlink.models import GroundStation, LinkConfig
from orbitlink.rf.antenna import (
    half_power_beamwidth_deg,
    minimum_dish_diameter_m,
    required_rx_gain_dbi,
    size_receiving_antenna,
)
from orbitlink.rf.link_budget import circular_orbit_slant_range_m, free_space_path_loss_db

DHAKA = GroundStation(name="Dhaka", latitude_deg=23.81, longitude_deg=90.41, altitude_m=10.0)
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


@pytest.mark.skipif(importlib.util.find_spec("itur") is None, reason="itur not installed")
@pytest.mark.parametrize(
    ("elevation_deg", "expected_gain_dbi", "expected_d_min_m", "expected_chosen_m", "expected_hpbw_deg"),
    [
        (10.0, 29.8, 1.99, 2.4, 4.4),
        (20.0, 26.2, 1.32, 1.8, 5.8),
        (30.0, 23.7, 0.99, 1.2, 8.7),
    ],
)
def test_table_v_dish_sizing_with_dhaka_p618(
    elevation_deg: float,
    expected_gain_dbi: float,
    expected_d_min_m: float,
    expected_chosen_m: float,
    expected_hpbw_deg: float,
) -> None:
    from orbitlink.rf.atmosphere import p618_total_loss_db

    result = size_receiving_antenna(
        config=EXAMPLE_CONFIG,
        orbit_altitude_m=ORBIT_ALT_M,
        design_elevation_deg=elevation_deg,
        design_margin_db=3.0,
        efficiency=0.55,
        atm_loss_fn=lambda d_m: p618_total_loss_db(
            station=DHAKA,
            frequency_hz=EXAMPLE_CONFIG.frequency_hz,
            elevation_deg=elevation_deg,
            unavailability_pct=0.1,
            dish_diameter_m=d_m,
        ),
    )

    # Proposal Table VIII acceptance target: dish sizing gain within 0.1 dB
    assert result.required_gain_dbi == pytest.approx(expected_gain_dbi, abs=0.1)
    assert result.min_diameter_m == pytest.approx(expected_d_min_m, abs=0.05)
    assert result.chosen_diameter_m == pytest.approx(expected_chosen_m, abs=1e-6)
    assert result.hpbw_deg == pytest.approx(expected_hpbw_deg, abs=0.15)


def test_required_gain_and_diameter_formulas() -> None:
    d_m = circular_orbit_slant_range_m(30.0, ORBIT_ALT_M)
    fspl = free_space_path_loss_db(d_m, 2.0e9)
    g_req = required_rx_gain_dbi(EXAMPLE_CONFIG, design_margin_db=3.0, fspl_db=fspl, atm_loss_db=0.34)
    assert g_req == pytest.approx(23.73, abs=0.1)
    assert minimum_dish_diameter_m(g_req, 2.0e9, efficiency=0.55) == pytest.approx(0.99, abs=0.02)
    assert half_power_beamwidth_deg(1.2, 2.0e9) == pytest.approx(8.74, abs=0.05)


def test_small_aperture_recommends_patch_or_helix() -> None:
    # Very high transmit power at low frequency -> required dish << 5 * lambda
    high_power_cfg = LinkConfig(
        frequency_hz=435.0e6,
        tx_power_dbm=50.0,
        tx_gain_dbi=10.0,
        rx_gain_dbi=0.0,
        bandwidth_hz=100.0e3,
        noise_figure_db=2.0,
        required_snr_db=8.0,
        other_loss_db=1.0,
    )
    result = size_receiving_antenna(
        config=high_power_cfg,
        orbit_altitude_m=ORBIT_ALT_M,
        design_elevation_deg=30.0,
        design_margin_db=3.0,
    )
    assert result.chosen_diameter_m is None
    assert result.hpbw_deg is None
    assert "patch or helix" in result.recommended_antenna.lower()


def test_iterative_atm_loss_callback() -> None:
    calls: list[float] = []

    def fake_p618(diameter_m: float) -> float:
        calls.append(diameter_m)
        return 0.34 + 0.05 * diameter_m

    result = size_receiving_antenna(
        config=EXAMPLE_CONFIG,
        orbit_altitude_m=ORBIT_ALT_M,
        design_elevation_deg=30.0,
        design_margin_db=3.0,
        atm_loss_fn=fake_p618,
    )
    assert len(calls) >= 2
    assert result.iterations == len(calls)
    assert result.chosen_diameter_m is not None
