"""Analytic, truncation, nonanalyticity and input-contract coefficient tests."""

from math import pi

import numpy as np
import pytest

from rbhf.matter import kinetic_energy
from rbhf.model import HBARC, MASS
from rbhf.symmetry import (
    analyze_samples,
    finite_difference_estimates,
    fit_even,
    free_gas_coefficients,
)


def samples(logarithmic=False, grid=1):
    delta = np.arange(-12, 13) / 20
    energy = (
        -16
        + 32 * delta**2
        + 0.6 * delta**4
        + 0.2 * delta**6
        + 0.08 * delta**8
        + 0.03 * delta**10
    )
    if logarithmic:
        active = delta != 0
        energy[active] += 0.8 * delta[active] ** 4 * np.log(abs(delta[active]))
    return [
        dict(
            status="converged",
            density_fm3=0.16,
            potential="B",
            grid={"n_s": grid},
            settings={},
            delta=float(d),
            energy_mev=float(e),
        )
        for d, e in zip(delta, energy, strict=True)
    ]


def test_even_polynomial_with_higher_order_terms():
    rows = samples()
    fit = fit_even([r["delta"] for r in rows], [r["energy_mev"] for r in rows])
    for order, value in [(2, 32.0), (4, 0.6), (6, 0.2), (8, 0.08), (10, 0.03)]:
        assert fit["parameters"][f"S{order}_mev"] == pytest.approx(value, abs=2e-9)
    assert fit["max_odd_energy_mev"] < 1e-14


def test_central_stencil_factorials():
    x = np.arange(-6, 7) / 10
    energy = -16 + 32 * x * x + 0.6 * x**4 + 0.2 * x**6
    rows = finite_difference_estimates(x, energy)
    assert rows[0]["S6_mev"] == pytest.approx(0.2, abs=1e-9)
    assert rows[0]["S4_mev"] == pytest.approx(0.6 + 5 * 0.2 * 0.1**2, abs=1e-9)
    assert finite_difference_estimates([-0.3, -0.1, 0, 0.1, 0.3], [0, 0, 0, 0, 0]) == []


def test_grid_shift_compares_the_same_window():
    primary = samples()
    for row in primary:
        row["energy_mev"] += 0.5 * row["delta"] ** 12
    comparison = [{**row, "grid": {"n_s": 2}} for row in primary if abs(row["delta"]) <= 0.3]
    analysis = analyze_samples(primary, comparison)
    assert analysis["central_fit"]["window"] == 0.6
    assert analysis["grid_comparison_fit"]["window"] == 0.3
    assert all(
        row["grid_shift_mev"] == pytest.approx(0, abs=1e-9)
        for row in analysis["coefficients"].values()
    )


def test_relativistic_free_gas_analytic_coefficients():
    delta = np.arange(-12, 13) / 20
    k = HBARC * (3 * pi * pi * 0.16 / 2) ** (1 / 3)
    energy = [
        (1 + d) / 2 * kinetic_energy(k * (1 + d) ** (1 / 3), MASS)
        + (1 - d) / 2 * kinetic_energy(k * (1 - d) ** (1 / 3), MASS)
        for d in delta
    ]
    exact = free_gas_coefficients(0.16)
    assert exact[2] == pytest.approx(k * k / (6 * np.hypot(MASS, k)), rel=1e-14)
    fit = fit_even(delta, energy, window=0.3)
    for order in (2, 4, 6):
        assert fit["parameters"][f"S{order}_mev"] == pytest.approx(exact[order], abs=0.001)
    nr = free_gas_coefficients(0.16, mass=1e8)
    ef = k * k / (2e8)
    for order, value in [(2, ef / 3), (4, ef / 81), (6, 7 * ef / 2187)]:
        assert nr[order] == pytest.approx(value, rel=1e-9)


def test_logarithmic_term_does_not_become_taylor_coefficient():
    result = analyze_samples(samples(True), comparison=samples(True, grid=2))
    assert result["logarithmic_candidate"]
    assert result["logarithmic_fit"]["parameters"]["B4_mev"] == pytest.approx(0.8, abs=1e-7)
    for order in (4, 6):
        assert result["coefficients"][f"S{order}_mev"]["value_mev"] is None


def test_single_grid_is_not_a_convergence_proof():
    result = analyze_samples(samples())
    assert all(x["status"] == "unresolved" for x in result["coefficients"].values())
    with pytest.raises(ValueError, match="different grid"):
        analyze_samples(samples(), comparison=samples())


def test_missing_mirror_and_mixed_density_rejected():
    rows = samples()
    with pytest.raises(ValueError, match="mirror"):
        fit_even([r["delta"] for r in rows[:-1]], [r["energy_mev"] for r in rows[:-1]])
    rows[-1]["density_fm3"] = 0.17
    with pytest.raises(ValueError, match="mixed density"):
        analyze_samples(rows)


def test_partial_scan_does_not_claim_full_window_coverage():
    rows = [row for row in samples() if abs(row["delta"]) <= 0.3]
    with pytest.raises(ValueError, match="not covered"):
        fit_even([r["delta"] for r in rows], [r["energy_mev"] for r in rows])
    result = analyze_samples(rows, comparison=[{**r, "grid": {"n_s": 2}} for r in rows])
    assert result["covered_fit_windows"] == [0.3]
    assert all(c["status"] == "unresolved" for c in result["coefficients"].values())
    assert all("incomplete" in c["reasons"][0] for c in result["coefficients"].values())
