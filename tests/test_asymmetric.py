"""Phase-space normalization, symmetric limit and species exchange tests."""

from math import fsum, pi

import numpy as np
import pytest
from numpy.testing import assert_allclose

from rbhf.asymmetric import (
    PairIntegral,
    occupied_pairs,
    pauli_pair,
    single_pairs,
    solve_asymmetric,
)
from rbhf.matter import HoleIntegral, energy_pairs
from rbhf.model import HBARC, MASS, Grid
from rbhf.quadrature import gauss, pauli
from rbhf.solver import Settings, solve


@pytest.mark.parametrize("p", [0.0, 100.0, 250.0, 300.0, 450.0])
def test_partner_volume(p):
    pairs = single_pairs(p, 250.0, Grid())
    assert pairs.weights.sum() == pytest.approx(250.0**3 / 6, rel=1e-12)
    assert np.max(pairs.h2) <= 250.0**2 * (1 + 1e-12)
    assert np.sum(pairs.weights * pairs.h2) == pytest.approx(250.0**5 / 10, rel=1e-12)


@pytest.mark.parametrize("first,second", [(250.0, 250.0), (300.0, 220.0), (220.0, 300.0)])
def test_two_sphere_volume(first, second):
    grid = Grid(n_s=12, n_q=12, n_t=3)
    total = first**3 + second**3
    pairs = occupied_pairs(first, second, total, grid)
    assert pairs.weights.sum() == pytest.approx(first**3 * second**3 / (6 * total), rel=1e-7)
    assert np.max(pairs.p2) <= first**2 * (1 + 1e-12)
    assert np.max(pairs.h2) <= second**2 * (1 + 1e-12)
    assert np.sum(pairs.weights * pairs.p2) / pairs.weights.sum() == pytest.approx(
        3 * first**2 / 5, rel=1e-7
    )
    assert np.sum(pairs.weights * pairs.h2) / pairs.weights.sum() == pytest.approx(
        3 * second**2 / 5, rel=1e-7
    )


def test_pauli_common_surface():
    k, s = np.meshgrid(np.linspace(0, 500, 30), np.linspace(0, 250, 20))
    q, mean = pauli_pair(k, s, 250.0, 250.0)
    assert_allclose(q, pauli(k, s, 250.0), atol=1e-15)
    assert_allclose(mean, 0.0, atol=1e-15)


def test_pauli_conditional_momenta_are_particles():
    k, s = np.meshgrid(np.linspace(0, 600, 41), np.linspace(0, 260, 25))
    projector, mean = pauli_pair(k, s, 300.0, 220.0)
    active = projector > 0
    assert np.all((k * k + s * s + 2 * k * s * mean)[active] >= 300.0**2 - 1e-10)
    assert np.all((k * k + s * s - 2 * k * s * mean)[active] >= 220.0**2 - 1e-10)
    swapped, inverse = pauli_pair(k, s, 220.0, 300.0)
    assert_allclose(projector, swapped)
    assert_allclose(mean, -inverse)


def test_pair_trace_symmetric_limit():
    kf, mass = 1.35 * HBARC, 0.65 * MASS
    grid = Grid(j_max=2, n_s=4, n_q=4, n_k=5, n_tail=12, n_theta=40, n_t=2)
    original = HoleIntegral(energy_pairs(kf, grid), kf, "B", grid).evaluate(mass)[0]
    pairs = occupied_pairs(kf, kf, 2 * kf**3, grid)
    identical = PairIntegral(pairs, kf, kf, "B", grid, True).evaluate(mass, mass).waves
    mixed = PairIntegral(pairs, kf, kf, "B", grid, False).evaluate(mass, mass).waves
    for wave, energy in original.items():
        assert 2 * identical.get(wave, 0) + mixed[wave] == pytest.approx(energy, abs=2e-9)


def test_asymmetric_solver_symmetric_limit():
    grid = Grid(j_max=2, n_s=4, n_q=4, n_k=6, n_tail=24, n_theta=48, n_t=2)
    settings = Settings(tolerance=1e-6, max_iterations=35)
    density = 2 * 1.35**3 / (3 * pi * pi)
    original = solve(1.35, grid=grid, settings=settings)
    result = solve_asymmetric(density, 0.0, grid=grid, settings=settings)
    assert result.energy_mev == pytest.approx(original.energy_mev, abs=2e-7)
    assert result.neutron_mass_mev == pytest.approx(original.effective_mass_mev, abs=2e-6)
    assert result.proton_mass_mev == pytest.approx(result.neutron_mass_mev, abs=1e-8)
    assert result.potential_mev == pytest.approx(
        fsum(v for w in result.pair_waves_mev.values() for v in w.values())
    )


def test_unequal_mass_energy_identity():
    first, second, m1, m2 = 290.0, 230.0, 585.0, 620.0
    total = first**3 + second**3
    errors = []
    for order in (4, 8):
        grid = Grid(j_max=1, n_s=order, n_q=order, n_t=3, n_k=6, n_tail=28, n_theta=48)
        holes = occupied_pairs(first, second, total, grid)
        energy = fsum(
            PairIntegral(holes, first, second, "B", grid, False).evaluate(m1, m2).waves.values()
        )
        direct = 0.0
        for lo, hi in ((0.0, second), (second, first)):
            momenta, weights = gauss(6, lo, hi)
            for p, w in zip(momenta, weights, strict=True):
                integral = PairIntegral(
                    single_pairs(p, second, grid), first, second, "B", grid, False
                )
                direct += 3 / total * w * p * p * fsum(integral.evaluate(m1, m2).waves.values())
        errors.append(abs(energy - direct))
    assert errors[1] < 5e-4
    assert errors[1] < errors[0] / 20
