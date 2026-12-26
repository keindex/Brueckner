"""Independent checks of the hole phase space, energy and self-consistency."""

from math import fsum, pi

import numpy as np
import pytest
from scipy.integrate import quad
from threadpoolctl import threadpool_limits

from rbhf.matter import HoleIntegral, energy_pairs, kinetic_energy, single_particle_pairs
from rbhf.model import HBARC, MASS, Grid
from rbhf.quadrature import gauss
from rbhf.solver import ConvergenceError, Settings, solve
from rbhf.thompson import Ladder


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.7, 1.0])
def test_hole_volume_and_moment(fraction):
    kf = 250.0
    pairs = single_particle_pairs(fraction * kf, kf, Grid())
    assert np.max(pairs.h2) < kf**2
    assert pairs.weights.sum() == pytest.approx(kf**3 / 6)
    # Isotropy: hole momentum moments do not depend on the fixed partner p.
    assert np.sum(pairs.weights * pairs.h2) == pytest.approx(kf**5 / 10)


def test_two_hole_trace():
    kf = 250.0
    pairs = energy_pairs(kf, Grid())
    assert np.max(pairs.p2) < kf**2 and np.max(pairs.h2) < kf**2
    assert pairs.weights.sum() == pytest.approx(kf**3 / 12, rel=1e-6)
    assert np.sum(pairs.weights * (pairs.p2 + pairs.h2)) == pytest.approx(kf**5 / 10, rel=2e-6)


@threadpool_limits.wrap(limits=1, user_api="blas")
def test_two_hole_energy_equals_half_single_particle_average():
    """Check Eqs. (98) and (99) wave by wave, without fitting U to two constants."""
    kf, mass = 1.35 * HBARC, 0.61 * MASS
    grid = Grid(j_max=1, n_k=6, n_tail=22, n_theta=56, n_s=8, n_q=8, n_t=3)
    pair = HoleIntegral(energy_pairs(kf, grid), kf, "B", grid).evaluate(mass)[0]
    p, w = gauss(8, 0, kf)
    samples = [
        HoleIntegral(single_particle_pairs(x, kf, grid), kf, "B", grid).evaluate(mass)[0]
        for x in p
    ]
    for label, energy in pair.items():
        average = 3 / kf**3 * np.sum(w * p**2 * [u[label] for u in samples])
        assert energy == pytest.approx(average / 2, abs=3e-4), label


@threadpool_limits.wrap(limits=1, user_api="blas")
def test_angle_average_only_changes_starting_energy():
    """Check the Eq. (96) branch with explicit averaging of the input momenta."""
    kf, mass = HBARC * 1.35, 0.61 * MASS
    grid = Grid(j_max=1, n_s=4, n_q=4, n_k=6, n_t=3, n_tail=20)
    pairs = energy_pairs(kf, grid)
    integral = HoleIntegral(pairs, kf, "B", grid)
    calculated, _, _ = integral.evaluate(mass, angle_average_start=True)
    avg = (pairs.p2 + pairs.h2) / 2
    g = integral.ladder.solve(mass, avg, avg)
    norm = mass**2 / np.sqrt((mass**2 + pairs.p2) * (mass**2 + pairs.h2))
    for wave, values in g.waves.items():
        ref = integral.multiplicity[wave] * np.sum(pairs.weights * norm * values)
        assert calculated[wave] == pytest.approx(ref, abs=1e-10), wave
    exact, _, _ = integral.evaluate(mass)
    assert abs(fsum(exact.values()) - fsum(calculated.values())) > 1e-4


def test_kinetic_energy():
    kf = 1.35 * HBARC
    assert kinetic_energy(kf, MASS - 355.9) == pytest.approx(15.16, abs=0.01)
    free = quad(lambda p: p * p * (np.hypot(MASS, p) - MASS), 0, kf)[0]
    assert kinetic_energy(kf, MASS) == pytest.approx(free * 3 / kf**3)


@pytest.fixture(scope="module")
def benchmark():
    return solve(1.35)


def test_converged_bonn_b(benchmark):
    r = benchmark
    assert r.field_residual_mev < 1e-3 and r.linear_residual < 1e-10
    assert r.min_reciprocal_gain > 0.005
    assert r.energy_mev == pytest.approx(-13.55, abs=1.0)
    assert r.scalar_mev == pytest.approx(-355.9, abs=20)
    assert r.vector_mev == pytest.approx(278.4, abs=20)
    assert r.potential_mev == pytest.approx(fsum(r.waves_mev.values()), abs=1e-12)
    assert r.kinetic_mev + r.potential_mev == pytest.approx(r.energy_mev)
    assert r.mass_ratio == pytest.approx(1 + r.scalar_mev / MASS)
    assert r.density_fm3 == pytest.approx(2 * 1.35**3 / (3 * pi * pi))
    assert r.history[-1].u_low_mev == pytest.approx(r.spectrum(0)[0], abs=1e-6)
    assert r.history[-1].u_high_mev == pytest.approx(r.spectrum(1.35)[0], abs=1e-4)
    assert r.waves_mev["3S1"] == pytest.approx(-17.1, abs=0.5)


def test_failed_field_iteration_is_not_returned():
    grid = Grid(j_max=1, n_k=5, n_tail=8, n_s=4, n_q=4, n_t=1)
    with pytest.raises(ConvergenceError) as err:
        solve(1.35, grid=grid, settings=Settings(max_iterations=1))
    assert len(err.value.history) == 1


def test_reject_open_channel():
    kf = 200.0
    ladder = Ladder(np.array([0.0]), np.array([[1.1 * kf]]), kf, "B", Grid(j_max=0))
    p_squared = np.array([[[(1.1 * kf) ** 2]]])
    with pytest.raises(ValueError, match="only hole pairs"):
        ladder.solve(MASS, p_squared, p_squared)
