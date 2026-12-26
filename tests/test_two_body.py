"""Vacuum benchmarks and independent checks of the partial-wave and ladder kernels."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre

from rbhf.model import MASS, Grid, bonn
from rbhf.potential import Projection, _integrals, angular_moments
from rbhf.quadrature import particles, pauli
from rbhf.thompson import scattering_lengths, solve_block, wave_weights


@pytest.mark.parametrize(
    "model,singlet,triplet",
    [("A", -23.752, 5.482), ("B", -23.747, 5.474), ("C", -23.740, 5.475)],
)
def test_vacuum_table2(model, singlet, triplet):
    values = scattering_lengths(model)
    assert values["a_np_fm"] == pytest.approx(singlet, abs=0.003)
    assert values["a_t_fm"] == pytest.approx(triplet, abs=0.003)
    assert values["linear_residual"] < 1e-10


def test_angular_projection():
    pion = bonn("B")[0]
    p = np.array([[800.0, 825.0]])
    moments = angular_moments(p, pion, Grid(n_theta=64))
    for j in (0, 1, 3, 6):

        def kernel(t, j=j):
            transfer = 800**2 + 825**2 - 2 * 800 * 825 * t
            form = (pion.cutoff**2 - pion.mass**2) / (pion.cutoff**2 + transfer)
            return eval_legendre(j, t) * form**2 / (pion.mass**2 + transfer)

        expected = quad(kernel, -1, 1, epsabs=1e-17)[0]
        assert moments[j, 0, 0, 1] == pytest.approx(expected, rel=1e-10, abs=1e-17)


@pytest.mark.parametrize("j", [1, 3, 8])
def test_tensor_moments_against_direct_quadrature(j):
    """Check all seven Eq. (75) weights independently of the recurrence."""
    rho = bonn("B")[2]
    p, q = 512.0, 270.0
    moments = angular_moments(np.array([[p, q]]), rho, Grid())
    actual = [a[0, 0, 1] for a in _integrals(moments, j, tensor=True)]
    x, w = np.polynomial.legendre.leggauss(100)
    transfer2 = p**2 + q**2 - 2 * p * q * x
    form = (rho.cutoff**2 - rho.mass**2) / (rho.cutoff**2 + transfer2)
    kernel = w * form**2 / (rho.mass**2 + transfer2)
    pj, prev = eval_legendre(j, x), eval_legendre(j - 1, x)
    b = (j * x * pj + prev) / (j + 1)
    c = np.sqrt(j / (j + 1)) * (x * pj - prev)
    expected = np.array([pj, x * pj, b, c, x**2 * pj, x * b, x * c]) @ kernel
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=3e-19)


def test_pauli_limits_and_geometry():
    assert pauli(1.1, 0.0, 1.0) == 1
    assert pauli(1.0, 0.0, 1.0) == 0
    assert pauli(0.0, 0.4, 1.0) == 0
    k = np.array([0.1, 0.9, 1.2, 1.6, 2.0])
    s = 0.55
    t = np.linspace(-1, 1, 100001)[:, None]
    exact = np.mean(k * k + s * s - 2 * s * k * abs(t) > 1, axis=0)
    np.testing.assert_allclose(pauli(k, s, 1), exact, atol=2e-5)


def test_channels_and_hermiticity():
    grid = Grid(j_max=4)
    proj = Projection(np.array([[0.0, 120.0, 331.0, 652.0]]), "B", grid)
    weights = {}
    for ch, v in proj.blocks(MASS * 0.625):
        np.testing.assert_allclose(v, v.transpose(0, 2, 1, 4, 3), rtol=1e-12, atol=1e-17)
        for ell, name in zip(ch.orbitals, ch.labels, strict=True):
            assert (ell + ch.spin + ch.isospin) % 2 == 1
            weights[name] = ch.degeneracy
        if ch.labels == ("3S1", "3D1"):
            assert abs(v[0, 0, 1, 0, 1]) > 1e-7
            assert abs(v[0, 1, 0, 0, 1]) < 1e-17
    assert weights == wave_weights(grid.j_max)
    assert len(weights) == 2 + 4 * grid.j_max
    assert weights["1S0"] == weights["3S1"] == 3


def test_scalar_ladder_geometric_series():
    v = np.full((1, 1, 1, 3, 3), 0.3)
    d = np.array([[[[-0.1, -0.2], [-0.7, -0.4]]]])
    result, residual, indicator = solve_block(v, d)
    np.testing.assert_allclose(result[..., 0], 0.3 / (1 - 0.3 * d.sum(axis=-1)))
    assert residual < 1e-14 and 0.9 < indicator <= 1.0


def test_coupled_ladder_matches_explicit_equation():
    rng = np.random.default_rng(911)
    v = rng.normal(0, 0.1, (6, 6))
    v = (v + v.T) / 2
    rectangle = v.reshape(1, 2, 3, 2, 3).transpose(0, 1, 3, 2, 4)
    d = np.array([-0.12, -0.44])
    values, residual, _ = solve_block(rectangle, d.reshape(1, 1, 1, 2))
    row = np.ix_((0, 1, 3, 4), (0, 1, 3, 4))
    column = np.ix_((0, 1, 3, 4), (2, 5))
    kernel = np.diag(np.tile(d, 2))
    rhs = v[column]
    expected = v[np.ix_((2, 5), (2, 5))] + rhs.T @ kernel @ np.linalg.solve(
        np.eye(4) - v[row] @ kernel, rhs
    )
    np.testing.assert_allclose(values[0, 0, 0], expected.diagonal(), rtol=1e-12)
    assert residual < 1e-12


@pytest.mark.parametrize("s", [np.array([0.0]), np.array([0.1, 120.0, 275.0])])
def test_extended_cutoff_preserves_nodes_and_weights(s):
    original = Grid(k_max=100000, n_tail=128)
    extended = Grid(k_max=150000, n_tail=160, tail_split=100000, n_tail_upper=32)
    k, w = particles(s, 280.0, original)
    new_k, new_w = particles(s, 280.0, extended)
    np.testing.assert_array_equal(new_k[:, :-32], k)
    np.testing.assert_array_equal(new_w[:, :-32], w)
    extra = new_k[:, -32:]
    weights = new_w[:, -32:]
    assert np.all((extra > original.k_max) & (extra < extended.k_max))
    assert np.all(weights > 0)
    np.testing.assert_allclose(weights.sum(axis=1), 50000, rtol=1e-13)
    np.testing.assert_allclose((weights / extra).sum(axis=1), np.log(1.5), rtol=1e-13)


def test_invalid_log_tail_split():
    with pytest.raises(ValueError, match="tail_split"):
        Grid(n_tail_upper=1)
    with pytest.raises(ValueError, match="n_tail_upper"):
        Grid(tail_split=12000, n_tail_upper=0)
    with pytest.raises(ValueError, match="n_tail_upper"):
        Grid(tail_split=12000, n_tail=32, n_tail_upper=32)
    with pytest.raises(ValueError, match="tail_split"):
        Grid(tail_split=30000, n_tail_upper=8)
    with pytest.raises(ValueError, match="tail_split"):
        particles(np.array([0.0]), 600.0, Grid(tail_split=1400, n_tail_upper=8))
