"""Checks for signed external legs and the positive intermediate pair."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from rbhf.dirac import _states
from rbhf.full_dirac.checks import legacy_limit, sample
from rbhf.full_dirac.direct import spinor_projection
from rbhf.full_dirac.kernel import (
    SIGNS,
    BareKernel,
    entries,
    exchange,
    ls_matrix,
    matrix,
    radial,
)
from rbhf.full_dirac.ladder import Mesh, pair_grid, propagator
from rbhf.quadrature import pauli


@pytest.mark.parametrize("name", list("ABC"))
def test_positive_limit(name):
    result = legacy_limit(name)
    assert result["relative_max"] < 1e-8
    assert max(map(abs, result["delta_fm"])) < 0.003


def test_four_sectors():
    probe = sample()
    assert probe["linear_residual"] < 1e-10
    assert probe["norm_error"] < 1e-12
    for key in SIGNS:
        for name in ("parity_error", "direct_error", "split_error"):
            assert probe["blocks"][key][name] < 1e-10


def test_reciprocity_and_mixed_legs():
    p = np.array([0.0, 120.0, 270.0])
    m = np.array([590.0, 600.0, 625.0])
    r = radial(m, p)
    v = BareKernel(p[:, None], p, "C", entries(3), 24).contract(r[:, :, None], r[:, None, :])
    for j in range(4):
        u = ls_matrix(j)
        assert_allclose(u @ u.T, np.eye(len(_states(j))), atol=1e-13)
        for t in (0, 1):
            e = exchange(j, t)
            for sign in ("++++", "-+-+", "-++-"):
                a = matrix(v, sign, j, t)
                phase = e[:, None, None, None] * e[None, :, None, None] if sign == "-++-" else 1
                assert_allclose(a, a.transpose(1, 0, 3, 2) * phase, atol=1e-15)
        assert_allclose(
            matrix(v, "-+++", j, 1)[:, :, 2, 1],
            spinor_projection("-+++", j, 1, 270.0, 120.0, 625.0, 600.0, "C"),
            atol=1e-15,
        )


def test_pauli_boundary_and_tail():
    for p in (0.0, 125.0, 250.0):
        k, w = pair_grid(np.array([p]), 250.0, Mesh())
        assert k.shape == (1, 24) and np.all(w > 0)
        assert np.all(pauli(k, p, 250) > 0)
    k, w = pair_grid(np.array([120.0]), 250.0, Mesh(cutoff=30000.0))
    long_k, u = pair_grid(np.array([120.0]), 250.0, Mesh(cutoff=150000.0, extra=12))
    assert_allclose(k, long_k[:, :24], rtol=0, atol=0)
    assert_allclose(w, u[:, :24], rtol=0, atol=0)
    assert_allclose(propagator(np.array([0.0, 1.0]), np.array([1.0, 2.0]), 2.0), [0.0, -0.5])
    with pytest.raises(ArithmeticError):
        propagator(np.ones(2), np.array([1.0, 2.0]), 2.0)


def test_helicity_unreduced_equation_and_born_limit():
    from rbhf.full_dirac.ladder import direct_ladder

    p = np.array([300.0, 790.0, 2100.0, 125.0])
    r = radial(np.array(670.0), p)
    v = BareKernel(p[:, None], p, "B", entries(2), 32).contract(r[:, :, None], r[:, None, :])
    d = -np.array([10000.0, 30000.0, 25000.0])
    for j in range(3):
        t = 1
        u = ls_matrix(j)
        h = {}
        for key in SIGNS:
            h[key] = np.einsum("af,abij,bg->figj", u, matrix(v, key, j, t), u)
            assert_allclose(
                h[key][2:], (-1) ** key.count("-") * h[key][1::-1, :, ::-1, :], atol=1e-16
            )
        x = h["++++"][:, :3, :, :3].reshape(12, 12)
        a = np.eye(12) - x * np.tile(d, 4)
        xp = h["++++"][:, 3, :, :3].reshape(4, 12)
        xn = h["-+++"][:, 3, :, :3].reshape(4, 12)
        ex = u.T @ np.diag(exchange(j, t)) @ u
        xe = ex @ xn @ np.kron(ex, np.eye(3))
        g, _ = direct_ladder(v, d, j, t)
        zero, _ = direct_ladder(v, np.zeros_like(d), j, t)
        for key, left, right in zip(SIGNS, (xp, xn, xn, xn), (xp, xp, xn, xe), strict=True):
            ref = h[key][:, 3, :, 3] + (left * np.tile(d, 4)) @ np.linalg.solve(a, right.T)
            assert_allclose(u.T @ g[key][:, :, 0, 0] @ u, ref, atol=1e-15)
            assert_allclose(u.T @ zero[key][:, :, 0, 0] @ u, h[key][:, 3, :, 3], atol=1e-15)
