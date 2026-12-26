"""Checks for Wang (17)-(21), starting energies, boosts and angular traces."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from rbhf.full_dirac.kinematics import Spectrum, boost, invert, spin_trace, wigner_trace
from rbhf.full_dirac.solver import HoleGrid, Mesh, Sampling, Settings, solve
from rbhf.full_dirac.traces import TraceKernel, TraceTable
from rbhf.full_dirac.validation import direct_traces
from rbhf.model import MASS


def test_wigner_coefficients():
    for j in range(13):
        assert_allclose(wigner_trace(j), spin_trace(j), atol=1e-12)


def test_inversion_and_free_gas():
    p = np.linspace(0, 265.0, 8)
    fields = np.array([-400 + p / 20, 310 - p / 30, -p / 30])
    s = Spectrum(p, fields)
    m, ps, e, ep, en = s(p)
    a, b = e / m, ps / m
    us, zero, space = fields
    v = a * zero + b * space
    sig = np.array([v + us, b * zero + a * space, v - us])
    assert_allclose(invert(sig, m, ps), fields, atol=1e-12)
    assert_allclose((ep + en) / 2, zero)
    mass, pstar, _, _, _ = s(np.array([500.0, 800.0]))
    assert_allclose(mass, m[-1])
    assert_allclose(pstar, [500 + space[-1], 800 + space[-1]])
    grid = HoleGrid(265.0, Mesh())
    s = Spectrum(p, np.zeros_like(fields))
    e = grid.energies(s, np.zeros((24, 24, 12)))
    ref = quad(lambda x: 3 * x * x * (np.hypot(MASS, x * 265) - MASS), 0, 1)[0]
    assert_allclose([e["energy_mev"], e["spectrum_energy_mev"]], ref, atol=1e-11)


def test_boost_invariants_and_angular_projection():
    p, h, mu = 170.0, 215.0, np.array([-0.8, -0.3, 0.6, 0.95])
    ep, eh = 870.0, 890.0
    half, q, z = boost(p, h, mu, ep, eh)
    _, other, cos2 = boost(h, p, mu, eh, ep)
    assert_allclose(q, other, atol=1e-12)
    gamma = 1 / np.sqrt(1 - (2 * half / (ep + eh)) ** 2)
    ec = gamma * (ep - p * (p + h * mu) / (ep + eh))
    assert_allclose(ec**2 - q**2, ep**2 - p**2, rtol=1e-13)
    assert_allclose(cos2, -(z * mu - np.sqrt(1 - z * z) * np.sqrt(1 - mu * mu)), atol=1e-13)
    _, q, z = boost(p, p, np.array([-1.0]), ep, ep)
    assert_allclose([q, z], [[p], [1.0]])


def test_spectral_solver_matches_direct_both_branches():
    mesh = Mesh(3, 12, 16, 8, 8)
    grid = HoleGrid(260.0, mesh)
    s = Spectrum(grid.p, np.array([-380 + grid.p / 20, 300 - grid.p / 30, -grid.p / 30]))
    starts = [1750.0, 590.0]
    fast, _ = TraceKernel(260.0, "A", mesh, np.array([100.0]), np.array([155.0])).traces(
        s, np.array(starts)
    )
    direct = direct_traces(s, mesh, "A", 100.0, 155.0, starts)
    assert_allclose(fast[:, 0, :, 0], direct, rtol=1e-10, atol=1e-16)
    trace = TraceTable(grid.kf, "A", mesh, Sampling(8, 8, 7, 4))
    both, _ = trace.evaluate(s, *grid.geometry(s, grid.p))
    only, _ = trace.evaluate(s, *grid.geometry(s, grid.p), False)
    assert_allclose(both[0], only[0], atol=1e-16)
    assert np.max(abs(both[1:] - only[1:])) > 1e-7
    assert abs(grid.integrate(s, both)[1, 0]) < 1e-11


def test_point_and_resume_guard(tmp_path):
    path = tmp_path / "case.json"
    options = dict(mesh=Mesh(3, 12, 10, 8, 8), sampling=Sampling(8, 8, 7, 4), path=path)
    r = solve(**options)
    assert r["status"] == "converged" and abs(r["energy_difference_mev"]) < 0.01
    assert r["fields_mev"][2][0] == 0
    assert solve(**options, resume=True) == json.loads(path.read_text())
    with pytest.raises(ValueError, match="incompatible"):
        solve(kf=1.4, resume=True, **options)
    failed = solve(settings=Settings(max_iter=1), **options)
    assert failed["status"] == "failed" and "energy_mev" not in failed
    # A failed checkpoint is diagnostic, not a hot start or an accepted result.
    path.write_text(json.dumps({**failed, "fields_mev": None}), encoding="utf8")
    retry = solve(settings=Settings(max_iter=1), resume=True, **options)
    assert retry["history"] == failed["history"] and retry["iterations"] == 1
