"""Auditable two-body checks for the full Dirac space extension."""

import json
from dataclasses import asdict
from math import pi
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..dirac import _gammas, _states
from ..model import HBARC, MASS, Grid, bonn
from ..potential import Projection
from ..quadrature import Array, particles, pauli
from ..reference import VACUUM
from ..thompson import VACUUM_GRID
from .direct import spinor_projection
from .kernel import SIGNS, BareKernel, entries, exchange, ls_matrix, matrix, radial, spinor
from .ladder import Mesh, direct_ladder, measure, pair_grid, propagator

ROOT = Path("results/wang-2021-v1")


def _bare(p: Array, name: str, m: float, jmax: int, angle: int, forward: bool = True) -> dict:
    r = radial(np.array(m), p)
    return BareKernel(p[:, None], p, name, entries(jmax), angle, forward=forward).contract(
        r[:, :, None], r[:, None, :]
    )


def legacy_limit(name: str) -> dict:
    """Compare the ++ block against the independent analytic Bonn projection and threshold a (fm)."""
    p = np.array([0.0, 80.0, 250.0, 1500.0])
    grid = Grid(j_max=10, n_theta=96)
    blocks = _bare(p, name, 600.0, grid.j_max, grid.n_theta)
    errors = []
    for ch, v in Projection(p[None], name, grid).blocks(600.0):
        ix = [_states(ch.j).index((ell, ch.spin)) for ell in ch.orbitals]
        out = matrix(blocks, "++++", ch.j, ch.isospin)[np.ix_(ix, ix)]
        if len(ix) == 2:
            out[0, 1] *= -1
            out[1, 0] *= -1
        errors.append(float(np.linalg.norm(out - v[0]) / np.linalg.norm(v[0])))
    k, w = particles(np.zeros(1), 0.0, VACUUM_GRID)
    energy = np.hypot(k[0], MASS)
    d = propagator(w[0] * k[0] ** 2 * (MASS / energy) ** 2, energy, np.array(2 * MASS))
    v = _bare(np.r_[k[0], 0.0], name, MASS, 1, 96)
    values = []
    for j, t, a in [(0, 1, 0), (1, 0, 2)]:
        g, _ = direct_ladder(v, d, j, t)
        values.append(float(g["++++"][a, a, 0, 0] * pi / 2 * MASS * HBARC))
    return {
        "relative_max": max(errors),
        "a_np_fm": values[0],
        "a_t_fm": values[1],
        "delta_fm": (np.array(values) - VACUUM[name]).tolist(),
        "mesons": [asdict(m) for m in bonn(name)],
    }


def sample() -> dict:
    """Validate all four signs on a nontrivial medium grid, returning V, G and D."""
    j, t = 1, 0
    mass = 600.0
    kf = 1.35 * HBARC
    p = np.array([85.0])
    k, w = pair_grid(p, kf, Mesh())
    e = np.sqrt(mass**2 + k**2 + p[:, None] ** 2)
    start = 2 * np.hypot(135.0, mass)
    d = propagator(measure(k, w, p, kf, np.array(mass), e), e, start)[0]
    momenta = np.r_[k[0], 120.0, 270.0]
    v = _bare(momenta, "A", mass, 1, 24, False)
    split, r = direct_ladder(v, d, j, t)
    full, r2 = direct_ladder(v, d, j, t, split=False)
    out = {
        "kinematics_mev": {
            "P": p.item(),
            "kF": kf,
            "W": start,
            "M*": mass,
            "p*": momenta[-2:].tolist(),
            "E+": np.hypot(momenta[-2:], mass).tolist(),
            "E-": (-np.hypot(momenta[-2:], mass)).tolist(),
        },
        "potential": "A",
        "J": j,
        "T": t,
        "k_mev": k[0].tolist(),
        "Q_av": pauli(k[0], p[0], kf).tolist(),
        "D_mev2": d.tolist(),
        "linear_residual": max(r, r2),
        "blocks": {},
    }
    u = ls_matrix(j)
    for label in SIGNS:
        value = matrix(v, label, j, t)[:, :, -1, -2]
        ref = spinor_projection(label, j, t, 270.0, 120.0, mass, mass, "A")
        h = u.T @ ref @ u
        phase = (-1) ** label.count("-")
        out["blocks"][label] = {
            "V_mev^-2": value.tolist(),
            "G_mev^-2": full[label][:, :, -1, -2].tolist(),
            "parity_error": float(np.max(abs(h - phase * h[::-1, ::-1])) / np.max(abs(h))),
            "direct_error": float(np.linalg.norm(value - ref) / np.linalg.norm(ref)),
            "split_error": float(
                np.linalg.norm(split[label] - full[label]) / np.linalg.norm(full[label])
            ),
        }
    eta = exchange(j, t)
    out["exchange_error"] = int(np.max(abs(eta**2 - 1)))
    metric = _gammas()[0]
    out["norm_error"] = max(
        float(abs(s @ metric @ s - (-1) ** neg))
        for neg in (0, 1)
        for s in [spinor(270.0, mass, np.array([1.0, 0.0]), bool(neg))]
    )
    return out


@threadpool_limits.wrap(limits=1, user_api="blas")
def main() -> int:
    """Print and archive the kernel diagnostics; return nonzero on mismatch."""
    checks = {name: legacy_limit(name) for name in "ABC"}
    probe = sample()
    passed = all(
        v["relative_max"] < 1e-8 and max(map(abs, v["delta_fm"])) < 0.003
        for v in checks.values()
    )
    passed &= max(probe[k] for k in ("linear_residual", "exchange_error", "norm_error")) < 1e-10
    passed &= all(
        max(v[k] for k in ("parity_error", "direct_error", "split_error")) < 1e-10
        for v in probe["blocks"].values()
    )
    record = {
        "paper": "2103.12960v1",
        "convention": "V and G include (2 pi)^-3; D excludes it",
        "M_mev": MASS,
        "hbarc_mev_fm": HBARC,
        "vacuum_grid": asdict(VACUUM_GRID),
        "probe_grid": asdict(Mesh(j_max=1, angle=24)),
        "positive_limit": checks,
        "sample": probe,
        "passed": passed,
    }
    text = json.dumps(record, indent=2, allow_nan=False)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "kernel-checks.json").write_text(text + "\n", encoding="utf8")
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
