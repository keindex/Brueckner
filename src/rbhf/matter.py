"""Occupied-pair quadrature and energy functional in symmetric matter, Eqs. (97)–(103)."""

from dataclasses import dataclass

import numpy as np

from .model import MASS, Grid
from .quadrature import Array, gauss
from .thompson import Ladder, wave_weights


@dataclass
class Pairs:
    """Hole-pair kinematics (MeV) and trace weights (MeV^3) before spinor normalization."""

    s: Array
    q: Array
    p2: Array
    h2: Array
    weights: Array


def single_particle_pairs(p: float, kf: float, grid: Grid) -> Pairs:
    """Return the integration rule for U(p) in MeV, Eq. (98), at fixed p in the sea."""
    if not 0 <= p <= kf or kf <= 0:
        raise ValueError("require 0 <= p <= kF and positive kF")
    # \(d^3h=8\,d^3s\) changes the trace factor from \(1/4\) to \(2\).
    if p == 0:
        s, ws = gauss(grid.n_s, 0, kf / 2)
        q = s[:, None]
        return Pairs(
            s,
            q,
            np.zeros_like(q[..., None]),
            4 * q[..., None] ** 2,
            (4 * ws * s**2)[:, None, None],
        )
    split = (kf - p) / 2
    s, ws = gauss(grid.n_s, split, (kf + p) / 2)
    if split > 0:
        s0, w0 = gauss(grid.n_s, 0, split)
        s, ws = np.r_[s0, s], np.r_[w0, ws]
    lower = np.clip((p * p + 4 * s * s - kf * kf) / (4 * s * p), -1, 1)
    t, wt = gauss(grid.n_q, lower, 1.0)
    cross = 2 * s[:, None] * p * t
    q = np.sqrt(np.maximum(p * p + s[:, None] ** 2 - cross, 0.0))
    h2 = np.maximum(p * p + 4 * s[:, None] ** 2 - 2 * cross, 0.0)
    weights = 2 * (ws * s * s)[:, None] * wt
    return Pairs(s, q, np.full_like(h2[..., None], p * p), h2[..., None], weights[..., None])


def energy_pairs(kf: float, grid: Grid) -> Pairs:
    """Return the two-hole rule for the interaction energy per particle (MeV), Eq. (99)."""
    # With \(\mathbf p=\mathbf s+\mathbf q\) and \(\mathbf h=\mathbf s-\mathbf q\), the Jacobian is 8.
    s, ws = gauss(grid.n_s, 0, kf)
    q1, w1 = gauss(grid.n_q, 0, kf - s)
    q2, w2 = gauss(grid.n_q, kf - s, np.sqrt(kf * kf - s * s))
    q, wq = np.hstack((q1, q2)), np.hstack((w1, w2))
    base = s[:, None] ** 2 + q * q
    twice_sq = 2 * s[:, None] * q
    tmax = np.minimum(1, (kf * kf - base) / twice_sq)
    t, wt = gauss(grid.n_t, 0, tmax)
    p2, h2 = (
        base[..., None] + twice_sq[..., None] * t,
        base[..., None] - twice_sq[..., None] * t,
    )
    weights = 6 / kf**3 * (ws * s * s)[:, None] * (wq * q * q)
    return Pairs(s, q, p2, h2, weights[..., None] * wt)


class HoleIntegral:
    """Reusable geometry for the occupied-state trace in Eq. (98) or Eq. (99)."""

    def __init__(self, pairs: Pairs, kf: float, potential: str, grid: Grid) -> None:
        self.pairs = pairs
        self.ladder = Ladder(pairs.s, pairs.q, kf, potential, grid)
        self.multiplicity = wave_weights(grid.j_max)

    def evaluate(
        self, mass: float, *, angle_average_start: bool = False
    ) -> tuple[dict[str, float], float, float]:
        """Return wave terms of U or V/A (MeV), Eqs. (98)–(99), and solver diagnostics."""
        pairs = self.pairs
        norm = mass**2 / np.sqrt((mass**2 + pairs.p2) * (mass**2 + pairs.h2))
        if angle_average_start:
            # Eq. (96) sets both squared momenta to their angular mean only in z.
            # One solve per (s,q) suffices. The spinor factors still depend on both holes.
            mean2 = (pairs.s[:, None] ** 2 + pairs.q**2)[..., None]
            g = self.ladder.solve(mass, mean2, mean2)
        else:
            g = self.ladder.solve(mass, pairs.p2, pairs.h2)
        waves = {
            key: float(self.multiplicity[key] * np.sum(pairs.weights * norm * value))
            for key, value in g.waves.items()
        }
        return waves, g.residual, g.min_reciprocal_gain


def kinetic_energy(kf: float, mass: float) -> float:
    """Return the kinetic term minus the free mass (MeV) in Eqs. (99), (101)."""
    if kf <= 0 or not np.isfinite(kf) or mass <= 0 or not np.isfinite(mass):
        raise ValueError("kf and mass must be finite and positive")
    p, w = gauss(32, 0, kf)
    e = np.hypot(mass, p)
    # Rationalize \((M\tilde M+p^2)/\tilde E_p-M\) to avoid subtracting rest energies.
    return float(3 / kf**3 * np.sum(w * p**4 / e * (1 - MASS / (e + mass))))
