"""Real particle-particle Thompson equation for occupied external pairs and vacuum threshold."""

from dataclasses import dataclass
from math import pi

import numpy as np
from threadpoolctl import threadpool_limits

from .model import HBARC, MASS, Channel, Grid
from .potential import Projection
from .quadrature import Array, particles, pauli


@dataclass
class GMatrix:
    """On-shell G_LL (MeV^-2) and dimensionless residual and gain diagnostics."""

    waves: dict[str, Array]
    residual: float
    min_reciprocal_gain: float


def solve_block(v: Array, d: Array) -> tuple[Array, float, float]:
    """Solve Eq. (95) for one LSJ block and return diagonal G_LL (MeV^-2).

    Axes of v are (s, L', L, k' or q', k or q), with all external points last.
    Axes of d are (s, q, starting energy, k) with d <= 0. The other outputs are
    the maximum relative residual and the minimum reciprocal RHS gain.
    """
    ns, nq, nt, nk = d.shape
    nl = v.shape[1]
    size = nl * nk
    vkk = v[..., :nk, :nk].transpose(0, 1, 3, 2, 4).reshape(ns, size, size)
    vkq = v[..., :nk, nk:].transpose(0, 4, 1, 3, 2).reshape(ns, nq, size, nl)
    born = np.stack(
        [np.diagonal(v[:, lidx, lidx, nk:, nk:], axis1=1, axis2=2) for lidx in range(nl)],
        axis=-1,
    )
    diagonal = np.tile(d, (1, 1, 1, nl))
    result = np.empty((ns, nq, nt, nl))
    residual = 0.0
    min_indicator = float("inf")
    # Limit transient matrix allocation even for a large partial-wave cutoff or mesh.
    step = max(1, 2_000_000 // (nq * nt * size * size))
    for start in range(0, ns, step):
        sl = slice(start, start + step)
        # Symmetrize with \(\sqrt{-D}\) before solving. Measure
        # amplification for the physical right-hand sides.
        # Past an isolated pole, the matrix need not be positive definite.
        weights = np.sqrt(-diagonal[sl])[..., None, :]
        system = np.eye(size) + weights.swapaxes(-2, -1) * vkk[sl, None, None] * weights
        rhs = vkq[sl, :, None] * weights.swapaxes(-2, -1)
        sol = np.linalg.solve(system, rhs)
        err = np.max(np.abs(system @ sol - rhs), axis=(-2, -1))
        scale = np.max(np.abs(rhs), axis=(-2, -1))
        residual = max(residual, float(np.max(err / np.maximum(scale, 1e-30))))
        norm = np.max(np.abs(system).sum(axis=-1), axis=-1)
        # Reciprocal RHS amplification, not a full condition number.
        inf_solution = np.max(np.abs(sol), axis=(-2, -1))
        indicator = np.divide(
            scale, norm * inf_solution, out=np.ones_like(scale), where=inf_solution > 0
        )
        min_indicator = min(min_indicator, float(indicator.min()))
        result[sl] = born[sl, :, None] - (rhs * sol).sum(axis=-2)
    if not np.isfinite(result).all() or residual > 1e-8:
        raise ArithmeticError(f"unstable Thompson solve, relative residual {residual:g}")
    return result, residual, min_indicator


class Ladder:
    """Cache an interaction grid for occupied pairs at given s and q, Eqs. (95)–(100)."""

    def __init__(self, s: Array, q: Array, kf: float, potential: str, grid: Grid) -> None:
        self.kf = kf
        k, w = particles(s, kf, grid)
        self.kinetic2 = k * k + s[:, None] ** 2
        self.measure = w * k * k * pauli(k, s[:, None], kf)
        self.projection = Projection(np.hstack((k, q)), potential, grid)

    def solve(self, mass: float, p2: Array, h2: Array) -> GMatrix:
        """Compute G (MeV^-2) for the supplied starting momenta, Eqs. (95)–(100).

        Input squared momenta (MeV^2) broadcast to (s, q, hole angle).
        """
        if mass <= 0 or not np.isfinite(mass):
            raise ValueError("effective mass must be finite and positive")
        cap = self.kf**2 * (1 + 16 * np.finfo(float).eps)
        if any(np.any(~np.isfinite(x) | (x < 0) | (x > cap)) for x in (p2, h2)):
            raise ValueError("only hole pairs and the vacuum threshold are supported")
        e2 = mass**2 + self.kinetic2
        mid = self.kinetic2[:, None, None, :]
        ek = np.sqrt(e2)[:, None, None, :]

        # Rationalize both differences to avoid cancellation at the Fermi surface.
        def diff(momentum2: Array) -> Array:
            return (momentum2[..., None] - mid) / (np.sqrt(mass**2 + momentum2[..., None]) + ek)

        denom = diff(p2) + diff(h2)
        active = self.measure[:, None, None, :] > 0
        if np.any((denom >= 0) & active):
            raise ValueError("only hole pairs and the vacuum threshold are supported")
        numer = (self.measure * mass**2 / e2)[:, None, None, :]
        d = np.divide(numer, denom, out=np.zeros_like(denom), where=active)
        waves = {}
        worst = 0.0
        min_indicator = 1.0
        for channel, v in self.projection.blocks(mass):
            g, residual, indicator = solve_block(v, d)
            min_indicator = min(min_indicator, indicator)
            worst = max(worst, residual)
            for idx, name in enumerate(channel.labels):
                waves[name] = g[..., idx]
        return GMatrix(waves, worst, min_indicator)


def wave_weights(j_max: int) -> dict[str, int]:
    """Return trace weights (2J+1)(2T+1) used in Eqs. (98)–(99)."""
    weights = {}
    for j in range(j_max + 1):
        for spin, ell in ((0, j), (1, j), (1, j - 1), (1, j + 1)):
            if ell < 0 or j == ell == 0 and spin == 1:
                continue
            channel = Channel(j, spin, (ell,))
            weights[channel.labels[0]] = channel.degeneracy
    return weights


VACUUM_GRID = Grid(j_max=1, n_k=40, n_tail=40, n_theta=96, k_max=12000)


@threadpool_limits.wrap(limits=1, user_api="blas")
def scattering_lengths(potential: str = "B", grid: Grid | None = None) -> dict[str, float]:
    """Return a_np and a_t (fm), Eqs. (27), (49)–(51) at threshold, and solve residual."""
    if grid is None:
        grid = VACUUM_GRID
    if grid.j_max < 1:
        raise ValueError("vacuum scattering lengths require j_max >= 1")
    zeros = np.zeros((1, 1, 1))
    g = Ladder(np.zeros(1), zeros[..., 0], 0, potential, grid).solve(MASS, zeros, zeros)
    factor = pi / 2 * MASS * HBARC
    return {
        "a_np_fm": factor * g.waves["1S0"].item(),
        "a_t_fm": factor * g.waves["3S1"].item(),
        "linear_residual": g.residual,
        "min_reciprocal_gain": g.min_reciprocal_gain,
    }
