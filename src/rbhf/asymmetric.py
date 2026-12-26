"""Positive-energy two-species DBHF with independent neutron and proton fields.

All internal momenta and fields are in MeV. Input density is in fm^-3.
Vector fields are eliminated algebraically from the two-point fit; both scalar
field equations are solved together. This is equivalent to four field matching
conditions because each constant vector sum cancels in the pair propagator.
"""

from dataclasses import dataclass
from math import fsum, pi

import numexpr as ne
import numpy as np
from threadpoolctl import threadpool_limits

from .dirac import MixedProjection
from .matter import Pairs, kinetic_energy
from .model import HBARC, MASS, Grid
from .potential import Projection
from .quadrature import Array, gauss, particles
from .solver import Settings
from .thompson import GMatrix, solve_block


def pauli_pair(k: Array, s: Array, first: float, second: float) -> tuple[Array, Array]:
    """Return Q and the conditional mean cos(angle), dimensionless."""
    k, s = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(s, dtype=float))
    cross = 2 * k * s
    base = k * k + s * s
    low = np.divide(first**2 - base, cross, out=np.full_like(base, -1), where=cross > 0)
    high = np.divide(base - second**2, cross, out=np.full_like(base, 1), where=cross > 0)
    low, high = np.maximum(-1, low), np.minimum(1, high)
    projector = np.maximum(0, high - low) / 2
    projector = np.where(cross > 0, projector, (base > max(first, second) ** 2).astype(float))
    mean = np.where((cross > 0) & (projector > 0), (high + low) / 2, 0.0)
    return projector, mean


def particle_pairs(s: Array, first: float, second: float, grid: Grid) -> tuple[Array, Array]:
    """Return particle k and dk (MeV), split at unequal-sphere Pauli boundaries."""
    if first == second:
        return particles(s, first, grid)
    maximum = max(first, second)
    start = np.maximum.reduce(
        (
            np.zeros_like(s),
            maximum - s,
            np.sqrt(np.maximum((first**2 + second**2) / 2 - s * s, 0)),
        )
    )
    full = maximum + s
    edges = np.sort(
        np.clip(
            np.array([abs(first - s), abs(second - s), first + s, second + s]), start, full
        ),
        axis=0,
    )
    edges = np.vstack((start, edges, full))
    nodes, weights = [], []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        if np.max(right - left) > 1e-10:
            k, w = gauss(grid.n_k, left, right)
            nodes.append(k)
            weights.append(w)
    split = max(1000.0, 2.5 * maximum)
    if np.max(full) >= split or grid.k_max <= split:
        raise ValueError("increase k_max or radial split for these Fermi momenta")
    k, w = gauss(grid.n_k, full, split)
    nodes.append(k)
    weights.append(w)
    boundary = grid.k_max if grid.tail_split is None else grid.tail_split
    if boundary <= split:
        raise ValueError("tail_split must exceed the start of the logarithmic tail")
    logk, w = gauss(
        grid.n_tail - grid.n_tail_upper, np.full_like(s, np.log(split)), np.log(boundary)
    )
    nodes.append(np.exp(logk))
    weights.append(w * np.exp(logk))
    if grid.tail_split is not None:
        logk, w = gauss(
            grid.n_tail_upper, np.full_like(s, np.log(boundary)), np.log(grid.k_max)
        )
        nodes.append(np.exp(logk))
        weights.append(w * np.exp(logk))
    return np.hstack(nodes), np.hstack(weights)


def single_pairs(p: float, partner: float, grid: Grid) -> Pairs:
    """Return Eq. (98) geometry for p unrestricted by the partner Fermi surface."""
    if p < 0 or partner <= 0:
        raise ValueError("require p >= 0 and positive partner Fermi momentum")
    if p == 0:
        s, ws = gauss(grid.n_s, 0, partner / 2)
        q = s[:, None]
        return Pairs(
            s,
            q,
            np.zeros_like(q[..., None]),
            4 * q[..., None] ** 2,
            (4 * ws * s * s)[:, None, None],
        )
    split = abs(partner - p) / 2
    s, ws = gauss(grid.n_s, split, (partner + p) / 2)
    if partner > p:
        extra, weights = gauss(grid.n_s, 0, split)
        s, ws = np.r_[extra, s], np.r_[weights, ws]
    low = np.clip((p * p + 4 * s * s - partner * partner) / (4 * s * p), -1, 1)
    t, wt = gauss(grid.n_q, low, 1.0)
    cross = 2 * s[:, None] * p * t
    q = np.sqrt(np.maximum(p * p + s[:, None] ** 2 - cross, 0))
    h2 = np.maximum(p * p + 4 * s[:, None] ** 2 - 2 * cross, 0)
    weight = 2 * (ws * s * s)[:, None] * wt
    return Pairs(s, q, np.full_like(h2[..., None], p * p), h2[..., None], weight[..., None])


def occupied_pairs(first: float, second: float, total_cubes: float, grid: Grid) -> Pairs:
    """Return two-sphere hole geometry, including total-density normalization."""
    small, large = sorted((first, second))
    end = (first + second) / 2
    boundaries = sorted(
        set(
            [
                0.0,
                end,
                min(end, small),
                min(end, (large - small) / 2),
                min(end, (large * large - small * small) / (4 * small)),
            ]
        )
    )
    batches = [
        gauss(grid.n_s, lo, hi)
        for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True)
        if hi - lo > 1e-12
    ]
    s = np.concatenate([x for x, _ in batches])
    ws = np.concatenate([w for _, w in batches])
    low = np.maximum(0, s - small)
    high = np.minimum(
        s + small, np.sqrt(np.maximum((first * first + second * second) / 2 - s * s, 0))
    )
    middle = np.sort(np.clip(np.array([abs(first - s), abs(second - s)]), low, high), axis=0)
    edges = np.vstack((low, middle, high))
    rules = [
        gauss(grid.n_q, lo, hi)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        if np.max(hi - lo) > 1e-10
    ]
    q = np.hstack([x for x, _ in rules])
    wq = np.hstack([w for _, w in rules])
    base = s[:, None] ** 2 + q * q
    cross = 2 * s[:, None] * q
    lower = np.maximum(-1, (base - second * second) / cross)
    upper = np.minimum(1, (first * first - base) / cross)
    upper = np.maximum(lower, upper)
    middle = (lower + upper) / 2
    left, wl = gauss(grid.n_t, lower, middle)
    right, wr = gauss(grid.n_t, middle, upper)
    t, wt = np.concatenate((left, right), axis=-1), np.concatenate((wl, wr), axis=-1)
    weight = 6 / total_cubes * (ws * s * s)[:, None] * wq * q * q
    return Pairs(
        s,
        q,
        base[..., None] + cross[..., None] * t,
        base[..., None] - cross[..., None] * t,
        weight[..., None] * wt,
    )


class PairIntegral:
    """Cache phase space and regulated potentials for one species-pair trace."""

    def __init__(
        self,
        pairs: Pairs,
        first: float,
        second: float,
        potential: str,
        grid: Grid,
        identical: bool,
    ) -> None:
        self.pairs = pairs
        self.first, self.second = first, second
        self.identical = identical
        k, w = particle_pairs(pairs.s, first, second, grid)
        projector, mean = pauli_pair(k, pairs.s[:, None], first, second)
        base = k * k + pairs.s[:, None] ** 2
        cross = 2 * k * pairs.s[:, None] * mean
        self.mid_first, self.mid_second = base + cross, base - cross
        self.measure = w * k * k * projector
        momenta = np.hstack((k, pairs.q))
        self.projection = (
            Projection(momenta, potential, grid)
            if identical
            else MixedProjection(momenta, potential, grid)
        )

    def evaluate(
        self, first_mass: float, second_mass: float, angle_average_start: bool = False
    ) -> GMatrix:
        """Return magnetic-weighted wave trace in MeV and ladder diagnostics."""
        pairs = self.pairs
        e1 = np.sqrt(first_mass**2 + self.mid_first)[:, None, None, :]
        e2 = np.sqrt(second_mass**2 + self.mid_second)[:, None, None, :]
        p2, h2 = pairs.p2, pairs.h2
        if angle_average_start:
            # Average over the ACTUAL allowed occupied-angle interval, not zero.
            active = pairs.weights.sum(axis=-1, keepdims=True)
            p2 = np.divide(
                (pairs.weights * p2).sum(axis=-1, keepdims=True),
                active,
                out=np.zeros_like(active),
                where=active > 0,
            )
            h2 = np.divide(
                (pairs.weights * h2).sum(axis=-1, keepdims=True),
                active,
                out=np.zeros_like(active),
                where=active > 0,
            )
        d1 = (p2[..., None] - self.mid_first[:, None, None, :]) / (
            np.sqrt(first_mass**2 + p2[..., None]) + e1
        )
        d2 = (h2[..., None] - self.mid_second[:, None, None, :]) / (
            np.sqrt(second_mass**2 + h2[..., None]) + e2
        )
        denom = d1 + d2
        active = self.measure[:, None, None, :] > 0
        if np.any((denom >= 0) & active):
            raise ArithmeticError("nonnegative occupied-pair denominator")
        numerator = self.measure[:, None, None, :] * first_mass * second_mass / (e1 * e2)
        d = np.divide(numerator, denom, out=np.zeros_like(denom), where=active)
        normalization = (
            first_mass
            * second_mass
            / np.sqrt((first_mass**2 + pairs.p2) * (second_mass**2 + pairs.h2))
        )
        weight = pairs.weights * normalization
        waves, residual, gain = {}, 0.0, 1.0
        if self.identical:
            blocks = (
                (c.j, tuple(zip(c.orbitals, [c.spin] * len(c.orbitals), strict=True)), v)
                for c, v in self.projection.blocks(first_mass)
                if c.isospin == 1
            )
        else:
            blocks = self.projection.blocks(first_mass, second_mass)
        for j, states, potential in blocks:
            sectors = [
                [i for i, (ell, _) in enumerate(states) if ell % 2 == parity]
                for parity in (0, 1)
            ]
            for indices in sectors:
                if not indices:
                    continue
                value, error, indicator = solve_block(potential[:, indices][:, :, indices], d)
                residual, gain = max(residual, error), min(gain, indicator)
                for idx, state_index in enumerate(indices):
                    ell, spin = states[state_index]
                    label = f"{2 * spin + 1}{'SPDFGHIKLMNOQR'[ell]}{j}"
                    waves[label] = float((2 * j + 1) * np.sum(weight * value[..., idx]))
        return GMatrix(waves, residual, gain)


@dataclass(frozen=True)
class AsymmetricResult:
    """One self-consistent composition; energies/fields MeV, density fm^-3."""

    density_fm3: float
    delta: float
    potential: str
    kf_neutron_fm_inv: float
    kf_proton_fm_inv: float
    neutron_mass_mev: float
    proton_mass_mev: float
    neutron_scalar_mev: float
    proton_scalar_mev: float
    neutron_vector_mev: float
    proton_vector_mev: float
    kinetic_mev: float
    potential_mev: float
    energy_mev: float
    field_residual_mev: float
    linear_residual: float
    min_reciprocal_gain: float
    pair_waves_mev: dict
    history: list[dict]
    grid: Grid
    settings: Settings


class AsymmetricConvergenceError(RuntimeError):
    """A composition failed to converge; history remains available."""

    def __init__(self, history: list[dict]) -> None:
        self.history = history
        super().__init__(f"asymmetric fields failed after {len(history)} evaluations")


_DEFAULT_GRID = Grid()
_DEFAULT_SETTINGS = Settings(tolerance=1e-8, max_iterations=40)


@threadpool_limits.wrap(limits=1, user_api="blas")
def solve_asymmetric(
    density: float,
    delta: float,
    potential: str = "B",
    grid: Grid = _DEFAULT_GRID,
    settings: Settings = _DEFAULT_SETTINGS,
    initial_masses: tuple[float, float] | None = None,
    initial_inverse: Array | None = None,
) -> AsymmetricResult:
    """Solve fixed total density (fm^-3), |delta|<1, returning MeV energies."""
    if not np.isfinite([density, delta]).all() or density <= 0 or abs(delta) >= 1:
        raise ValueError("require positive finite density and finite |delta| < 1")
    old_threads = ne.set_num_threads(1)
    try:
        return _solve(
            density, delta, potential, grid, settings, initial_masses, initial_inverse
        )
    finally:
        ne.set_num_threads(old_threads)


def _solve(density, delta, potential, grid, settings, initial_masses, initial_inverse):
    fermi = HBARC * np.cbrt(3 * pi * pi * density / 2 * np.array([1 + delta, 1 - delta]))
    fits = []
    for species in range(2):
        integrals = []
        for fraction in (settings.fit_low, settings.fit_high):
            p = fraction * fermi[species]
            integrals.append(
                [
                    PairIntegral(
                        single_pairs(p, fermi[partner], grid),
                        fermi[species],
                        fermi[partner],
                        potential,
                        grid,
                        species == partner,
                    )
                    for partner in range(2)
                ]
            )
        fits.append(integrals)
    masses = np.array(
        initial_masses
        if initial_masses is not None
        else [settings.initial_mass_ratio * MASS] * 2,
        dtype=float,
    )
    if not np.isfinite(masses).all() or np.any((masses <= 0) | (masses > MASS)):
        raise ValueError("initial effective masses must lie in (0, M]")
    inverse = (
        -0.5 * np.eye(2) if initial_inverse is None else np.asarray(initial_inverse).copy()
    )
    if inverse.shape != (2, 2) or not np.isfinite(inverse).all():
        raise ValueError("initial inverse Jacobian must be a finite 2 by 2 matrix")
    history = []
    previous = None
    worst, gain = 0.0, 1.0
    for _ in range(settings.max_iterations):
        potentials = np.empty((2, 2))
        for species in range(2):
            for point in range(2):
                value = 0.0
                for partner in range(2):
                    result = fits[species][point][partner].evaluate(
                        masses[species], masses[partner], settings.angle_average_start
                    )
                    value += (2 if species == partner else 1) * fsum(result.waves.values())
                    worst, gain = (
                        max(worst, result.residual),
                        min(gain, result.min_reciprocal_gain),
                    )
                potentials[species, point] = value
        p1, p2 = settings.fit_low * fermi, settings.fit_high * fermi
        e1, e2 = np.hypot(masses, p1), np.hypot(masses, p2)
        difference = masses * (p2 * p2 - p1 * p1) / (e1 * e2 * (e1 + e2))
        residual = (potentials[:, 0] - potentials[:, 1]) / difference - (masses - MASS)
        vectors = potentials[:, 0] - masses / e1 * (masses - MASS)
        history.append(
            dict(
                masses_mev=masses.tolist(),
                potentials_mev=potentials.tolist(),
                residuals_mev=residual.tolist(),
                vectors_mev=vectors.tolist(),
                linear_residual=worst,
                min_reciprocal_gain=gain,
            )
        )
        if not np.isfinite(residual).all():
            raise AsymmetricConvergenceError(history)
        if max(abs(residual)) < settings.tolerance:
            break
        if previous is not None:
            step, change = masses - previous[0], residual - previous[1]
            mapped = inverse @ change
            denom = step @ mapped
            if abs(denom) > 1e-14:
                inverse += np.outer(step - mapped, step @ inverse) / denom
        update = -inverse @ residual
        if not np.isfinite(update).all() or max(abs(update)) > 100:
            update = np.clip(residual / 2, -60, 60)
            inverse = -0.5 * np.eye(2)
        previous = masses.copy(), residual.copy()
        scale = 1.0
        while np.any(
            (masses + scale * update <= 0.05 * MASS) | (masses + scale * update > MASS)
        ):
            scale *= 0.5
            if scale < 1e-8:
                raise AsymmetricConvergenceError(history)
        masses += scale * update
    else:
        raise AsymmetricConvergenceError(history)
    pair_waves = {}
    for first, second, label in ((0, 0, "nn"), (1, 1, "pp"), (0, 1, "np")):
        pairs = occupied_pairs(fermi[first], fermi[second], float(np.sum(fermi**3)), grid)
        integral = PairIntegral(
            pairs, fermi[first], fermi[second], potential, grid, first == second
        )
        result = integral.evaluate(masses[first], masses[second], settings.angle_average_start)
        pair_waves[label] = result.waves
        worst, gain = max(worst, result.residual), min(gain, result.min_reciprocal_gain)
    interaction = fsum(v for waves in pair_waves.values() for v in waves.values())
    kinetic = fsum(
        (1 + (1 if i == 0 else -1) * delta) / 2 * kinetic_energy(fermi[i], masses[i])
        for i in range(2)
    )
    return AsymmetricResult(
        density,
        delta,
        potential,
        fermi[0] / HBARC,
        fermi[1] / HBARC,
        masses[0],
        masses[1],
        masses[0] - MASS,
        masses[1] - MASS,
        vectors[0],
        vectors[1],
        kinetic,
        interaction,
        kinetic + interaction,
        float(max(abs(residual))),
        worst,
        gain,
        pair_waves,
        history,
        grid,
        settings,
    )
