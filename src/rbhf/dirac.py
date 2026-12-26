"""Two-mass positive-energy OBE projection with explicit static meson vertices.

The scalar, pseudovector and vector/tensor vertices use the same normalization
and vacuum tensor mass as Eqs. (61)--(88) of the project notation source.
Angular dependence is projected exactly onto Legendre polynomials before
contracting with the existing regulated meson integrals.
"""

from functools import lru_cache
from itertools import product
from math import factorial, pi, sqrt

import numexpr as ne
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from .model import MASS, Grid, bonn
from .potential import angular_moments
from .quadrature import Array

_HELICITIES = tuple(product((1, -1), repeat=2))
_RADIAL = tuple(product((0, 1), repeat=4))
_QPOWERS = {
    "scalar": ((0, 0),),
    "pv": ((2, 0), (1, 1), (0, 2)),
    "vector": ((0, 0),),
    "vt": ((1, 0), (0, 1)),
    "tt": ((2, 0), (1, 1), (0, 2)),
}


@lru_cache(maxsize=2048)
def _compiled(expression: str):
    return ne.NumExpr(expression)


def _cg(a: int, am: int, b: int, bm: int, j: int, m: int) -> float:
    if am + bm != m or abs(m) > j or not abs(a - b) <= j <= a + b:
        return 0.0
    f = factorial
    prefactor = sqrt(
        (2 * j + 1)
        * f(j + a - b)
        * f(j - a + b)
        * f(a + b - j)
        / f(a + b + j + 1)
        * f(j + m)
        * f(j - m)
        * f(a - am)
        * f(a + am)
        * f(b - bm)
        * f(b + bm)
    )
    total = 0.0
    for k in range(a + b + j + 2):
        terms = (k, a + b - j - k, a - am - k, b + bm - k, j - b + am + k, j - a - bm + k)
        if min(terms) >= 0:
            total += (-1) ** k / np.prod([f(x) for x in terms], dtype=float)
    return prefactor * total


def _wigner(j: int, mp: int, m: int, t: Array) -> Array:
    c, s = np.sqrt((1 + t) / 2), np.sqrt((1 - t) / 2)
    out = np.zeros_like(t)
    if max(abs(mp), abs(m)) > j:
        return out
    f = factorial
    prefactor = sqrt(f(j + m) * f(j - m) * f(j + mp) * f(j - mp))
    for k in range(2 * j + 1):
        terms = (j + m - k, k, mp - m + k, j - mp - k)
        if min(terms) >= 0:
            out += (
                (-1) ** (k - mp + m)
                * prefactor
                / np.prod([f(x) for x in terms], dtype=float)
                * c ** (2 * j + m - mp - 2 * k)
                * s ** (mp - m + 2 * k)
            )
    return out


def _states(j: int) -> tuple[tuple[int, int], ...]:
    return ((0, 0), (1, 1)) if j == 0 else ((j, 0), (j, 1), (j - 1, 1), (j + 1, 1))


def _transform(j: int) -> Array:
    out = np.zeros((len(_states(j)), 4))
    for row, (ell, spin) in enumerate(_states(j)):
        for col, (h1, h2) in enumerate(_HELICITIES):
            lam = (h1 - h2) // 2
            if abs(lam) > spin:
                continue
            if spin == 0:
                cs = h1 / sqrt(2)
            else:
                cs = 1.0 if abs(lam) == 1 else 1 / sqrt(2)
            phase = h2 * (-1 if j and ell == j + 1 else 1)
            out[row, col] = (
                sqrt((2 * ell + 1) / (2 * j + 1)) * _cg(ell, 0, spin, lam, j, lam) * cs * phase
            )
    return out


def _gammas() -> Array:
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    gamma = np.zeros((4, 4, 4), dtype=complex)
    gamma[0] = np.diag([1, 1, -1, -1])
    gamma[1:, :2, 2:] = sigma
    gamma[1:, 2:, :2] = -sigma
    return gamma


def _vertex_basis(t: Array) -> dict[str, Array]:
    """Return static Dirac vertex products before choosing the radial spinors."""
    c, s = np.sqrt((1 + t) / 2), np.sqrt((1 - t) / 2)
    spin_out = (
        np.array([[c, s], [-s, c]]).transpose(2, 0, 1),
        np.array([[-s, c], [-c, -s]]).transpose(2, 0, 1),
    )
    spin_in = (np.eye(2), np.array([[0, 1], [-1, 0]]))
    gamma = _gammas()
    gamma5 = np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]])
    # Momentum-transfer sources are coefficients of incoming q and outgoing q'.
    transfers = np.zeros((2, len(t), 4))
    transfers[0, :, 3] = 1.0
    transfers[1, :, 1] = -np.sqrt(1 - t * t)
    transfers[1, :, 3] = -t
    pv = np.einsum("ab,ltm,mbc->ltac", gamma5, transfers, gamma)
    commutator = np.array([[-0.5 * (a @ b - b @ a) for b in gamma] for a in gamma])
    tensor = np.einsum("mnab,ltn->ltmab", commutator, transfers)

    def blocks(vertices: Array, particle: int, final: int, initial: int) -> Array:
        result = np.empty((*vertices.shape[:-2], 2, 2), dtype=complex)
        matrix = np.einsum("ab,...bc->...ac", gamma[0], vertices)
        for a, b in product((0, 1), repeat=2):
            result[..., a, b] = (
                np.einsum(
                    "ti,...tij,j->...t",
                    spin_out[particle][:, final],
                    matrix[..., 2 * a : 2 * a + 2, 2 * b : 2 * b + 2],
                    spin_in[particle][initial],
                )
                * ((1, -1)[final] ** a)
                * ((1, -1)[initial] ** b)
            )
        return result

    raw = {kind: np.zeros((len(t), 16, len(powers), 4, 4)) for kind, powers in _QPOWERS.items()}
    metric = np.array([1, -1, -1, -1])
    scalar_vertices = np.broadcast_to(np.eye(4), (len(t), 4, 4))
    vector_vertices = np.broadcast_to(gamma[:, None], (4, len(t), 4, 4))
    for final, initial in product(range(4), repeat=2):
        f1, f2 = (0 if h == 1 else 1 for h in _HELICITIES[final])
        i1, i2 = (0 if h == 1 else 1 for h in _HELICITIES[initial])
        sc1, sc2 = (blocks(scalar_vertices, z, f, i) for z, f, i in ((0, f1, i1), (1, f2, i2)))
        ve1, ve2 = (blocks(vector_vertices, z, f, i) for z, f, i in ((0, f1, i1), (1, f2, i2)))
        pv1, pv2 = (blocks(pv, z, f, i) for z, f, i in ((0, f1, i1), (1, f2, i2)))
        te1, te2 = (
            blocks(tensor.transpose(0, 2, 1, 3, 4), z, f, i)
            for z, f, i in ((0, f1, i1), (1, f2, i2))
        )
        for r, (a, b, d, e) in enumerate(_RADIAL):
            raw["scalar"][:, r, 0, final, initial] = (-sc1[:, a, b] * sc2[:, d, e]).real
            raw["vector"][:, r, 0, final, initial] = np.einsum(
                "m,mt,mt->t", metric, ve1[..., a, b], ve2[..., d, e]
            ).real
            for left, right in product(range(2), repeat=2):
                power = left + right
                raw["pv"][:, r, power, final, initial] -= (
                    pv1[left, :, a, b] * pv2[right, :, d, e]
                ).real
                raw["tt"][:, r, power, final, initial] -= np.einsum(
                    "m,mt,mt->t", metric, te1[left, ..., a, b], te2[right, ..., d, e]
                ).real
            for k in range(2):
                raw["vt"][:, r, k, final, initial] = (
                    np.einsum("m,mt,mt->t", metric, te1[k, ..., a, b], ve2[..., d, e]).real
                    - np.einsum("m,mt,mt->t", metric, ve1[..., a, b], te2[k, ..., d, e]).real
                )
    return raw


@lru_cache(maxsize=16)
def _angular_basis(j_max: int) -> dict:
    # Products of helicity overlaps and integer-J rotations are polynomials.
    # Three additional Legendre degrees cover both momentum-dependent vertices.
    degree = j_max + 2
    t, _ = leggauss(degree + 1)
    inverse = np.linalg.inv(legvander(t, degree))
    raw = _vertex_basis(t)
    result = {}
    for j in range(j_max + 1):
        transform = _transform(j)
        rotation = np.empty((len(t), 4, 4))
        for final, initial in product(range(4), repeat=2):
            mp, m = ((h1 - h2) // 2 for h1, h2 in (_HELICITIES[final], _HELICITIES[initial]))
            rotation[:, final, initial] = _wigner(j, m, mp, t)
        for kind, values in raw.items():
            projected = np.einsum(
                "af,tfh,trkfh,bh->trkab", transform, rotation, values, transform, optimize=True
            )
            coefficients = np.einsum("lt,trkab->rklab", inverse, projected)
            coefficients[abs(coefficients) < 2e-11] = 0
            result[j, kind] = coefficients
    return result


class MixedProjection:
    """Regulated OBE blocks (MeV^-2) for an antisymmetric neutron-proton pair."""

    def __init__(self, p: Array, potential: str, grid: Grid) -> None:
        self.p = p
        self.grid = grid
        self.moments = {meson: angular_moments(p, meson, grid) for meson in bonn(potential)}
        self.angular = _angular_basis(grid.j_max)
        self.expressions = {}
        for (j, kind), coefficients in self.angular.items():
            for a, b in product(range(len(_states(j))), repeat=2):
                terms = []
                for r, powers in enumerate(_RADIAL):
                    radial = "".join(f"*r{i}" for i, power in enumerate(powers) if power)
                    for k, (pq, pqp) in enumerate(_QPOWERS[kind]):
                        angular = [
                            f"({x:.15g})*m{ell}"
                            for ell, x in enumerate(coefficients[r, k, :, a, b])
                            if x
                        ]
                        if angular:
                            momentum = ("*q" * pq) + ("*qp" * pqp)
                            terms.append("(" + "+".join(angular) + ")" + radial + momentum)
                if terms:
                    self.expressions[j, kind, a, b] = "norm*(" + "+".join(terms) + ")"

    def _radial(self, masses: tuple[float, ...]) -> dict[str, Array]:
        qp, q = self.p[:, :, None], self.p[:, None, :]
        norms = [
            np.sqrt((np.hypot(m, p) + m) / (2 * m))
            for m, p in zip(masses, (qp, q, qp, q), strict=True)
        ]
        ratios = [p / (np.hypot(m, p) + m) for m, p in zip(masses, (qp, q, qp, q), strict=True)]
        norm = norms[0] * norms[1] * norms[2] * norms[3]
        return {"norm": norm, "q": q, "qp": qp, **{f"r{i}": x for i, x in enumerate(ratios)}}

    def _block(self, j: int, kind: str, moments: Array, radial: dict[str, Array]) -> Array:
        n = len(_states(j))
        out = np.zeros((len(self.p), n, n, self.p.shape[1], self.p.shape[1]))
        variables = radial.copy()
        variables.update({f"m{i}": x for i, x in enumerate(moments)})
        for a, b in product(range(n), repeat=2):
            expression = self.expressions.get((j, kind, a, b))
            if expression:
                kernel = _compiled(expression)
                out[:, a, b] = kernel(*[variables[name] for name in kernel.input_names])
        return out

    def blocks(self, neutron_mass: float, proton_mass: float):
        """Yield (J, LS states, potential) using both masses explicitly, in MeV."""
        if (
            min(neutron_mass, proton_mass) <= 0
            or not np.isfinite([neutron_mass, proton_mass]).all()
        ):
            raise ValueError("effective masses must be finite and positive")
        direct = self._radial((neutron_mass, neutron_mass, proton_mass, proton_mass))
        exchange = self._radial((proton_mass, neutron_mass, neutron_mass, proton_mass))
        for j in range(self.grid.j_max + 1):
            states = _states(j)
            eta = np.array([(-1) ** (ell + spin) for ell, spin in states])
            n = len(states)
            total = np.zeros((len(self.p), n, n, self.p.shape[1], self.p.shape[1]))
            for meson, moments in self.moments.items():
                if meson.name in ("pi", "eta"):
                    kinds = (("pv", 1 / (4 * MASS**2)),)
                elif meson.name in ("sigma", "delta"):
                    kinds = (("scalar", 1.0),)
                else:
                    ratio = meson.tensor_ratio / (2 * MASS)
                    kinds = (("vector", 1.0), ("vt", ratio), ("tt", ratio**2))
                for kind, factor in kinds:
                    if factor == 0:
                        continue
                    value = self._block(j, kind, moments, direct)
                    if meson.isovector:
                        changed = self._block(j, kind, moments, exchange)
                        value = -value + 2 * eta[None, :, None, None, None] * changed
                    total += meson.coupling / pi * factor * value
            # Opposite parity LS sectors cannot mix.
            for a, (ell, _) in enumerate(states):
                for b, (other, _) in enumerate(states):
                    if (ell - other) % 2:
                        total[:, a, b] = 0
            yield j, states, total
