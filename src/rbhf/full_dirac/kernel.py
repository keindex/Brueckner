"""Bonn helicity and LSJ matrix elements, Wang et al. (1), (7), (8), (15), (A1)-(A3)."""

from functools import lru_cache
from itertools import product
from math import pi
from typing import NamedTuple

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.sparse import csr_matrix
from scipy.special import roots_legendre

from ..dirac import _HELICITIES, _QPOWERS, _RADIAL, _states, _transform, _vertex_basis, _wigner
from ..model import MASS, bonn
from ..quadrature import Array

# V and G are stored with the Fourier factor included, as in the legacy code.
FOURIER = (2 * pi) ** 3
SIGNS = ("++++", "-+++", "-+-+", "-++-")


class Entry(NamedTuple):
    """One LSJ matrix element, outgoing indices first, without antisymmetrization."""

    signs: str
    j: int
    t: int
    out: int
    inc: int


def ls_matrix(j: int) -> Array:
    """Return the dimensionless helicity to LSJ transformation in (B6)."""
    return spin_basis(j) * np.array(_HELICITIES)[:, 1]


def spin_basis(j: int) -> Array:
    """Map the legacy second-particle helicity phases to canonical LS states."""
    phase = [-1 if j and ell == j + 1 else 1 for ell, _ in _states(j)]
    return _transform(j) * np.asarray(phase)[:, None]


def exchange(j: int, t: int) -> Array:
    """Return P12 eigenvalues in LSJT, with the ket energy labels swapped separately."""
    return np.array([(-1) ** (ell + spin + t) for ell, spin in _states(j)])


def spinor(momentum: float, mass: float, spin: Array, negative: bool = False) -> Array:
    """Return the dimensionless u or v in (15) for signed helicity momentum in MeV."""
    if mass <= 0 or not np.isfinite([mass, momentum]).all():
        raise ValueError("invalid effective mass or momentum")
    total = np.hypot(mass, momentum) + mass
    parts = np.array([1.0, momentum / total])
    return np.kron(parts[::-1] if negative else parts, spin) * np.sqrt(total / (2 * mass))


def radial(mass: Array, pstar: Array) -> Array:
    """Return normalized products of two radial components of (15), dimensionless."""
    if np.any(mass <= 0) or not np.isfinite(mass).all() or not np.isfinite(pstar).all():
        raise ValueError("invalid effective mass or momentum")
    total = np.hypot(mass, pstar) + mass
    return np.stack((total, pstar, pstar**2 / total)) / (2 * mass)


def entries(j_max: int, signs: tuple[str, ...] = SIGNS) -> tuple[Entry, ...]:
    """List parity-allowed LSJ entries for both isospins in Appendix A."""
    result = []
    for j in range(j_max + 1):
        states = _states(j)
        for label, t, a, b in product(signs, range(2), range(len(states)), range(len(states))):
            if (states[a][0] + states[b][0] + label.count("-")) % 2 == 0:
                result.append(Entry(label, j, t, a, b))
    return tuple(result)


@lru_cache(maxsize=6)
def _coefficients(j_max: int) -> dict:
    # Negative energy swaps the upper/lower radial functions and contributes a
    # helicity sign per swapped leg. The static vertex itself is unchanged.
    degree = j_max + 2
    z, weights = roots_legendre(degree + 1)
    project = legvander(z, degree).T * weights * (np.arange(degree + 1)[:, None] + 0.5)
    raw = np.concatenate(list(_vertex_basis(z).values()), axis=2)
    h = np.array(_HELICITIES)
    delta = (h[:, 0] - h[:, 1]) // 2
    result = {}
    for j in range(j_max + 1):
        rot = np.stack([_wigner(j, int(m), int(mp), z) for mp in delta for m in delta], axis=-1)
        base = raw * rot.reshape(-1, 1, 1, 4, 4)
        u = spin_basis(j)
        for label in SIGNS:
            flip = np.array([c == "-" for c in label])
            left = u * np.prod(h[:, flip[:2]], axis=1)
            right = u * np.prod(h[:, flip[2:]], axis=1)
            # Component order in _vertex_basis: out1, in1, out2, in2.
            powers = np.array(_RADIAL) ^ flip[[0, 2, 1, 3]]
            collapse = np.eye(9)[
                3 * (powers[:, 0] + powers[:, 2]) + powers[:, 1] + powers[:, 3]
            ]
            values = np.einsum(
                "lt,trkfh,rs,af,bh->abskl", project, base, collapse, left, right, optimize=True
            )
            values[np.abs(values) < 2e-11] = 0
            result[label, j] = values.reshape(len(u), len(u), 9, -1)
    return result


def _moments(
    qp: Array, q: Array, potential: str, j_max: int, angles: int, forward: bool
) -> Array:
    z, w = roots_legendre(angles)
    if forward:
        x = (z + 1) / 2
        z, w = 1 - 2 * x * x, 2 * x * w
    poly = legvander(z, j_max + 2) * w[:, None]
    transfer = (qp - q)[:, None] ** 2 + (2 * qp * q)[:, None] * (1 - z)
    # The two rows refer to T=0 and T=1, not neutron/proton charge states.
    moments = np.zeros((2, sum(map(len, _QPOWERS.values())), j_max + 3, len(q)))
    for meson in bonn(potential):
        cutoff2, m2 = meson.cutoff**2, meson.mass**2
        prop = (((cutoff2 - m2) / (cutoff2 + transfer)) ** 2 / (m2 + transfer) @ poly).T
        iso = np.array([-3.0, 1.0]) if meson.isovector else np.ones(2)
        strength = prop[None] * (iso * meson.coupling / pi)[:, None, None]
        if meson.name in ("pi", "eta"):
            factors = {"pv": 1 / (4 * MASS**2)}
        elif meson.name in ("sigma", "delta"):
            factors = {"scalar": 1.0}
        else:
            ratio = meson.tensor_ratio / (2 * MASS)
            factors = {"vector": 1.0, "vt": ratio, "tt": ratio**2}
        index = 0
        for kind, powers in _QPOWERS.items():
            for i, o in powers:
                if factors.get(kind):
                    moments[:, index] += strength * (factors[kind] * q**i * qp**o)
                index += 1
    return moments.reshape(2, -1, len(q))


class BareKernel:
    """Cache the field-independent part of V/(2 pi)^3 (MeV^-2), Eqs. (7)-(8)."""

    def __init__(
        self,
        qp: Array,
        q: Array,
        potential: str,
        labels: tuple[Entry, ...],
        angles: int,
        *,
        forward: bool = False,
    ):
        qp, q = np.broadcast_arrays(np.asarray(qp, float), np.asarray(q, float))
        if not labels or angles < 1 or not np.all(np.isfinite(q + qp) & (q >= 0) & (qp >= 0)):
            raise ValueError("invalid partial waves, angles or radial grid")
        self.shape = q.shape
        self.labels = labels
        j_max = max(x.j for x in labels)
        coefficients = _coefficients(j_max)
        moments = _moments(qp.ravel(), q.ravel(), potential, j_max, angles, forward)
        self.data = np.empty((len(labels), 9, q.size))
        for t in (0, 1):
            ix = [i for i, key in enumerate(labels) if key.t == t]
            if not ix:
                continue
            mat = np.vstack(
                [
                    coefficients[key.signs, key.j][key.out, key.inc]
                    for key in (labels[i] for i in ix)
                ]
            )
            self.data[ix] = (csr_matrix(mat) @ moments[t]).reshape(len(ix), 9, -1)

    def contract(self, left: Array, right: Array) -> dict[Entry, Array]:
        """Contract (15) at q' and q, returning the requested V blocks (MeV^-2)."""
        products = (left[:, None] * right[None, :]).reshape(9, -1)
        result = np.einsum("ark,rk->ak", self.data, products).reshape(
            (len(self.labels), *self.shape)
        )
        return dict(zip(self.labels, result, strict=True))


def matrix(blocks: dict[Entry, Array], label: str, j: int, t: int) -> Array:
    """Assemble unfiltered LSJ rows and columns of Eq. (8) in MeV^-2."""
    n = len(_states(j))
    sample = next(iter(blocks.values()))
    mat = np.zeros((n, n, *sample.shape))
    for a, b in product(range(n), repeat=2):
        key = Entry(label, j, t, a, b)
        if key in blocks:
            mat[a, b] = blocks[key]
    return mat
