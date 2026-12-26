"""In-medium one-boson exchange in the normalization of Eqs. (73)–(88)."""

from collections.abc import Iterator
from math import pi, sqrt

import numpy as np
from numpy.polynomial.legendre import legvander

from .model import MASS, Channel, Grid, Meson, bonn
from .quadrature import Array, gauss


def angular_moments(p: Array, meson: Meson, grid: Grid) -> Array:
    """Compute I_J^(0) (MeV^-2), Eqs. (73)–(75), for all pairs on each radial grid."""
    # \(t = 1 - 2x^2\) resolves the forward peak at large, nearly equal momenta.
    x, w = gauss(grid.n_theta, 0, 1)
    polynomial = legvander(1 - 2 * x * x, grid.j_max + 2) * (4 * x * w)[:, None]
    a, b = np.triu_indices(p.shape[1])
    out = np.empty((grid.j_max + 3, *p.shape, p.shape[1]))
    # Bound temporary storage when refining the momentum and angular grids.
    for row, momenta in enumerate(p):
        left, right = momenta[a, None], momenta[b, None]
        transfer2 = (left - right) ** 2 + 4 * left * right * x * x
        m2, l2 = meson.mass**2, meson.cutoff**2
        form2 = ((l2 - m2) / (l2 + transfer2)) ** (2 * grid.exponent)
        moments = (form2 / (m2 + transfer2)) @ polynomial
        out[:, row, a, b] = moments.T
        out[:, row, b, a] = moments.T
    return out


def _integrals(moments: Array, j: int, tensor: bool) -> tuple[Array, ...]:
    # The recurrence for \(tP_J(t)\) gives all seven integrals in Eq. (75).
    def times_t(n: int) -> Array:
        return ((n + 1) * moments[n + 1] + n * moments[max(0, n - 1)]) / (2 * n + 1)

    i0 = moments[j]
    i1 = times_t(j)
    prev = moments[j - 1] if j else 0.0
    i2 = (j * i1 + prev) / (j + 1)
    i3 = sqrt(j / (j + 1)) * (i1 - prev)
    if not tensor:
        return i0, i1, i2, i3
    tprev = times_t(j - 1) if j else 0.0
    i4 = ((j + 1) * times_t(j + 1) + j * tprev) / (2 * j + 1)
    i5 = (j * i4 + tprev) / (j + 1)
    i6 = sqrt(j / (j + 1)) * (i4 - tprev)
    return i0, i1, i2, i3, i4, i5, i6


class Projection:
    """Cache mass-independent angular integrals for a batch of radial grids in MeV."""

    def __init__(self, p: Array, potential: str, grid: Grid) -> None:
        self.grid = grid
        self.p = p
        self.moments = {m: angular_moments(p, m, grid) for m in bonn(potential)}

    def blocks(self, mass: float) -> Iterator[tuple[Channel, Array]]:
        """Yield LSJ potentials (MeV^-2) in (batch,L',L,q',q) order, Eqs. (43)–(47)."""
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("effective mass must be positive")
        qp, q = self.p[:, :, None], self.p[:, None, :]
        ep, e = np.hypot(mass, qp), np.hypot(mass, q)
        for j in range(self.grid.j_max + 1):
            singlet = Channel(j, 0, (j,))
            uncoupled = Channel(j, 1, (j,))
            coupled = Channel(j, 1, (j - 1, j + 1) if j else (1,))
            # Singlet and coupled triplet have the same T, the uncoupled triplet the other T.
            helicity = np.zeros((6, len(self.p), self.p.shape[1], self.p.shape[1]))
            for meson, moments in self.moments.items():
                ints = _integrals(moments, j, bool(meson.tensor_ratio))
                term = _amplitudes(meson, ints, mass, qp, q, ep, e)
                for h, value in enumerate(term):
                    iso = uncoupled.isospin if h == 1 else singlet.isospin
                    factor = (4 * iso - 3) if meson.isovector else 1
                    helicity[h] += factor * value
            v0, v1, a, b, c, d = helicity
            yield singlet, v0[:, None, None]
            if j == 0:
                yield coupled, a[:, None, None]
                continue
            yield uncoupled, v1[:, None, None]
            # Eq. (45). The order of 55 and 66 matters for the off-shell matrix.
            r = sqrt(j * (j + 1))
            block = np.empty((len(self.p), 2, 2, *a.shape[-2:]))
            block[:, 0, 0] = j * a + (j + 1) * b + r * (c + d)
            block[:, 1, 1] = (j + 1) * a + j * b - r * (c + d)
            block[:, 0, 1] = r * (a - b) - j * c + (j + 1) * d
            block[:, 1, 0] = r * (a - b) + (j + 1) * c - j * d
            yield coupled, block / (2 * j + 1)


def _amplitudes(
    meson: Meson, ints: tuple[Array, ...], mass: float, qp: Array, q: Array, ep: Array, e: Array
) -> tuple[Array, ...]:
    """Six combinations 0, 1, 12, 34, 55, 66 of Eq. (39) before isospin factors."""
    i0, i1, i2, i3 = ints[:4]
    g = meson.coupling
    m2, xy, ee = mass**2, qp * q, ep * e
    if meson.name in ("pi", "eta"):
        # Eqs. (76)–(79). Convert g to f once with the vacuum nucleon mass.
        c = g / (2 * pi * MASS**2)
        delta = ep - e
        u = delta**2 / (4 * m2)
        f0 = ee - m2 + u * (ee + 3 * m2)
        f1 = xy * (u - 1)
        f2 = -delta * (delta**2 / 4 + ee) / mass
        return (
            c * (f0 * i0 + f1 * i1),
            -c * (f0 * i0 + f1 * i2),
            c * (f1 * i0 + f0 * i1),
            -c * (f1 * i0 + f0 * i2),
            c * f2 * i3,
            -c * f2 * i3,
        )
    if meson.name in ("sigma", "delta"):
        # Eqs. (80)–(82).
        c = g / (2 * pi * m2)
        f0, f1, f2 = -(ee + m2), xy, mass * (ep + e)
        return (
            c * (f0 * i0 + f1 * i1),
            c * (f0 * i0 + f1 * i2),
            c * (f1 * i0 + f0 * i1),
            c * (f1 * i0 + f0 * i2),
            c * f2 * i3,
            c * f2 * i3,
        )

    # Vector-vector, Eqs. (83)–(84).
    cv = g / (pi * m2)
    vv = (
        (2 * ee - m2) * i0,
        ee * i0 + xy * i2,
        2 * xy * i0 + m2 * i1,
        xy * i0 + ee * i2,
        -mass * e * i3,
        -mass * ep * i3,
    )
    if not meson.tensor_ratio:
        return tuple(cv * x for x in vv)

    # Tensor-tensor, Eq. (85), split across printed pages 20 and 21.
    i4, i5, i6 = ints[4:]
    a, b = qp * qp, q * q
    ab, y = a + b, a * b
    common = 4 * y + ab * (ee - m2)
    tt = (
        ab * (3 * ee + m2) * i0 + (ab - 2 * (3 * ee + m2)) * xy * i1 - 2 * y * i4,
        common * i0 + 2 * (ee + m2) * xy * i1 - (ab + 4 * ee) * xy * i2 - 2 * y * i5,
        (4 * m2 - 3 * ab) * xy * i0
        + (6 * y - ab * (ee + 3 * m2)) * i1
        + 2 * (ee + m2) * xy * i4,
        -(ab + 4 * ee) * xy * i0 - 2 * y * i1 + common * i2 + 2 * (ee + m2) * xy * i5,
        mass * ((ep * ab + e * (3 * a - b)) * i3 - 2 * (ep + e) * xy * i6),
        mass * ((e * ab + ep * (3 * b - a)) * i3 - 2 * (ep + e) * xy * i6),
    )
    # Vector-tensor, Eq. (87). Only the spinor mass changes in Eqs. (86), (88).
    vt = (
        mass * (ab * i0 - 2 * xy * i1),
        mass * (-ab * i0 + 2 * xy * i2),
        mass * (6 * xy * i0 - 3 * ab * i1),
        mass * (2 * xy * i0 - ab * i2),
        (ep * b + 3 * e * a) * i3,
        (e * a + 3 * ep * b) * i3,
    )
    ratio = meson.tensor_ratio / MASS
    return tuple(
        cv * (v + ratio * t / 2 + ratio**2 * u / 8) for v, t, u in zip(vv, vt, tt, strict=True)
    )
