"""Angular traces, static particle spectrum and boost of Wang et al. (B1)-(B6)."""

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..dirac import _HELICITIES, _states
from ..model import MASS
from ..quadrature import Array
from .kernel import ls_matrix, radial


@lru_cache(maxsize=16)
def spin_trace(j: int) -> Array:
    """Return the dimensionless rank-one coefficient in (B4)-(B6) at cos(theta_q)=1."""
    # At the pole of the spherical harmonic only the longitudinal spin survives.
    # In (B5) opposite parity and spin 1/2 force rank 1 and m=0; rotate by cos(theta_q).
    u = ls_matrix(j)
    return (u * np.asarray(_HELICITIES)[:, 0]) @ u.T


@lru_cache(maxsize=16)
def wigner_trace(j: int) -> Array:
    """Independent literal (B5) using Wigner symbols, excluding the B1 prefactor."""
    from sympy import Rational
    from sympy.physics.wigner import wigner_3j, wigner_6j

    half = Rational(1, 2)
    states = _states(j)
    result = np.zeros((len(states), len(states)))
    for a, (lp, sp) in enumerate(states):
        for b, (ell, s) in enumerate(states):
            symbols = (
                wigner_3j(ell, lp, 1, 0, 0, 0)
                * wigner_3j(half, half, 1, -half, half, 0)
                * wigner_6j(1, sp, s, j, ell, lp)
                * wigner_6j(1, half, half, half, s, sp)
            )
            result[a, b] = (
                6
                * (-1) ** (j + ell + lp + s + sp)
                * sqrt((2 * s + 1) * (2 * sp + 1) * (2 * ell + 1) * (2 * lp + 1))
                * float(symbols)
            )
    return result


class Spectrum:
    """Continuous three-field interpolator, effective kinematics and Eq. (23), MeV."""

    def __init__(self, p: Array, fields: Array, linear: bool = False):
        self.kf = p[-1]
        self.p = p
        self.fields = fields
        if (
            fields.shape != (3, len(p))
            or p[0] != 0
            or np.any(np.diff(p) <= 0)
            or not np.isfinite(fields).all()
        ):
            raise ValueError("invalid momentum dependent fields")
        if np.any(MASS + fields[0] <= 0):
            raise ValueError("nonpositive Dirac mass")
        self.interp = None if linear else PchipInterpolator(p, fields, axis=1)

    def __call__(self, p: Array) -> tuple[Array, Array, Array, Array, Array]:
        """Return M*, p*, E*, E+ and E- (MeV) from (11)-(16)."""
        r = np.minimum(p, self.kf)
        us, u0, uv = (
            self.interp(r)
            if self.interp is not None
            else [np.interp(r, self.p, y) for y in self.fields]
        )
        m, ps = MASS + us, p + uv
        e = np.hypot(m, ps)
        return m, ps, e, u0 + e, u0 - e

    def radial(self, p: Array) -> Array:
        """Return dimensionless spinor products at the specified c.m. momenta (15)."""
        m, ps, *_ = self(p)
        return radial(m, ps)


def invert(sigma: Array, m: Array, pstar: Array) -> Array:
    """Extract U_S, U_0 and U_V in MeV from the three independent traces, Eq. (18)."""
    pp, mix, nn = sigma
    c = (pp + nn) / 2
    b = pstar / m
    a = np.hypot(1, b)
    return np.stack(((pp - nn) / 2, a * c - b * mix, a * mix - b * c))


def boost(p: Array, h: Array, mu: Array, ep: Array, eh: Array) -> tuple[Array, Array, Array]:
    """Return P, q in MeV and qhat dot phat, Eq. (B3); energy is always positive-branch."""
    px = h * np.sqrt(1 - mu**2) / 2
    pz = (p + h * mu) / 2
    half = (ep + eh) / 2
    bx, bz = px / half, pz / half
    b2 = bx * bx + bz * bz
    if np.any(b2 >= 1) or np.any(half <= 0):
        raise ArithmeticError("non-timelike total four-momentum in B3")
    gamma = 1 / np.sqrt(1 - b2)
    factor = gamma * (gamma / (gamma + 1) * bz * p - ep)
    qz = p + bz * factor
    q = np.hypot(bx * factor, qz)
    direction = np.divide(qz, q, out=np.zeros_like(q), where=q > 0)
    return np.hypot(px, pz), q, direction
