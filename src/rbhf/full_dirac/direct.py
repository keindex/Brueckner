"""Independent direct spinor contractions for validating the cached Wang (8) projection."""

from itertools import product
from math import pi

import numpy as np
from scipy.special import roots_legendre

from ..dirac import _HELICITIES, _gammas, _wigner
from ..model import MASS, bonn
from ..quadrature import Array
from .kernel import ls_matrix, spinor


def spinor_projection(
    label: str,
    j: int,
    t: int,
    qp: float,
    q: float,
    mp: float,
    m: float,
    potential: str,
    angles: int = 24,
) -> Array:
    """Project explicit four-spinors at constant masses (MeV), returning V/(2 pi)^3."""
    z, w = roots_legendre(angles)
    c, s = np.sqrt((1 + z) / 2), np.sqrt((1 - z) / 2)
    rot = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    g = _gammas()
    g5 = 1j * g[0] @ g[1] @ g[2] @ g[3]
    metric = np.array([1, -1, -1, -1])
    transfer = np.stack(
        [np.zeros_like(z), -qp * np.sqrt(1 - z * z), np.zeros_like(z), q - qp * z], axis=1
    )
    slash = np.einsum("tm,mij->tij", transfer, g)
    tensor = -0.5 * (g[:, None] @ slash[None] - slash[None] @ g[:, None])
    d2 = np.sum(transfer**2, axis=1)
    result = np.zeros((4, 4))
    for a, b in product(range(4), repeat=2):
        out, inc = _HELICITIES[a], _HELICITIES[b]
        vertices = []
        for i in (0, 1):
            basis = np.eye(2) if i == 0 else np.eye(2)[::-1]
            chi = basis[int(out[i] < 0)]
            bra = (
                np.stack([spinor(out[i] * qp, mp, r @ chi, label[i] == "-") for r in rot])
                @ g[0]
            )
            ket = spinor(inc[i] * q, m, basis[int(inc[i] < 0)], label[2 + i] == "-")
            vertices.append(
                (
                    bra @ ket,
                    np.einsum("ta,ta->t", bra, g5 @ slash @ ket),
                    np.einsum("ta,ma->mt", bra, g @ ket),
                    np.einsum("ta,mta->mt", bra, tensor @ ket),
                )
            )
        left, right = vertices
        total = np.zeros_like(z, dtype=complex)
        for meson in bonn(potential):
            if meson.name in ("pi", "eta"):
                term = -left[1] * right[1] / (4 * MASS**2)
            elif meson.name in ("delta", "sigma"):
                term = -left[0] * right[0]
            else:
                r = meson.tensor_ratio / (2 * MASS)
                term = metric @ ((left[2] + r * left[3]) * (right[2] - r * right[3]))
            iso = 4 * t - 3 if meson.isovector else 1
            m2, l2 = meson.mass**2, meson.cutoff**2
            total += iso * meson.coupling / pi * ((l2 - m2) / (l2 + d2)) ** 2 / (m2 + d2) * term
        if np.max(abs(total.imag)) > 1e-15:
            raise ArithmeticError("unexpected imaginary component in scattering plane")
        result[a, b] = w @ (
            _wigner(j, (inc[0] - inc[1]) // 2, (out[0] - out[1]) // 2, z) * total.real
        )
    u = ls_matrix(j)
    return u @ result @ u.T
