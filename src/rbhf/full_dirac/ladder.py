"""Positive-energy propagator and four external sectors of Wang (5)-(6), Appendix A."""

from dataclasses import dataclass

import numpy as np

from ..dirac import _states
from ..quadrature import Array, gauss, pauli
from .kernel import Entry, exchange, matrix


@dataclass(frozen=True)
class Mesh:
    """Independent Gaussian grids for (6), (8) and (19); momenta in MeV."""

    j_max: int = 10
    momentum: int = 24
    angle: int = 12
    holes: int = 24
    polar: int = 12
    scale: float = 600.0
    cutoff: float | None = None
    extra: int = 0
    forward: bool = False

    def __post_init__(self) -> None:
        counts = (self.momentum, self.angle, self.holes, self.polar, self.j_max, self.extra)
        if (
            any(type(n) is not int for n in counts)
            or min(counts[:4]) < 3
            or not 0 <= self.j_max <= 12
        ):
            raise ValueError("invalid Gaussian orders or angular momentum cutoff")
        if not np.isfinite(self.scale) or self.scale <= 0 or type(self.forward) is not bool:
            raise ValueError("invalid scale or angular mapping")
        if self.cutoff is not None and (not np.isfinite(self.cutoff) or self.cutoff <= 1000):
            raise ValueError("finite cutoff must exceed 1000 MeV")
        if self.extra < 0 or bool(self.extra) != (
            self.cutoff is not None and self.cutoff > 30000
        ):
            raise ValueError("use extra nodes exactly when extending past 30 GeV")


def pair_grid(p: Array, kf: float, mesh: Mesh) -> tuple[Array, Array]:
    """Integrate k, dk (MeV) across the two open regions of (5)-(6)."""
    p = np.atleast_1d(np.asarray(p, float))
    if not np.all((p >= 0) & (p <= kf)) or p.ndim != 1 or not np.isfinite(kf):
        raise ValueError("require 0 <= P <= kF")
    if np.any(p == 0) and not np.all(p == 0):
        raise ValueError("evaluate P=0 separately with the unsplit radial rule")
    first = mesh.momentum // 3 if p.any() else 0
    start = np.sqrt(np.maximum(0, kf * kf - p * p))
    full = kf + p
    panels = []
    if first:
        panels.append(gauss(first, start, full))
    n = mesh.momentum - first
    if mesh.cutoff is None:
        x, w = gauss(n, np.zeros_like(p), 1)
        panels.append((full[:, None] + mesh.scale * x / (1 - x), mesh.scale * w / (1 - x) ** 2))
    else:
        if np.any(full >= 1000):
            raise ValueError("finite tail requires the fully open boundary below 1 GeV")
        count = n // 3
        panels.append(gauss(count, full, 1000.0))
        upper = min(mesh.cutoff, 30000.0)
        for order, lo, hi in [(n - count, 1000.0, upper), (mesh.extra, upper, mesh.cutoff)]:
            if order:
                y, w = gauss(order, np.full_like(p, np.log(lo)), np.log(hi))
                panels.append((np.exp(y), w * np.exp(y)))
    return np.hstack([a for a, _ in panels]), np.hstack([b for _, b in panels])


def measure(k: Array, w: Array, p: Array, kf: float, mass: Array, estar: Array) -> Array:
    """Return weighted k^2 Q_av (M*/E*)^2 dk in MeV^3 for (6), Fourier factor in V."""
    if not np.all((mass > 0) & (estar >= mass) & (w >= 0)):
        raise ValueError("invalid intermediate spectrum or weights")
    return w * k**2 * pauli(k, p[..., None], kf) * (mass / estar) ** 2


def propagator(weight: Array, energy: Array, starting: Array) -> Array:
    """Return D (MeV^2) for the positive intermediate pair in Eq. (6)."""
    delta = np.asarray(starting)[..., None] - 2 * energy
    if np.any((weight > 0) & (delta >= 0)) or not np.isfinite(delta + weight).all():
        raise ArithmeticError("nonnegative open-channel denominator or invalid spectrum")
    return np.divide(weight, delta, out=np.zeros_like(delta + weight), where=weight > 0)


def direct_ladder(
    blocks: dict[Entry, Array], d: Array, j: int, t: int, *, split: bool = True
) -> tuple[dict[str, Array], float]:
    """Solve (6) in LSJ for all external momenta and signs; return scaled G and residual.

    Matrix axes are (L' S', L S, q', q); the intermediate momenta precede the
    external ones on both radial axes. No negative-energy resolvent is added.
    """
    n = len(_states(j))
    nk = len(d)
    nq = next(iter(blocks.values())).shape[-1] - nk
    if d.ndim != 1 or nk == 0 or nq < 1 or np.any(d > 0) or not np.isfinite(d).all():
        raise ValueError("require a nonempty intermediate and external sector")

    def flatten(x: Array) -> Array:
        return x.transpose(0, 2, 1, 3).reshape(n * x.shape[2], n * x.shape[3])

    v = matrix(blocks, "++++", j, t)
    mixed = matrix(blocks, "-+++", j, t)
    internal = flatten(v[:, :, :nk, :nk])
    plus = flatten(v[:, :, nk:, :nk])
    neg = flatten(mixed[:, :, nk:, :nk])
    eta = exchange(j, t)
    ex = neg * np.repeat(eta, nq)[:, None] * np.repeat(eta, nk)
    rhs = np.hstack((plus.T, neg.T, ex.T))
    a = np.eye(n * nk) - internal * np.tile(d, n)
    solution = np.zeros_like(rhs)
    parity = np.repeat([ell % 2 for ell, _ in _states(j)], nk)
    # (A3)-(A5) separate opposite orbital parities in the ++ intermediate pair.
    for ix in [np.flatnonzero(parity == i) for i in (0, 1)] if split else [np.arange(n * nk)]:
        solution[ix] = np.linalg.solve(a[np.ix_(ix, ix)], rhs[ix])
    residual = np.max(abs(a @ solution - rhs)) / max(np.max(abs(rhs)), 1e-30)
    if not np.isfinite(residual) or residual > 1e-10:
        raise ArithmeticError(f"Thompson residual {residual:g}")
    xp, xn, xe = np.split(np.tile(d, n)[:, None] * solution, 3, axis=1)
    corrections = {"++++": plus @ xp, "-+++": neg @ xp, "-+-+": neg @ xn, "-++-": neg @ xe}
    result = {}
    for key, correction in corrections.items():
        born = matrix(blocks, key, j, t)[:, :, nk:, nk:]
        result[key] = born + correction.reshape(n, nq, n, nq).transpose(0, 2, 1, 3)
    return result, float(residual)
