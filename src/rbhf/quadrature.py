"""Gaussian quadratures and the angle-averaged particle projector in Eq. (95)."""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import roots_legendre

from .model import Grid

Array = NDArray[np.float64]


@lru_cache(maxsize=64)
def _unit(n: int) -> tuple[Array, Array]:
    x, w = roots_legendre(n)
    return (x + 1) / 2, w / 2


def gauss(n: int, low: ArrayLike, high: ArrayLike) -> tuple[Array, Array]:
    """Return nodes and weights on one interval per broadcast index, nodes last."""
    x, w = _unit(n)
    start = np.asarray(low)[..., None]
    width = np.asarray(high)[..., None] - start
    return start + width * x, width * w


def pauli(k: ArrayLike, s: ArrayLike, kf: float) -> Array:
    """Return dimensionless angle-averaged Q(k,P) of Eq. (95), s=|P|/2 in MeV."""
    k, s = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(s, dtype=float))
    gap = k * k + s * s - kf * kf
    return np.clip(
        np.divide(gap, 2 * k * s, out=np.asarray(gap > 0, dtype=float), where=k * s > 0), 0, 1
    )


def particles(s: Array, kf: float, grid: Grid) -> tuple[Array, Array]:
    """Return k (MeV) and dk for Eq. (95), split at both Pauli boundaries."""
    if np.any((s < 0) | (s > kf)) or kf < 0:
        raise ValueError("hole pairs require 0 <= |P|/2 <= kF")
    start = np.sqrt(np.maximum(kf * kf - s * s, 0.0))
    full = kf + s
    split = max(1000.0, 2.5 * kf)
    if grid.k_max <= split:
        raise ValueError("increase k_max for this Fermi momentum")
    k1, w1 = gauss(grid.n_k, start, full)
    k2, w2 = gauss(grid.n_k, full, split)
    # A separate upper panel preserves all nodes and weights up to the old cutoff.
    boundary = grid.k_max if grid.tail_split is None else grid.tail_split
    if boundary <= split:
        raise ValueError("tail_split must exceed the start of the logarithmic tail")
    log_k, w3 = gauss(
        grid.n_tail - grid.n_tail_upper,
        np.full_like(s, np.log(split), dtype=float),
        np.log(boundary),
    )
    if grid.tail_split is not None:
        extra, weights = gauss(
            grid.n_tail_upper,
            np.full_like(s, np.log(boundary), dtype=float),
            np.log(grid.k_max),
        )
        log_k = np.hstack((log_k, extra))
        w3 = np.hstack((w3, weights))
    k3 = np.exp(log_k)
    # At zero total momentum the first interval has zero width.
    if np.all(s == 0):
        return np.hstack((k2, k3)), np.hstack((w2, w3 * k3))
    return np.hstack((k1, k2, k3)), np.hstack((w1, w2, w3 * k3))
