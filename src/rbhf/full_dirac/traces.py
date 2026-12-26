"""Batched spectral factorization of Wang (6) and antisymmetric traces (B1)-(B6)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..dirac import _states
from ..quadrature import Array
from .kernel import BareKernel, Entry, entries, exchange
from .kinematics import Spectrum, spin_trace
from .ladder import Mesh, measure, pair_grid


@dataclass(frozen=True)
class Sampling:
    """Interpolation orders in half total momentum, c.m. momentum and starting energy."""

    total: int = 13
    relative: int = 15
    positive: int = 11
    negative: int = 5

    def __post_init__(self) -> None:
        if any(
            type(n) is not int or n < 4
            for n in (self.total, self.relative, self.positive, self.negative)
        ):
            raise ValueError("interpolation orders must be integers >= 4")


@lru_cache(maxsize=16)
def _channels(max_j: int) -> tuple:
    sectors = []
    for j in range(max_j + 1):
        ls = _states(j)
        for t in (0, 1):
            eta = exchange(j, t)
            for parity in (0, 1):
                inc = [i for i, (ell, _) in enumerate(ls) if ell % 2 == parity and eta[i] < 0]
                out = [i for i, (ell, _) in enumerate(ls) if ell % 2 != parity]
                if inc:
                    sectors.append((j, t, inc, out))
    return tuple(sectors)


def _labels(mesh: Mesh) -> tuple:
    internal = []
    couplings = []
    for j, t, inc, out in _channels(mesh.j_max):
        for a in inc:
            for b in inc:
                internal.append(Entry("++++", j, t, a, b))
                couplings.append(Entry("++++", j, t, a, b))
        for a in out:
            for b in inc:
                couplings.append(Entry("-+++", j, t, a, b))
    born = [key for key in entries(mesh.j_max) if key.out == key.inc or key.signs == "-+++"]
    return tuple(internal), tuple(couplings), tuple(born)


def born_traces(v: dict, jmax: int) -> Array:
    """Antisymmetrize the inhomogeneous term, including 2 pi azimuth in (B1)-(B5)."""
    result = np.zeros((3, *next(iter(v.values())).shape))
    for j in range(jmax + 1):
        for t in (0, 1):
            # Include the azimuth here, not in the radial hole quadrature.
            g = (2 * j + 1) * (2 * t + 1) / 8
            for b, eta in enumerate(exchange(j, t)):
                result[0] += g * (1 - eta) * v["++++", j, t, b, b]
                result[2] += g * (v["-+-+", j, t, b, b] - eta * v["-++-", j, t, b, b])
                for a, spin in enumerate(spin_trace(j)[:, b]):
                    if abs(spin) > 1e-12:
                        result[1] += g * (1 - eta) * spin * v["-+++", j, t, a, b]
    return result


class TraceKernel:
    """Field-independent caches for three on-shell traces in (19), MeV^-2."""

    def __init__(self, kf: float, potential: str, mesh: Mesh, p: Array, q: Array):
        self.kf = kf
        self.mesh = mesh
        self.p = p
        self.q = q
        self.k, self.w = pair_grid(p, kf, mesh)
        a, b, c = _labels(mesh)

        def kernel(x, y, keys):
            return BareKernel(x, y, potential, keys, mesh.angle, forward=mesh.forward)

        self.kk = kernel(self.k[:, :, None], self.k[:, None, :], a)
        self.qk = kernel(q[None, :, None], self.k[:, None, :], b)
        self.qq = kernel(q, q, c)

    def traces(self, spectrum: Spectrum, starts: Array) -> tuple[Array, float]:
        """Compute (B1), (B5) at cos=1, and (B2) for all P,q,W in scaled MeV^-2."""
        k = self.k
        p = self.p
        m, _, e, ep, _ = spectrum(np.hypot(k, p[:, None]))
        root = np.sqrt(measure(k, self.w, p, self.kf, m, e))
        rk = spectrum.radial(k)
        rq = spectrum.radial(self.q)
        kk = self.kk.contract(rk[:, :, :, None], rk[:, :, None, :])
        qk = self.qk.contract(rq[:, None, :, None], rk[:, :, None, :])
        born = born_traces(self.qq.contract(rq, rq), self.mesh.j_max)
        result = np.broadcast_to(
            born[:, None, None, :], (3, len(p), len(starts), len(self.q))
        ).copy()
        nearest = np.inf
        # The weighted Hamiltonian is independent of W. Its eigendecomposition
        # evaluates the same resolvent for both branches without inverting D.
        for j, t, inc, out in _channels(self.mesh.j_max):
            size = len(inc) * k.shape[1]
            h = np.empty((len(p), size, size))
            for ia, a in enumerate(inc):
                for ib, b in enumerate(inc):
                    h[:, ia :: len(inc), ib :: len(inc)] = (
                        kk["++++", j, t, a, b] * root[:, :, None] * root[:, None, :]
                    )
            ii = np.arange(size)
            h[:, ii, ii] += np.repeat(2 * ep, len(inc), axis=1)
            eig, u = np.linalg.eigh(h)
            diff = starts[None, :, None] - eig[:, None, :]
            nearest = min(nearest, float(np.min(abs(diff))))
            if nearest < 1.0e-10:
                raise ArithmeticError(f"ladder pole on energy grid: J={j}, T={t}")
            green = 1 / diff
            u *= np.repeat(root, len(inc), axis=1)[:, :, None]

            def source(sign, rows, size=size, inc=inc, j=j, t=t, u=u):
                block = np.empty((len(p), len(rows), len(self.q), size))
                for ia, a in enumerate(rows):
                    for ib, b in enumerate(inc):
                        block[:, ia, :, ib :: len(inc)] = qk[sign, j, t, a, b]
                return (block.reshape(len(p), -1, size) @ u).reshape(block.shape)

            plus = source("++++", inc)
            neg = source("-+++", out)
            cross = spin_trace(j)[np.ix_(out, inc)]
            # On the intermediate pair, (1-P12) projects onto eta=-1 with weight 2.
            weight = (2 * j + 1) * (2 * t + 1) / 4
            terms = np.stack(
                (
                    np.einsum("paqi,paqi->piq", plus, plus),
                    np.einsum("ab,paqi,pbqi->piq", cross, neg, plus),
                    np.einsum("paqi,paqi->piq", neg, neg),
                )
            )
            result += weight * (green @ terms)
        if not np.isfinite(result).all():
            raise ArithmeticError("non-finite ladder trace")
        return result, nearest


def _stencil(nodes: Array, x: Array) -> tuple[Array, Array]:
    """Local cubic Lagrange weights; no long-range leakage across a near-pole."""
    span = nodes[-1] - nodes[0]
    if np.any(x < nodes[0] - 1e-8 * span) or np.any(x > nodes[-1] + 1e-8 * span):
        raise ValueError("interpolation outside sampled kinematics")
    i = np.clip(np.searchsorted(nodes, x) - 2, 0, len(nodes) - 4)
    ix = i[..., None] + np.arange(4)
    grid = nodes[ix]
    weights = np.ones_like(grid)
    for j in range(4):
        for k in range(4):
            if j != k:
                weights[..., j] *= (x - grid[..., k]) / (grid[..., j] - grid[..., k])
    return ix, weights


def _interp(data: Array, p: tuple, q: tuple, w: tuple) -> Array:
    # Collapse the W axis first; the starting energies have no angular dependence.
    ip, wp = p
    iq, wq = q
    iw, ww = w
    flat = np.einsum("cpijlk,ijl->cijpk", data[:, :, iw, :], ww)
    ii, jj = np.indices(ip.shape[:2])
    out = np.zeros((len(data), *ip.shape[:-1]))
    for a in range(4):
        values = flat[:, ii[:, :, None, None], jj[:, :, None, None], ip[..., a, None], iq]
        out += np.einsum("c...i,...i->c...", values, wq) * wp[..., a]
    return out


class TraceTable:
    """Interpolate the final traces, never W itself between the physical branches."""

    def __init__(self, kf: float, potential: str, mesh: Mesh, sampling: Sampling):
        self.sampling = sampling
        self.kf = kf
        # Small positive first node avoids an empty first Pauli interval.
        p = kf * np.linspace(0.00001, 1, sampling.total)
        q = kf * np.linspace(0, 1, sampling.relative)
        self.kernel = TraceKernel(kf, potential, mesh, p, q)

    def evaluate(
        self,
        spectrum: Spectrum,
        p: Array,
        q: Array,
        direction: Array,
        w1: Array,
        w2: Array,
        occupied: bool = True,
    ) -> tuple[Array, float]:
        """Evaluate (19) on the external hole mesh, with both choices in Secs. III-IV."""
        s = self.sampling
        ef = spectrum(np.array(self.kf))[3]
        if w1.max() >= 2 * ef:
            raise ArithmeticError("nonmonotonic hole spectrum at Fermi surface")
        delta = np.sqrt(2 * ef - w1)
        dnodes = np.linspace(delta.min(), delta.max(), s.positive)
        wn = 2 * ef - dnodes**2
        if occupied:
            negative = np.linspace(w2.min(), w2.max(), s.negative)
            wn = np.r_[wn, negative]
        table, gap = self.kernel.traces(spectrum, wn)
        ps = _stencil(self.kernel.p, p)
        qs = _stencil(self.kernel.q, q)
        pos = _interp(table[:, :, : s.positive], ps, qs, _stencil(dnodes, delta))
        if occupied:
            neg = _interp(table[1:, :, s.positive :], ps, qs, _stencil(negative, w2))
            pos[1] = (pos[1] + neg[0]) / 2
            pos[2] = neg[1]
        pos[1] *= direction
        return pos, gap
