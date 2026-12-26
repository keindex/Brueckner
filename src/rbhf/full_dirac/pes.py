"""Two-momentum PES-only controls for Wang Sec. IV (Figs. 2-4), Bonn A."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, root
from threadpoolctl import threadpool_limits

from ..model import HBARC, MASS, bonn
from .eos import stability
from .kinematics import Spectrum
from .solver import HoleGrid, Mesh, Sampling, save
from .traces import TraceTable, _interp, _stencil

PAIRS = tuple(combinations(range(1, 11), 2))
SHIFT = 80.0
SP_CHECK = 0.002  # MeV, two-point potential, evaluated independently of the response spline
ENERGY_CHECK = 0.001  # MeV per particle


def _constant(grid: HoleGrid, mass: float, u0: float) -> Spectrum:
    values = np.array([[mass - MASS, u0, 0.0]] * len(grid.p)).T
    return Spectrum(grid.p, values)


def _responses(
    table: TraceTable, grid: HoleGrid, mass: float, offsets: np.ndarray
) -> np.ndarray:
    # U0 cancels from the ++ propagator but not from the external boost (B3).
    # Tabulate the latter dependence separately, at fixed mass and fixed kF.
    test = grid.kf * np.arange(1, 11) / 10
    external = np.r_[grid.p, test]
    sp = _constant(grid, mass, 0.0)
    ef = sp(np.array(grid.kf))[3]
    w1 = grid.geometry(sp, external)[3]
    gap = np.sqrt(2 * ef - w1)
    nodes = np.linspace(gap.min(), gap.max(), table.sampling.positive)
    values, _ = table.kernel.traces(sp, 2 * ef - nodes**2)
    ws = _stencil(nodes, gap)
    result = []
    for shift in offsets:
        s = _constant(grid, mass, shift)
        p, q, _, _, _ = grid.geometry(s, external)
        g = _interp(values[:1], _stencil(table.kernel.p, p), _stencil(table.kernel.q, q), ws)
        u = grid.integrate(s, g[:, -10:])[0] * mass / np.hypot(test, mass)
        e = grid.energies(s, g[0, 1 : 1 + len(grid.h)])
        result.append(np.r_[u, e["kinetic_mev"], e["potential_mev"], e["spectrum_energy_mev"]])
    return np.array(result)


def _shift(mass: float) -> float:
    return 0.8 * (MASS - mass)


def _response(spline: CubicSpline, mass: float, shift: float) -> np.ndarray:
    off = (shift - _shift(mass)) / SHIFT
    lo, mid, hi = spline(mass)
    return mid + off * (hi - lo) / 2 + off**2 * ((lo + hi) / 2 - mid)


def _solution(m: float, v0: float, response: np.ndarray) -> dict:
    kin, pot, e21 = response[-3:]
    return dict(
        status="converged",
        mass_ratio=m / MASS,
        scalar_mev=m - MASS,
        timelike_mev=v0,
        kinetic_mev=kin,
        potential_mev=pot,
        energy_mev=kin + pot,
        spectrum_energy_mev=e21,
        energy_difference_mev=kin + pot - e21,
    )


def _direct_pair(row: dict, table: TraceTable, grid: HoleGrid, masses: np.ndarray) -> dict:
    """Retry a failed spline check with the actual ladder at every root evaluation."""
    ix = np.array(row["pair"]) - 1
    p = grid.kf * (ix + 1) / 10
    x0 = [MASS + row["scalar_mev"], row["timelike_mev"]]
    output = {
        "pair": row["pair"],
        "method": "direct",
        "status": "failed",
        "error": "no verified direct two-point solution",
    }

    def residual(x):
        m, v0 = x
        if not masses[0] < m < masses[-1] or abs(v0 - _shift(m)) >= SHIFT:
            raise ArithmeticError("outside PES response domain")
        values = _responses(table, grid, m, np.array([v0]))[0]
        return values[ix] - (m - MASS) * m / np.hypot(m, p) - v0

    try:
        fit = root(residual, x0, options={"maxfev": 24})
        norm = float(np.max(abs(fit.fun)))
        condition = float(np.linalg.cond([[fit.r[0], fit.r[1]], [0, fit.r[2]]]))
        output.update(
            iterations=fit.nfev,
            residual_mev=norm,
            condition=condition if np.isfinite(condition) else None,
        )
        if fit.success and norm < 1e-5 and np.isfinite(condition):
            m, v0 = fit.x
            output.update(_solution(m, v0, _responses(table, grid, m, np.array([v0]))[0]))
            del output["error"]
    except ArithmeticError as exc:
        output["error"] = str(exc)
    return output


def _pairs(grid: HoleGrid, spline: CubicSpline, center: float) -> list[dict]:
    results = []
    for i, j in PAIRS:
        ix = np.array([i, j]) - 1
        p = grid.kf * (ix + 1) / 10

        def residual(x, ix=ix, p=p):
            m, offset = x
            v0 = _shift(m) + offset
            return _response(spline, m, v0)[ix] - (m - MASS) * m / np.hypot(m, p) - v0

        fit = least_squares(
            residual,
            [center, 0.0],
            bounds=([spline.x[0], -SHIFT], [spline.x[-1], SHIFT]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=70,
        )
        m, offset = fit.x
        v0 = _shift(m) + offset
        norm = float(np.max(abs(fit.fun)))
        condition = float(np.linalg.cond(fit.jac))
        row = {
            "pair": [i, j],
            "residual_mev": norm,
            "condition": condition if np.isfinite(condition) else None,
            "iterations": fit.nfev,
            "status": "failed",
        }
        if (
            np.isfinite(condition)
            and fit.success
            and norm < 1e-5
            and not np.any(fit.active_mask)
        ):
            row.update(_solution(m, v0, _response(spline, m, v0)))
        else:
            row["error"] = "no interior two-point root in the tabulated mass and vector range"
        results.append(row)
    return results


def envelope(rows: list[dict]) -> dict:
    """Range of the two reference fields and E/A; never replace a missing pair."""
    valid = [r for r in rows if r["status"] == "converged"]
    present = {tuple(r["pair"]) for r in valid}
    full = len(valid) == len(PAIRS) and present == set(PAIRS)
    out = {
        "complete": full,
        "count": len(valid),
        "failed": [list(pair) for pair in PAIRS if pair not in present],
    }
    for key in ("scalar_mev", "timelike_mev", "energy_mev"):
        if not valid:
            out[key] = None
            continue
        lo = min(valid, key=lambda r: r[key])
        hi = max(valid, key=lambda r: r[key])
        bounds = {
            "lo": lo[key],
            "hi": hi[key],
            "width": hi[key] - lo[key],
            "pairs": [lo["pair"], hi["pair"]],
        }
        out[key] = bounds if full else None
        if not full:
            out["partial_" + key] = bounds
    return out


@threadpool_limits.wrap(limits=1, user_api="blas")
def _density(job: tuple) -> dict:
    kf, mesh, sampling, directory, resume = job
    path = directory / f"pes-{kf:.4f}.json"
    identity = {
        "kf_fm_inv": kf,
        "density_fm3": 2 * kf**3 / (3 * np.pi**2),
        "mesh": asdict(mesh),
        "sampling": asdict(sampling),
        "potential": "A",
        "method": "PES two-point response v3",
        "mesons": [asdict(m) for m in bonn("A")],
        "check_limits_mev": [SP_CHECK, ENERGY_CHECK],
        "M_mev": MASS,
        "hbar_c_mev_fm": HBARC,
    }
    if resume and path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("incompatible PES checkpoint")
        return old
    grid = HoleGrid(kf * HBARC, mesh)
    table = TraceTable(grid.kf, "A", mesh, sampling)
    # Numerical centering only; no paper observables enter these response tables.
    center = MASS / (1 + 0.55 * (kf / 1.35) ** 2.6)
    # Avoid interpolating through the low-mass pole observed in the high-density pilot.
    lower = max(461.0 if kf >= 1.55 else 465.0, center - 120.0)
    if not lower < center < MASS - 1:
        raise ValueError("outside the mass interpolation domain for this PES control")
    masses = np.linspace(lower, min(MASS - 1, center + 100.0), 17)
    offsets = np.array([-SHIFT, 0, SHIFT])
    cache = {}
    for attempt in range(3):
        for m in masses:
            if m not in cache:
                cache[m] = _responses(table, grid, m, _shift(m) + offsets)
        surfaces = np.stack([cache[m] for m in masses])
        spline = CubicSpline(masses, surfaces, axis=0, extrapolate=False)
        rows = _pairs(grid, spline, center)
        checks = []
        extra = []
        targets = {(1, 2), (1, 10), (9, 10)}
        for bounds in envelope(rows).values():
            if isinstance(bounds, dict):
                targets.update(map(tuple, bounds["pairs"]))
        for target in sorted(targets):
            row = rows[PAIRS.index(target)]
            if row["status"] != "converged":
                continue
            m, v0 = MASS + row["scalar_mev"], row["timelike_mev"]
            true = _responses(table, grid, m, np.array([v0]))[0]
            diff = true - _response(spline, m, v0)
            sp_error = float(np.max(abs(diff[:10])))
            energy_error = float(diff[-3] + diff[-2])
            passed = sp_error < SP_CHECK and abs(energy_error) < ENERGY_CHECK
            checks.append(
                {
                    "pair": target,
                    "max_sp_error_mev": sp_error,
                    "energy_error_mev": energy_error,
                    "passed": passed,
                }
            )
            if not passed:
                if attempt < 2:
                    extra.extend(m + np.array([-1.0, 0.0, 1.0]))
                else:
                    direct = _direct_pair(row, table, grid, masses)
                    rows[PAIRS.index(target)] = direct
                    checks[-1]["direct_retry"] = direct["status"]
        if not extra:
            break
        masses = np.unique(np.r_[masses, [m for m in extra if masses[0] < m < masses[-1]]])
    record = {
        **identity,
        "mass_grid_mev": masses.tolist(),
        "offsets_mev": [-SHIFT, 0, SHIFT],
        "table_order": "10 U_sp, kinetic, potential, E21 (MeV)",
        "response_mev": surfaces.tolist(),
        "solutions": rows,
        "envelope": envelope(rows),
        "interpolation_checks": checks,
    }
    save(path, record)
    print("PES", kf, json.dumps(record["envelope"]), "checks", len(checks), flush=True)
    return record


def scan_pes(
    directory: Path,
    mesh: Mesh,
    sampling: Sampling,
    workers: int = 1,
    resume: bool = False,
    points: list[float] | None = None,
) -> dict:
    """Solve all 45 PES choices and fit each EOS separately before taking the range of K."""
    if not 1 <= workers <= 6:
        raise ValueError("require 1 to 6 workers")
    samples = points or [i / 100 for i in [110, 114, 115, 120, 125, *range(126, 151), 155, 160]]
    if any(not 0 < k < 2.5 for k in samples) or len({f"{k:.4f}" for k in samples}) != len(
        set(samples)
    ):
        raise ValueError("invalid momentum for a PES control")
    directory.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(
            pool.map(
                _density, [(k, mesh, sampling, directory, resume) for k in sorted(set(samples))]
            )
        )
    profiles = [
        {k: r[k] for k in ("kf_fm_inv", "density_fm3", "envelope", "interpolation_checks")}
        for r in result
    ]
    fits = []
    for n, pair in enumerate(PAIRS):
        sequence = [{**r["solutions"][n], "density_fm3": r["density_fm3"]} for r in result]
        fits.append({"pair": pair, **stability(sequence)})
    values = [
        r["fit"]["incompressibility_mev"] for r in fits if r["stable"]["incompressibility_mev"]
    ]
    data = {
        "profiles": profiles,
        "fits": fits,
        "stable_K_count": len(values),
        "K_range_mev": [min(values), max(values)] if len(values) == len(PAIRS) else None,
    }
    save(directory / "pes.json", data)
    return data
