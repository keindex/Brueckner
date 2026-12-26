"""Reproducible point validation, including quadrature sensitivity and decoupled traces."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..model import HBARC
from .checks import ROOT
from .kernel import BareKernel, entries, exchange
from .kinematics import Spectrum, spin_trace, wigner_trace
from .ladder import Mesh, direct_ladder, measure, pair_grid, propagator
from .solver import HoleGrid, Sampling, Settings, print_point, save, solve
from .traces import TraceKernel, TraceTable


def direct_traces(
    spectrum: Spectrum, mesh: Mesh, potential: str, p: float, q: float, starts: list[float]
) -> np.ndarray:
    """Direct sum (B1)-(B6) for a single geometry, at unit angular factor, MeV^-2."""
    half = np.array([p])
    k, w = pair_grid(half, spectrum.kf, mesh)
    points = np.r_[k[0], q]
    r = spectrum.radial(points)
    v = BareKernel(
        points[:, None],
        points,
        potential,
        entries(mesh.j_max),
        mesh.angle,
        forward=mesh.forward,
    ).contract(r[:, :, None], r[:, None, :])
    m, _, e, ep, _ = spectrum(np.hypot(k, p))
    measure_k = measure(k, w, half, spectrum.kf, m, e)[0]
    result = np.zeros((3, len(starts)))
    for i, energy in enumerate(starts):
        d = propagator(measure_k, ep[0], energy)
        for j in range(mesh.j_max + 1):
            for t in (0, 1):
                g, _ = direct_ladder(v, d, j, t, split=False)
                eta = exchange(j, t)
                coeff = (2 * j + 1) * (2 * t + 1) / 8
                result[0, i] += coeff * (np.diag(g["++++"][:, :, 0, 0]) @ (1 - eta))
                result[1, i] += coeff * np.sum(
                    spin_trace(j) * g["-+++"][:, :, 0, 0] * (1 - eta)
                )
                result[2, i] += coeff * np.trace(
                    g["-+-+"][:, :, 0, 0] - g["-++-"][:, :, 0, 0] * eta
                )
    return result


@threadpool_limits.wrap(limits=1, user_api="blas")
def validate_interpolation(row: dict) -> dict:
    """Compare off-node G traces with non-interpolated solves for both starting energies."""
    mesh = Mesh(**row["mesh"])
    grid = HoleGrid(row["kf_fm_inv"] * HBARC, mesh)
    spectrum = Spectrum(grid.p, np.array(row["fields_mev"]))
    table = TraceTable(grid.kf, row["potential"], mesh, Sampling(**row["sampling"]))
    geom = grid.geometry(spectrum, grid.p)
    p, q, z, w1, w2 = geom
    interpolated, _ = table.evaluate(spectrum, *geom)
    errors = []
    for a, b, c in [(3, 4, 0), (11, 14, 5), (20, 20, 9), (25, 22, 0), (25, 23, 11)]:
        idx = a, b, c
        starts = [w1[a, b], w2[a, b]]
        direct = direct_traces(spectrum, mesh, row["potential"], p[idx], q[idx], starts)
        fast, _ = TraceKernel(
            grid.kf, row["potential"], mesh, np.array([p[idx]]), np.array([q[idx]])
        ).traces(spectrum, np.array(starts))
        exact = np.array([direct[0, 0], z[idx] * direct[1].mean(), direct[2, 1]])
        calc = interpolated[:, a, b, c]
        errors.append(
            {
                "indices": idx,
                "P_mev": p[idx],
                "q_mev": q[idx],
                "cos_q": z[idx],
                "W_mev": starts,
                "direct_mev^-2": exact.tolist(),
                "interpolated_mev^-2": calc.tolist(),
                "spectral_error": float(
                    np.linalg.norm(fast[:, 0, :, 0] - direct) / np.linalg.norm(direct)
                ),
                "relative_trace_error": float(
                    np.linalg.norm(calc - exact) / np.linalg.norm(exact)
                ),
            }
        )
    return {
        "samples": errors,
        "max_wigner_error": max(
            float(np.max(abs(wigner_trace(j) - spin_trace(j)))) for j in range(13)
        ),
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def radial_diagnostic(row: dict) -> list[dict]:
    """Track the singlet P-wave resolvent at fixed converged fields, not a refit."""
    kf = row["kf_fm_inv"] * HBARC
    s = Spectrum(np.array(row["p_over_kf"]) * kf, np.array(row["fields_mev"]))
    half = np.array([150.0])
    q = 150.0
    start = float(2 * s(np.array(kf))[3] - 42.0)
    result = []
    for n in (24, 36, 42, 48, 72, 84, 96):
        for finite in [False, True] if n >= 72 else [False]:
            mesh = Mesh(
                j_max=1, momentum=n, angle=64, forward=True, cutoff=30000.0 if finite else None
            )
            k, w = pair_grid(half, kf, mesh)
            v = TraceKernel(kf, "A", mesh, half, np.array([q]))
            rk = s.radial(k)
            vv = v.kk.contract(rk[:, :, :, None], rk[:, :, None, :])["++++", 1, 0, 0, 0][0]
            m, _, e, ep, _ = s(np.hypot(k, half[:, None]))
            root = np.sqrt(measure(k, w, half, kf, m, e)[0])
            eig = np.linalg.eigvalsh(np.diag(2 * ep[0]) + root[:, None] * vv * root[None, :])
            tr, _ = v.traces(s, np.array([start]))
            result.append(
                {
                    "P_mev": half.item(),
                    "q_mev": q,
                    "W_mev": start,
                    "order": n,
                    "cutoff_mev": mesh.cutoff,
                    "nearest_1P1_eigenvalue_mev": float(eig[np.argmin(abs(eig - start))]),
                    "eigenvalues_below_2EF_mev": eig[eig < 2 * s(np.array(kf))[3]].tolist(),
                    "J_le_1_pp_trace_mev^-2": float(tr[0, 0, 0, 0]),
                }
            )
    return result


def configurations() -> dict:
    """Named one-factor checks, including a matched low grid for 30 and 150 GeV."""
    paper = Mesh()
    refined = Mesh(momentum=84, angle=64, forward=True, cutoff=30000.0)
    checks = {
        "smoke": Mesh(3, 12, 10, 8, 8),
        "paper": paper,
        "intermediate36": replace(paper, momentum=36),
        "angle24": replace(paper, angle=24),
        "mesh36": replace(paper, angle=24, momentum=36),
        "holes36": replace(paper, holes=36),
        "polar24": replace(paper, polar=24),
        "j12": replace(paper, j_max=12),
        "tight": paper,
        "linear": paper,
        "table": paper,
        "unoccupied": paper,
        **{f"finite{n}": replace(refined, momentum=n) for n in (60, 72, 84, 96)},
        "finite84-upper": replace(refined, cutoff=150000.0, extra=16),
        "finite84-plus": replace(refined, j_max=12, angle=80, holes=36, polar=24),
    }
    return {
        key: (
            m,
            {"table": Sampling(23, 23, 19, 7), "smoke": Sampling(8, 8, 7, 4)}.get(
                key, Sampling()
            ),
            Settings(
                linear=key == "linear",
                occupied=key != "unoccupied",
                tolerance=1e-4 if key in ("tight", "finite84-plus") else 1e-3,
            ),
        )
        for key, m in checks.items()
    }


def validate_points(directory: Path = ROOT / "point", resume: bool = False) -> dict:
    """Repeat self-consistency on every mesh; retain unsuccessful diagnostics in JSON."""
    rows = {}
    for name, (mesh, sampling, settings) in configurations().items():
        path = directory / f"{name}.json"
        row = solve(mesh=mesh, sampling=sampling, settings=settings, path=path, resume=resume)
        print(name, end=": ")
        print_point(row, False)
        rows[name] = row
    summary = {}
    for name, row in rows.items():
        base = "finite84" if name.startswith("finite") else "paper"
        ref = rows[base]
        record = {"status": row["status"], "reference": base, "file": name + ".json"}
        if row["status"] == "converged" and ref["status"] == "converged":
            x = np.array(row["p_over_kf"])
            ref_fields = Spectrum(
                np.array(ref["p_over_kf"]), np.array(ref["fields_mev"])
            ).interp(x)
            record.update(
                energy_mev=row["energy_mev"],
                energy_shift_mev=row["energy_mev"] - ref["energy_mev"],
                max_field_shift_mev=float(
                    np.max(abs(np.array(row["fields_mev"]) - ref_fields))
                ),
                energy_difference_mev=row["energy_difference_mev"],
                residual_mev=row["residual_mev"],
            )
        else:
            record["error"] = row.get("error", "reference failed")
        summary[name] = record
    primary = rows["paper"]
    probes = validate_interpolation(primary) if primary["status"] == "converged" else None
    stable = all(
        summary[name].get("max_field_shift_mev", np.inf) < 2.0
        and abs(summary[name].get("energy_shift_mev", np.inf)) < 0.2
        for name in ("finite72", "finite96", "finite84-upper", "finite84-plus")
    )
    result = {
        "grid_checks": summary,
        "trace_checks": probes,
        "fixed_field_diagnostic": radial_diagnostic(primary) if probes else [],
        "traces_passed": bool(
            probes
            and probes["max_wigner_error"] < 1e-9
            and all(
                x["spectral_error"] < 1e-9 and x["relative_trace_error"] < 0.001
                for x in probes["samples"]
            )
        ),
        "refined_point_stable": stable,
        "paper_grid_stable": all(
            abs(summary[key].get("energy_shift_mev", np.inf)) < 0.2
            and summary[key].get("max_field_shift_mev", np.inf) < 2
            for key in (
                "intermediate36",
                "angle24",
                "mesh36",
                "holes36",
                "polar24",
                "j12",
                "table",
                "tight",
                "linear",
            )
        ),
    }
    save(directory / "validation.json", result)
    return result


def scan_probes(directory: Path = ROOT) -> dict:
    """Check Eq. (19) on five off-node geometries at representative production densities."""
    import json

    cases = {}
    for kf in (1.35, 1.50, 1.70, 1.75):
        path = directory / "refined" / f"A-{kf:.9f}.json"
        row = json.loads(path.read_text(encoding="utf8"))
        record = {"file": path.name, "status": row["status"], "kf_fm_inv": kf}
        if row["status"] == "converged":
            probes = validate_interpolation(row)
            spectral = max(s["spectral_error"] for s in probes["samples"])
            interpolation = max(s["relative_trace_error"] for s in probes["samples"])
            record.update(
                probes,
                max_spectral_error=spectral,
                max_relative_trace_error=interpolation,
                passed=spectral < 1e-9 and interpolation < 1e-3,
            )
            print(
                f"Bonn A {kf:.2f} fm^-1: max relative spectral error {spectral:.4g}, "
                f"interpolation error {interpolation:.4g}, passed={record['passed']}",
                flush=True,
            )
        else:
            record.update(error=row.get("error"), passed=False)
        cases[f"{kf:.2f}"] = record
    save(directory / "trace-probes.json", cases)
    return cases


if __name__ == "__main__":
    raise SystemExit(int(not all(case["passed"] for case in scan_probes().values())))
