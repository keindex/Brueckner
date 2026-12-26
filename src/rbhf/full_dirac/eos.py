"""Equation-of-state scans and stable internal minima, Wang Sec. IV and Eq. (22)."""

from concurrent.futures import ProcessPoolExecutor
from math import pi
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

from .solver import Mesh, Sampling, Settings, print_point, save, solve


def fit(rows: list[dict], window: int = 9, degree: int = 4) -> dict | None:
    """Fit E/A(rho) near its interior minimum; report rho0 in fm^-3 and K in MeV."""
    data = sorted(rows, key=lambda r: r["density_fm3"])
    if (
        window % 2 != 1
        or window <= degree
        or len(data) < window
        or len({r["density_fm3"] for r in data}) != len(data)
    ):
        return None
    valid = [i for i, r in enumerate(data) if r["status"] == "converged"]
    if not valid:
        return None
    i = min(valid, key=lambda j: data[j]["energy_mev"])
    radius = window // 2
    if i < radius or i + radius >= len(data):
        return None
    section = data[i - radius : i + radius + 1]
    if any(r["status"] != "converged" for r in section):
        return None
    rho = np.array([r["density_fm3"] for r in section])
    energy = np.array([r["energy_mev"] for r in section])
    if not np.isfinite(rho + energy).all() or not energy[radius] < min(energy[0], energy[-1]):
        return None
    center = rho[radius]
    scale = np.max(abs(rho - center))
    x = (rho - center) / scale
    poly = Polynomial(np.polynomial.polynomial.polyfit(x, energy, degree))
    roots = [
        float(z.real)
        for z in poly.deriv().roots()
        if abs(z.imag) < 1e-9 and x[0] < z.real < x[-1] and poly.deriv(2)(z.real) > 0
    ]
    if len(roots) != 1:
        return None
    x0 = roots[0]
    rho0 = center + scale * x0
    k0 = (1.5 * pi * pi * rho0) ** (1 / 3)
    return {
        "density_fm3": float(rho0),
        "kf_fm_inv": float(k0),
        "energy_mev": float(poly(x0)),
        "incompressibility_mev": float(9 * rho0**2 * poly.deriv(2)(x0) / scale**2),
        "mass_ratio": float(np.interp(rho0, rho, [r["mass_ratio"] for r in section])),
        "coefficients_mev": poly.coef.tolist(),
        "center_fm3": float(center),
        "scale_fm3": float(scale),
        "window": window,
        "degree": degree,
        "max_fit_error_mev": float(np.max(abs(poly(x) - energy))),
    }


TARGETS = {
    "density_fm3": 0.003,
    "energy_mev": 0.2,
    "incompressibility_mev": 15.0,
    "mass_ratio": 0.01,
}


def stability(rows: list[dict]) -> dict:
    """Estimate sensitivity to fit order and interval, without assigning unstable values."""
    base = fit(rows)
    alternatives = [fit(rows, n, d) for n, d in [(7, 4), (11, 4), (9, 3)]]
    out = {"fit": base, "alternatives": alternatives, "spread": {}, "stable": {}}
    for key, limit in TARGETS.items():
        shift = None
        if base and all(alternatives):
            shift = max(abs(item[key] - base[key]) for item in alternatives)
        out["spread"][key] = shift
        out["stable"][key] = shift is not None and shift < limit
    return out


def _one(job: tuple) -> dict:
    name, kf, mesh, sampling, settings, directory, resume = job
    path = directory / f"{name}-{kf:.9f}.json"
    row = solve(kf, name, mesh, sampling, settings, path=path, resume=resume)
    print_point(row, False)
    fields = (
        "potential",
        "kf_fm_inv",
        "density_fm3",
        "energy_mev",
        "mass_ratio",
        "fermi_fields_mev",
        "kinetic_mev",
        "potential_mev",
        "spectrum_energy_mev",
        "energy_difference_mev",
        "iterations",
        "residual_mev",
        "status",
        "error",
        "seconds",
    )
    return {**{k: row[k] for k in fields if k in row}, "file": path.name}


def _mesh_points(name: str) -> list[float]:
    if name == "A":
        return sorted([i / 100 for i in range(105, 176, 5)] + [1.14, 1.78])
    return [i / 100 for i in range(110, 161, 5)]


def scan(
    directory: Path,
    mesh: Mesh,
    sampling: Sampling,
    settings: Settings,
    *,
    names: str = "ABC",
    workers: int = 1,
    resume: bool = False,
    refine: bool = True,
    points: list[float] | None = None,
) -> dict:
    """Compute full-space EOS points, locally refine in kF and independently re-solve minima."""
    if (
        not 1 <= workers <= 6
        or not names
        or set(names) - set("ABC")
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid worker count or Bonn selection")
    if points is not None and (not points or any(not np.isfinite(k) or k <= 0 for k in points)):
        raise ValueError("invalid Fermi momentum")
    if points and len({f"{k:.9f}" for k in points}) != len(set(points)):
        raise ValueError("momenta collide at checkpoint precision")
    directory.mkdir(parents=True, exist_ok=True)
    series = {name: {} for name in names}
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:

        def submit(pairs: list[tuple[str, float]]) -> list[dict]:
            jobs = [
                (name, kf, mesh, sampling, settings, directory, resume) for name, kf in pairs
            ]
            return list(pool.map(_one, jobs))

        def extend(pairs: list[tuple[str, float]]) -> None:
            for row in submit(pairs):
                series[row["potential"]][row["kf_fm_inv"]] = row

        extend(
            [
                (name, k)
                for name in names
                for k in (sorted(set(points)) if points else _mesh_points(name))
            ]
        )
        if refine:
            for _ in range(2):
                extra = []
                for name, data in series.items():
                    ok = [v for v in data.values() if v["status"] == "converged"]
                    if not ok:
                        continue
                    center = min(ok, key=lambda v: v["energy_mev"])["kf_fm_inv"]
                    extra.extend(
                        (name, k)
                        for i in range(-7, 8)
                        if (k := round(center + i * 0.01, 8)) not in data and k > 0
                    )
                if not extra:
                    break
                extend(extra)
        confirm = []
        for name, data in series.items():
            rows = sorted(data.values(), key=lambda v: v["kf_fm_inv"])
            info = stability(rows) if refine else None
            if info and info["fit"]:
                confirm.append((name, info["fit"]["kf_fm_inv"]))
            results[name] = {"points": rows, "saturation": info}
        for row in submit(confirm):
            sat = results[row["potential"]]["saturation"]
            sat["check"] = row
            if row["status"] == "converged":
                sat["mass_at_minimum"] = row["mass_ratio"]
                sat["energy_check_mev"] = row["energy_mev"] - sat["fit"]["energy_mev"]
    save(directory / "scan.json", results)
    return results
