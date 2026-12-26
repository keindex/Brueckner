"""Data records, saturation fits and comparison against the paper after solving."""

import csv
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from math import fsum, isfinite, pi
from pathlib import Path

import numpy as np

from .model import HBARC, MASS, bonn
from .reference import SATURATION, VACUUM, at_point
from .solver import Result
from .thompson import VACUUM_GRID, scattering_lengths

_UNITS = {
    "kf_fm_inv": ["k_F", "fm^-1"],
    "density_fm3": ["rho", "fm^-3"],
    "mass_ratio": ["M_tilde/M", "1"],
    "effective_mass_mev": ["M_tilde", "MeV"],
    "scalar_mev": ["U_S", "MeV"],
    "vector_mev": ["U_V", "MeV"],
    "kinetic_mev": ["T/A (minus M)", "MeV"],
    "potential_mev": ["V/A", "MeV"],
    "energy_mev": ["E/A (minus M)", "MeV"],
    "waves_mev": ["(V/A)_LSJ", "MeV"],
    "field_residual_mev": ["abs(U_S(fit) - U_S(input))", "MeV"],
    "linear_residual": ["relative ladder residual", "1"],
    "min_reciprocal_gain": ["minimum reciprocal ladder RHS gain", "1"],
    "spectrum": {
        "p_fm_inv": ["p", "fm^-1"],
        "u_mev": ["U(p)", "MeV"],
        "epsilon_mev": ["epsilon_p (with M)", "MeV"],
    },
    "a_np_fm": ["a_np", "fm"],
    "a_t_fm": ["a_t", "fm"],
    "incompressibility_mev": ["K", "MeV"],
}


def metadata(kind: str) -> dict:
    """Return the JSON schema marker, unit registry and physical and software metadata."""
    return {
        "kind": kind,
        "schema_version": 1,
        "units": _UNITS,
        "constants": {"hbar_c_mev_fm": HBARC, "free_mass_mev": MASS},
        "method": "Positive-energy Bonn OBE + angle-averaged Thompson DBHF, symmetric matter",
        "source": "Brockmann and Machleidt, The Dirac-Brueckner Approach, Tables 2–5, 7–8",
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "threadpoolctl")},
        },
    }


def summarize(result: Result) -> dict:
    """Serialize a converged Result and include a matched (never interpolated) paper row."""
    out = asdict(result)
    kf = result.kf_fm_inv
    momenta = sorted({0.0, kf, result.settings.fit_low * kf, result.settings.fit_high * kf})
    out["spectrum"] = [
        dict(zip(("p_fm_inv", "u_mev", "epsilon_mev"), (p, *result.spectrum(p)), strict=True))
        for p in momenta
    ]
    paper = at_point(result.potential, kf)
    out["status"] = "converged"
    out["iterations"] = len(result.history)
    if paper:
        out["paper"] = paper
        out["delta"] = {
            key: out[key] - val
            for key, val in paper.items()
            if key in out and key not in ("kf_fm_inv", "waves_mev")
        }
        if "waves_mev" in paper:
            calculated = result.waves_mev.copy()
            if result.grid.j_max >= 4:
                calculated["J>=4"] = fsum(
                    val for name, val in calculated.items() if int(name[2:]) >= 4
                )
            out["table4_waves_mev"] = {
                key: calculated[key] for key in paper["waves_mev"] if key in calculated
            }
            out["delta"]["waves_mev"] = {
                key: val - paper["waves_mev"][key]
                for key, val in out["table4_waves_mev"].items()
            }
    return out


def vacuum_record(potential: str) -> dict:
    """Compute the threshold benchmark and differences from Table 2 in fm."""
    data = scattering_lengths(potential)
    paper = dict(zip(("a_np_fm", "a_t_fm"), VACUUM[potential], strict=True))
    return {
        "potential": potential,
        "grid": asdict(VACUUM_GRID),
        **data,
        "paper": paper,
        "delta": {key: data[key] - ref for key, ref in paper.items()},
    }


def mesons(potentials: list[str]) -> dict:
    """Serialize the Table 2 inputs, with mass/cutoff in MeV and dimensionless coupling."""
    return {name: [asdict(m) for m in bonn(name)] for name in potentials}


def saturation(rows: list[dict]) -> dict | None:
    """Estimate kF at saturation (fm^-1), binding and K (MeV) by local quadratic fit.

    Requires two neighboring valid samples on each side and no failed points in
    that window. K = kF^2 d²(E/A)/dkF² follows from rho proportional to kF^3.
    """
    if len(rows) < 5 or len({row["potential"] for row in rows}) != 1:
        return None
    ordered = sorted(rows, key=lambda row: row["kf_fm_inv"])
    valid = [(j, row) for j, row in enumerate(ordered) if row["status"] == "converged"]
    if not valid:
        return None
    i, center = min(valid, key=lambda item: item[1]["energy_mev"])
    if i < 2 or i + 2 >= len(ordered):
        return None
    window = ordered[i - 2 : i + 3]
    if any(row["status"] != "converged" for row in window):
        return None
    x = np.array([row["kf_fm_inv"] for row in window])
    y = np.array([row["energy_mev"] for row in window])
    pivot = center["kf_fm_inv"]
    if not np.all(np.diff(x) > 1e-9):
        return None
    a, b, c = np.polyfit(x - pivot, y, 2)
    if not isfinite(a) or a <= 0:
        return None
    dx = -b / (2 * a)
    kf = float(pivot + dx)
    if not x[1] <= kf <= x[-2]:
        return None
    keys = ("kf_fm_inv", "energy_mev", "incompressibility_mev")
    values = dict(
        zip(keys, (kf, float((a * dx + b) * dx + c), float(2 * a * kf * kf)), strict=True)
    )
    paper = dict(zip(keys, SATURATION[center["potential"]], strict=True))
    return {
        **values,
        "density_fm3": 2 * kf**3 / (3 * pi * pi),
        "fit_points_fm_inv": x.tolist(),
        "fit_rmse_mev": float(np.sqrt(np.mean((np.polyval((a, b, c), x - pivot) - y) ** 2))),
        "paper": paper,
        "delta": {key: values[key] - val for key, val in paper.items()},
    }


def write_json(path: Path, record: dict) -> None:
    """Write UTF-8 JSON after checking that all numbers are finite."""
    text = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write scalar EOS columns and available reference differences for further analysis."""
    fields = ["potential", "status", "iterations", "error", *_UNITS.keys()]
    fields = [
        k
        for k in fields
        if k not in ("waves_mev", "spectrum", "a_np_fm", "a_t_fm", "incompressibility_mev")
    ]
    keys = ["energy_mev", "mass_ratio", "scalar_mev", "vector_mev"]
    refs = [f"{prefix}_{key}" for prefix in ("paper", "delta") for key in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields + refs)
        writer.writeheader()
        for row in rows:
            data = {k: row.get(k) for k in fields}
            for prefix in ("paper", "delta"):
                data.update({f"{prefix}_{key}": row.get(prefix, {}).get(key) for key in keys})
            writer.writerow(data)
