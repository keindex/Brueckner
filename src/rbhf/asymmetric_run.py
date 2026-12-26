"""Checkpointed, reproducible runs of independently solved compositions."""

import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .asymmetric import AsymmetricConvergenceError, solve_asymmetric
from .model import MASS, Grid, bonn
from .reporting import mesons, metadata, write_json
from .solver import Settings


def _predict(previous: list[dict], delta: float, initial: tuple[float, float]):
    if not previous:
        return initial, None
    mirror = next((row for row in previous if abs(row["delta"] + delta) < 1e-12), None)
    if mirror is not None:
        # Reuse only a seed. Both field equations and the energy are recomputed.
        return (mirror["proton_mass_mev"], mirror["neutron_mass_mev"]), None
    close = sorted(previous, key=lambda x: abs(x["delta"] - delta))
    initial = close[0]["neutron_mass_mev"], close[0]["proton_mass_mev"]
    if len(close) >= 3:
        coordinates = np.array([x["delta"] - delta for x in close[:3]])
        values = np.array([[x["neutron_mass_mev"], x["proton_mass_mev"]] for x in close[:3]])
        predicted = np.polynomial.polynomial.polyfit(coordinates, values, 2)[0]
        if np.isfinite(predicted).all() and np.all((predicted > 0) & (predicted <= MASS)):
            initial = tuple(predicted)
    trace = close[0]["history"][-5:]
    inverse = None
    if len(trace) >= 3:
        steps = np.diff(np.array([x["masses_mev"] for x in trace]), axis=0)
        changes = np.diff(np.array([x["residuals_mev"] for x in trace]), axis=0)
        take = np.max(abs(changes), axis=1) > 1e-7
        if np.count_nonzero(take) >= 2 and np.linalg.cond(changes[take]) < 1e6:
            candidate = np.linalg.lstsq(changes[take], steps[take], rcond=1e-8)[0].T
            if np.isfinite(candidate).all() and np.max(abs(candidate)) < 10:
                inverse = candidate
    return initial, inverse


def scan_compositions(
    density: float,
    compositions: list[float],
    potential: str,
    grid: Grid,
    settings: Settings,
    output: Path,
    resume: bool = False,
) -> tuple[dict, bool]:
    """Solve compositions at fixed rho (fm^-3), checkpointing all MeV outputs."""
    bonn(potential)
    if not np.isfinite(density) or density <= 0 or not compositions:
        raise ValueError("require a positive finite density and at least one composition")
    if not np.isfinite(compositions).all() or any(abs(d) >= 1 for d in compositions):
        raise ValueError("all compositions must satisfy finite |delta| < 1")
    compositions = list(dict.fromkeys(compositions))
    record = metadata("asymmetric")
    record["method"] = (
        "Two-species positive-energy Bonn DBHF; independent reference-spectrum fields"
    )
    record["units"] = {
        **record["units"],
        "delta": ["delta", "1"],
        "neutron_mass_mev": ["M_n*", "MeV"],
        "proton_mass_mev": ["M_p*", "MeV"],
    }
    record["mesons"] = mesons([potential])
    record["environment"]["numexpr"] = version("numexpr")
    record["samples"] = []
    if resume and output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved.get("kind") != "asymmetric":
            raise ValueError("resume requires an asymmetric scan file")
        for row in saved["samples"]:
            if (
                row["density_fm3"] != density
                or row["potential"] != potential
                or row["grid"] != asdict(grid)
                or row["settings"] != asdict(settings)
            ):
                raise ValueError(
                    "resume file has incompatible density, potential, grid or settings"
                )
        record = {**record, **saved}
        record["units"] = {
            **metadata("asymmetric")["units"],
            **record.get("units", {}),
            "delta": ["delta", "1"],
            "neutron_mass_mev": ["M_n*", "MeV"],
            "proton_mass_mev": ["M_p*", "MeV"],
        }
        record.setdefault("mesons", mesons([potential]))
        record["environment"].setdefault("numexpr", version("numexpr"))
    initial = (settings.initial_mass_ratio * MASS, settings.initial_mass_ratio * MASS)
    for delta in compositions:
        existing = [
            x for x in record["samples"] if x["delta"] == delta and x["status"] == "converged"
        ]
        if existing:
            continue
        previous = [x for x in record["samples"] if x["status"] == "converged"]
        initial, inverse = _predict(previous, delta, initial)
        start = time.perf_counter()
        try:
            result = solve_asymmetric(
                density, delta, potential, grid, settings, initial, inverse
            )
            row = {
                "status": "converged",
                **asdict(result),
                "runtime_seconds": time.perf_counter() - start,
            }
            initial = result.neutron_mass_mev, result.proton_mass_mev
            print(
                f"delta={delta:+.3f}: E/A={result.energy_mev:+.10f} MeV; "
                f"Mn*={result.neutron_mass_mev:.7f}, Mp*={result.proton_mass_mev:.7f} MeV; "
                f"residual={result.field_residual_mev:.2g}; {len(result.history)} iterations; "
                f"{row['runtime_seconds']:.2f}s",
                flush=True,
            )
        except (AsymmetricConvergenceError, ArithmeticError, np.linalg.LinAlgError) as error:
            history = json.loads(
                json.dumps(getattr(error, "history", [])), parse_constant=lambda _: None
            )
            row = dict(
                status="failed",
                density_fm3=density,
                delta=delta,
                potential=potential,
                grid=asdict(grid),
                settings=asdict(settings),
                error=str(error),
                history=history,
                runtime_seconds=time.perf_counter() - start,
            )
            print(f"delta={delta:+.3f}: FAILED: {error}", flush=True)
        record["samples"] = [x for x in record["samples"] if x["delta"] != delta] + [row]
        write_json(output, record)
    success = all(
        row["status"] == "converged"
        for row in record["samples"]
        if row["delta"] in compositions
    )
    return record, success
