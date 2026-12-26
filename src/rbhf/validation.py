"""Reproducible calculations against Tables 2–5, 7 and 8 with mesh sensitivity checks."""

from collections.abc import Callable
from dataclasses import replace

from .model import Grid
from .reporting import saturation, vacuum_record
from .solver import Settings

BENCHMARK_KF = 1.35
EOS_KF = (1.0, 1.1, 1.2, 1.25, 1.275, 1.3, 1.325, 1.35, 1.375, 1.4, 1.45, 1.5, 1.6)


def validate(point: Callable[[float, str, Grid, Settings], dict]) -> dict:
    """Compute vacuum, EOS, saturation, and numerical sensitivity from the same solver."""
    vacuum = [vacuum_record(p) for p in "ABC"]
    grid, settings = Grid(), Settings()
    eos = [point(kf, "B", grid, settings) for kf in EOS_KF]
    anchor = next(row for row in eos if row["kf_fm_inv"] == BENCHMARK_KF)
    central = [
        point(BENCHMARK_KF, "A", grid, settings),
        anchor,
        point(BENCHMARK_KF, "C", grid, settings),
    ]
    studies = (
        ("radial and hole grid", replace(grid, n_k=12, n_s=12, n_q=10, n_t=4), settings),
        ("partial wave cutoff", replace(grid, j_max=10), settings),
        (
            "upper momentum and tail grid",
            replace(grid, k_max=40000, n_tail=64, n_theta=96),
            settings,
        ),
        ("field tolerance", grid, replace(settings, tolerance=1e-5)),
        ("two fit momenta", grid, replace(settings, fit_low=0.5)),
        ("angle-averaged start", grid, replace(settings, angle_average_start=True)),
    )
    sensitivity = [{"study": "default", **anchor}]
    for label, mesh, solver in studies:
        row = point(BENCHMARK_KF, "B", mesh, solver)
        record = {"study": label, **row}
        if row["status"] == anchor["status"] == "converged":
            record["delta_to_default"] = {
                key: row[key] - anchor[key]
                for key in ("energy_mev", "scalar_mev", "vector_mev", "mass_ratio")
            }
        sensitivity.append(record)
    main_ok = anchor["status"] == "converged"
    checks = {
        "vacuum_within_0.003_fm": all(
            abs(x) < 0.003 for r in vacuum for x in r["delta"].values()
        ),
        "bonn_b_anchor_energy_within_1_mev": main_ok and abs(anchor["delta"]["energy_mev"]) < 1,
        "bonn_b_anchor_fields_within_20_mev": main_ok
        and max(abs(anchor["delta"]["scalar_mev"]), abs(anchor["delta"]["vector_mev"])) < 20,
        "all_points_converged": all(
            row["status"] == "converged" for row in eos + central + sensitivity
        ),
        "bonn_b_anchor_mesh_stable_to_0.1_mev": all(
            abs(r.get("delta_to_default", {}).get("energy_mev", float("inf"))) < 0.1
            for r in sensitivity[1:4]
        ),
    }
    return {
        "vacuum": vacuum,
        "eos": eos,
        "anchor_points": central,
        "saturation": saturation(eos),
        "sensitivity": sensitivity,
        "checks": checks,
    }
