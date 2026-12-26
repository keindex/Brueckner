"""Compare saved RBHF calculations to the independent Wang v1 reference record."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .checks import ROOT
from .eos import TARGETS
from .reference import ENERGY, FIELDS, PAPER, TABLE_KEYS, references
from .solver import save

TABLE_LIMITS = dict(zip(TABLE_KEYS, (0.01, 0.5, 30.0, 0.03), strict=True))
CURVE_LIMITS = {ENERGY: 0.5, **dict(zip(FIELDS, (20.0, 20.0, 10.0), strict=True))}
KF = "kf_fm_inv"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def _values(sat: dict) -> dict | None:
    if not sat.get("fit") or "mass_at_minimum" not in sat:
        return None
    return {**{k: sat["fit"][k] for k in TABLE_KEYS}, "mass_ratio": sat["mass_at_minimum"]}


def compare_table(scans: dict, table: dict) -> dict:
    """Compare Eq. (22) and Table I; distinguish grid/fit stability from agreement."""
    result = {}
    for name, published in table.items():
        base, check, coarse = [
            scans[run][name]["saturation"] for run in ("refined", "check", "paper")
        ]
        a, b = _values(base), _values(check)
        if a is None or b is None:
            raise ValueError(f"Bonn {name}: missing independent minimum check")
        delta = {key: a[key] - published[key] for key in TABLE_KEYS}
        change = {key: b[key] - a[key] for key in TABLE_KEYS}
        stable = {
            key: base["stable"][key]
            and check["stable"][key]
            and abs(change[key]) < TARGETS[key]
            for key in TABLE_KEYS
        }
        stable[ENERGY] &= all(
            abs(r["energy_check_mev"]) < TARGETS[ENERGY] for r in (base, check)
        )
        result[name] = {
            "reference": published,
            "calculated": a,
            "kf_at_minimum_fm_inv": base["fit"][KF],
            "difference": delta,
            "check": b,
            "paper_count_diagnostic": _values(coarse),
            "check_minus_refined": change,
            "window_spread": base["spread"],
            "energy_check_mev": base["energy_check_mev"],
            "stable": stable,
            "within_limit": {key: abs(delta[key]) <= TABLE_LIMITS[key] for key in TABLE_KEYS},
            "within_0.2_mev": abs(delta[ENERGY]) <= 0.2,
        }
    return result


def deviations(pairs: list[dict], limit: float | None = None) -> dict:
    """Return signed deviations, RMSE and maximum absolute error in MeV; keep gaps."""
    values = []
    for row in pairs:
        if row["calculated_mev"] is not None:
            row["difference_mev"] = row["calculated_mev"] - row["reference_mev"]
            values.append(row["difference_mev"])
    rms = float(np.sqrt(np.mean(np.square(values)))) if values else None
    return {
        "samples": pairs,
        "count": len(values),
        "requested": len(pairs),
        "rmse_mev": rms,
        "max_abs_mev": max(map(abs, values), default=None),
        "limit_mev": limit,
        "within_limit_on_available_points": rms <= limit
        if rms is not None and limit is not None
        else None,
    }


def compare_curves(figures: dict, eos: list[dict], profile: dict, pes: list[dict]) -> dict:
    """Match red curves only at shared abscissae, and visible gray edges to complete PES bands."""
    main = {row[KF]: row for row in eos}
    envelopes = {row[KF]: row["envelope"] for row in pes}
    results = {}
    for name, fig in figures.items():
        fields = {}
        for key, curve in fig["curves"].items():
            pairs = []
            edges = {"lo": [], "hi": []}
            pos = FIELDS.index(key) if key != ENERGY else None
            if name == "fig2":
                interp = PchipInterpolator(
                    profile["p_over_kf"], profile["fields_mev"][pos], extrapolate=False
                )
            for row in curve:
                x = row["x"]
                # Uniform kF sampling, not weighted toward the additional fitted minimum points.
                if name == "fig2":
                    keep = 0 < x < 1
                    value = float(interp(x))
                else:
                    keep = round(100 * x) % 5 == 0 or x == 1.78
                    sample = main.get(x, {})
                    value = None
                    if sample.get("status") == "converged":
                        value = (
                            sample[ENERGY] if key == ENERGY else sample["fermi_fields_mev"][pos]
                        )
                if keep:
                    pairs.append(
                        {
                            "x": x,
                            "reference_mev": row["value_mev"],
                            "calculated_mev": value,
                            "readout_scale_mev": row["readout_scale_mev"],
                        }
                    )
                kf = 1.35 if name == "fig2" else x
                if "band_mev" in row and kf in envelopes:
                    band = envelopes[kf][key]
                    for edge, ref in zip(edges, row["band_mev"], strict=True):
                        edges[edge].append(
                            {
                                "x": x,
                                "reference_mev": ref,
                                "calculated_mev": band[edge] if band else None,
                            }
                        )
            stats = deviations(pairs, CURVE_LIMITS[key])
            if edges["lo"]:
                stats["visible_PES_edges"] = {k: deviations(v) for k, v in edges.items()}
            fields[key] = stats
        results[name] = fields
    return results


def _pes_report(pes: dict, text: dict) -> dict:
    profiles = {p[KF]: p["envelope"] for p in pes["profiles"]}

    def width(kf, key):
        band = profiles[kf][key]
        return band["width"] if band else None

    numbers = {
        "fig2_widths_mev_approx": [width(1.35, k) for k in FIELDS[:2]],
        "fig3_widths_mev_at_1.14": [width(1.14, k) for k in FIELDS[:2]],
        "fig4_width_mev_at_1.10": width(1.1, ENERGY),
        "K_range_mev": pes["K_range_mev"],
    }
    return {
        "reference": text,
        "calculated": numbers,
        "stable_K_count": pes["stable_K_count"],
        "incomplete": {str(x): p["count"] for x, p in profiles.items() if not p["complete"]},
        "profiles": pes["profiles"],
        "details": "pes/pes.json",
    }


def _validate_inputs(directory: Path, scans: dict, profile: dict) -> None:
    # A scan file is not self-contained. Do not plot a mixture of old and new checkpoints.
    expected = {
        "paper": 24,
        "refined": 84,
        "check": 96,
        "high-density-check": 96,
        "dense": 120,
        "unoccupied": 84,
    }
    for label, series in scans.items():
        for name, entry in series.items():
            for row in entry["points"]:
                raw = _load(directory / label / row["file"])
                if (
                    raw["paper"] != "2103.12960v1"
                    or raw["potential"] != name
                    or raw[KF] != row[KF]
                    or raw["status"] != row["status"]
                    or raw.get(ENERGY) != row.get(ENERGY)
                    or raw["settings"]["occupied"] != (label != "unoccupied")
                    or raw["mesh"]["momentum"] != expected[label]
                ):
                    raise ValueError(f"{label}: incompatible result {row['file']}")
    if not any(r[KF] == 1.35 for r in scans["refined"]["A"]["points"]):
        raise ValueError("missing Fig. 2 density in refined scan")
    for label, n in (("pes", 84), ("pes-check", 96)):
        if not (directory / label / "pes.json").exists():
            continue
        for point in _load(directory / label / "pes.json")["profiles"]:
            raw = _load(directory / label / f"pes-{point[KF]:.4f}.json")
            if (
                raw["potential"] != "A"
                or raw["mesh"]["momentum"] != n
                or raw["sampling"] != profile["sampling"]
                or raw["mesons"] != profile["mesons"]
                or raw["envelope"] != point["envelope"]
                or raw[KF] != point[KF]
            ):
                raise ValueError(f"{label}: incompatible control at {point[KF]}")


def _scan_info(directory: Path, data: dict) -> dict:
    diagnostics = {}
    for name, series in data.items():
        rows = series["points"]
        valid = [r for r in rows if r["status"] == "converged"]
        failed = []
        for r in rows:
            if r["status"] != "converged":
                history = _load(directory / r["file"])["history"]
                failed.append(
                    {
                        KF: r[KF],
                        "error": r["error"],
                        "iterations": len(history),
                        "last_residual_mev": history[-1]["residual_mev"] if history else None,
                    }
                )
        diagnostics[name] = {
            "count": len(rows),
            "converged": len(valid),
            "failed": failed,
            "max_energy_difference_mev": max(
                (abs(r["energy_difference_mev"]) for r in valid), default=None
            ),
            "max_residual_mev": max((r["residual_mev"] for r in valid), default=None),
        }
    return diagnostics


def compare(directory: Path = ROOT, paper: Path = PAPER) -> dict:
    """Write comparison tables, pixel metadata and figures without rerunning the equations."""
    from .plot import plot_results

    reference = references(paper)
    scans = {
        run: _load(directory / run / "scan.json")
        for run in ("refined", "check", "paper", "unoccupied", "high-density-check")
    }
    if (directory / "dense/scan.json").exists():
        scans["dense"] = _load(directory / "dense/scan.json")
    eos = scans["refined"]["A"]["points"]
    profile = _load(directory / "refined" / "A-1.350000000.json")
    if profile["status"] != "converged" or not profile["settings"]["occupied"]:
        raise ValueError("missing converged occupied-branch profile for Fig. 2")
    _validate_inputs(directory, scans, profile)
    pes = _load(directory / "pes/pes.json")
    validation = _load(directory / "point/validation.json")
    table = compare_table(scans, reference["table"])
    curves = compare_curves(reference["figures"], eos, profile, pes["profiles"])
    controls = _pes_report(pes, reference["text_PES"])
    info = {label: _scan_info(directory / label, s) for label, s in scans.items()}
    kernel_passed = _load(directory / "kernel-checks.json")["passed"]
    data = {
        "source": reference["paper"],
        "status": "partial"
        if (
            not kernel_passed
            or not validation["refined_point_stable"]
            or not validation["traces_passed"]
            or any(
                not all(row["within_limit"].values()) or not all(row["stable"].values())
                for row in table.values()
            )
            or any(
                c["count"] != c["requested"] or not c["within_limit_on_available_points"]
                for fig in curves.values()
                for c in fig.values()
            )
            or controls["incomplete"]
            or not controls["calculated"]["K_range_mev"]
        )
        else "primary thresholds passed",
        "difference": "calculated minus v1",
        "reference_file": "reference.json",
        "table_columns": {
            k: {"symbol": s, "unit": u}
            for k, s, u in zip(
                TABLE_KEYS,
                ("rho_0", "E/A", "K_infinity", "M_D*/M"),
                ("fm^-3", "MeV", "MeV", "1"),
                strict=True,
            )
        },
        "numerical_limits": TARGETS,
        "agreement_limits": TABLE_LIMITS,
        "table_I": table,
        "figures": curves,
        "PES": controls,
        "scan_diagnostics": info,
        "kernel_passed": kernel_passed,
        "point_validation": validation,
        "configuration": {
            k: profile[k] for k in ("mesh", "sampling", "settings", "M_mev", "hbar_c_mev_fm")
        },
        "profile_A_1.35": {
            key: profile[key]
            for key in (
                "p_over_kf",
                "fields_mev",
                "field_order",
                "self_energies_mev",
                "self_energy_order",
                "kinetic_mev",
                "potential_mev",
                ENERGY,
                "spectrum_energy_mev",
                "mass_ratio",
                "fermi_fields_mev",
            )
        },
        "computed_points": {
            label: {n: series["points"] for n, series in scan.items()}
            for label, scan in scans.items()
        },
    }
    if (directory / "pes-check/pes.json").exists():
        extra = _load(directory / "pes-check/pes.json")
        data["PES_check"] = _pes_report(extra, reference["text_PES"])
        shifts = []
        k = "incompressibility_mev"
        for a, b in zip(pes["fits"], extra["fits"], strict=True):
            if a["pair"] != b["pair"]:
                raise ValueError("incompatible PES momentum pairs")
            if a["stable"][k] and b["stable"][k]:
                shifts.append({"pair": a["pair"], "delta_mev": b["fit"][k] - a["fit"][k]})
        data["PES_check"]["details"] = "pes-check/pes.json"
        data["PES_check"]["shift_K"] = shifts
        data["PES_check"]["stable_between_grids"] = sum(
            abs(r["delta_mev"]) < TARGETS[k] for r in shifts
        )
        if data["PES_check"]["stable_between_grids"] != len(pes["fits"]):
            data["status"] = "partial"
    if (directory / "trace-probes.json").exists():
        data["production_trace_probes"] = _load(directory / "trace-probes.json")
        if not all(case["passed"] for case in data["production_trace_probes"].values()):
            data["status"] = "partial"
    save(directory / "reference.json", reference)
    report = directory.parent / "key-quantities.wang-2021-v1.json"
    save(report, data)
    plot_results(report, directory)
    for name, row in table.items():
        print(
            "Bonn",
            name,
            "Table I:",
            row["calculated"],
            "difference:",
            row["difference"],
            "stable:",
            row["stable"],
            "within limits:",
            row["within_limit"],
        )
    for name, fig in curves.items():
        for key, series in fig.items():
            print(
                name,
                key,
                f"{series['count']}/{series['requested']}",
                "RMSE, max abs (MeV):",
                series["rmse_mev"],
                series["max_abs_mev"],
            )
    print("PES (MeV):", controls["calculated"], "incomplete counts:", controls["incomplete"])
    print("Result:", data["status"], report)
    return data
