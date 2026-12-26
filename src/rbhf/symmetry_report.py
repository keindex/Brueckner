"""Saved coefficient diagnostics, scalar CSV and reproducible stability plots."""

import csv
import json
from pathlib import Path

from .reporting import metadata, write_json
from .symmetry import ORDERS, analyze_samples


def plot_symmetry(analysis: dict, comparison: dict | None, destination: Path) -> None:
    """Plot finite-window MeV coefficients versus window, distinguishing grids."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    datasets = [(analysis, analysis.get("grid_label", "primary"), "-", "o")]
    if comparison is not None:
        datasets.append((comparison, comparison.get("grid_label", "comparison"), "--", "s"))
    colors = {6: "#8a929b", 8: "#2d6a8d", 10: "#c16832"}
    for axis, order in zip(axes, ORDERS, strict=True):
        for data, label, style, marker in datasets:
            for degree in (6, 8, 10):
                rows = [x for x in data["fits"] if x["degree"] == degree]
                if rows:
                    axis.plot(
                        [x["window"] for x in rows],
                        [x["parameters"][f"S{order}_mev"] for x in rows],
                        style,
                        marker=marker,
                        markerfacecolor=colors[degree] if marker == "o" else "white",
                        ms=5,
                        color=colors[degree],
                        label=f"{label}, degree {degree}",
                    )
        axis.set_xlabel("Maximum |delta| in fit")
        axis.set_ylabel(f"Finite-window S{order} (MeV)")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.suptitle(
        f"Bonn {analysis['potential']}, rho={analysis['density_fm3']:.3f} fm^-3 | "
        "Fit diagnostics; Taylor-coefficient convergence checked separately",
        fontsize=11,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def write_analysis(
    source: Path,
    destination: Path,
    comparison: Path | None = None,
    tolerance_comparison: Path | None = None,
    csv_path: Path | None = None,
    plot_path: Path | None = None,
) -> dict:
    """Read fixed-density samples and write complete, explicitly qualified results."""
    inputs = [
        source,
        *([comparison] if comparison else []),
        *([tolerance_comparison] if tolerance_comparison else []),
    ]
    outputs = [
        destination,
        *([csv_path] if csv_path else []),
        *([plot_path] if plot_path else []),
    ]
    resolved = [x.resolve() for x in outputs]
    if len(set(resolved)) != len(resolved) or set(resolved).intersection(
        x.resolve() for x in inputs
    ):
        raise ValueError("analysis outputs must be distinct and cannot overwrite inputs")
    data = json.loads(source.read_text(encoding="utf-8"))
    other = json.loads(comparison.read_text(encoding="utf-8")) if comparison else None
    tighter = (
        json.loads(tolerance_comparison.read_text(encoding="utf-8"))
        if tolerance_comparison
        else None
    )
    if any(row.get("kind") != "asymmetric" for row in (data, other, tighter) if row):
        raise ValueError("symmetry extraction requires asymmetric scan files")
    analysis = analyze_samples(
        data["samples"],
        other["samples"] if other else None,
        tighter["samples"] if tighter else None,
    )
    record = metadata("symmetry")
    record["method"] = data["method"]
    record["units"] = {**record["units"], **{f"S{j}_mev": [f"S_{j}", "MeV"] for j in ORDERS}}
    record["source_files"] = dict(
        primary=str(source),
        comparison=str(comparison) if comparison else None,
        tolerance=str(tolerance_comparison) if tolerance_comparison else None,
    )
    record["analysis"] = analysis
    record["primary_grid"] = data["samples"][0]["grid"]
    record["comparison_grid"] = other["samples"][0]["grid"] if other else None
    record["tolerance_settings"] = tighter["samples"][0]["settings"] if tighter else None

    def grid_label(grid: dict) -> str:
        return f"Jmax={grid.get('j_max', '?')}, ns={grid.get('n_s', '?')}, nq={grid.get('n_q', '?')}"

    analysis["grid_label"] = grid_label(record["primary_grid"])
    write_json(destination, record)
    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "potential",
            "density_fm3",
            "order",
            "unit",
            "value_mev",
            "finite_window_estimate_mev",
            "status",
            "window_spread_mev",
            "grid_shift_mev",
            "tolerance_shift_mev",
            "target_mev",
            "parity_error_indicator_mev",
            "reasons",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            for order in ORDERS:
                row = analysis["coefficients"][f"S{order}_mev"]
                writer.writerow(
                    dict(
                        potential=analysis["potential"],
                        density_fm3=analysis["density_fm3"],
                        order=order,
                        unit="MeV",
                        **{**row, "reasons": "; ".join(row["reasons"])},
                    )
                )
    if plot_path:
        # Plot from saved records, so the figure is reproducible from these files.
        saved = json.loads(destination.read_text(encoding="utf-8"))["analysis"]
        compare_analysis = analyze_samples(other["samples"]) if other else None
        if compare_analysis is not None:
            compare_analysis["grid_label"] = grid_label(record["comparison_grid"])
        plot_symmetry(saved, compare_analysis, plot_path)
    return record
