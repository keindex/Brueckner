"""Compare the saved self-consistent Bonn B runs without rerunning the solver."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rbhf import Grid
from rbhf.reference import at_point

RESULTS = Path(__file__).resolve().parents[1] / "results"
CASES = (
    "key-quantities",
    "high-cutoff-150-from-default-bonn-b",
    "refined-bonn-b",
    "high-cutoff-60-bonn-b",
    "high-cutoff-100-bonn-b",
    "high-cutoff-150-n128-bonn-b",
    "high-cutoff-150-bonn-b",
    "high-cutoff-150-split-bonn-b",
)
MOMENTA = (1.35, 1.60)
WAVES = ("1P1", "1S0", "3P0", "3P1", "3S1")
COLORS = ("#007880", "#a34a30")
INK = "#16283e"


def comparison(kf: float) -> list[dict]:
    """Use the same tabulated momentum and the same potential in every comparison."""
    paper = at_point("B", kf)
    data = []
    for name in CASES:
        path = RESULTS / f"{name}.json"
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        matches = [r for r in record["eos"] if r["kf_fm_inv"] == kf and r["potential"] == "B"]
        if len(matches) != 1 or matches[0]["status"] != "converged":
            raise ValueError(f"Expected one converged Bonn B point at {kf} in {path}")
        row = matches[0]
        if row["paper"] != paper:
            raise ValueError(f"Inconsistent paper reference at {kf} in {path}")
        grid = Grid(**row["grid"])
        item = {
            "source": path.name,
            "kf_fm_inv": kf,
            "cutoff_gev": grid.k_max / 1000,
            "tail_split_gev": grid.tail_split / 1000 if grid.tail_split else None,
            "n_tail_upper": grid.n_tail_upper,
            **{
                k: row["grid"][k]
                for k in ("n_tail", "j_max", "n_k", "n_theta", "n_s", "n_q", "n_t")
            },
            "tolerance_mev": row["settings"]["tolerance"],
        }
        for key in (
            "energy_mev",
            "kinetic_mev",
            "potential_mev",
            "mass_ratio",
            "scalar_mev",
            "vector_mev",
        ):
            item[key] = row[key]
            item[f"paper_{key}"] = paper[key]
            item[f"delta_{key}"] = row[key] - paper[key]
        for wave in WAVES:
            key = f"wave_{wave}_mev"
            item[key] = row["table4_waves_mev"][wave]
            item[f"paper_{key}"] = paper["waves_mev"][wave]
            item[f"delta_{key}"] = item[key] - paper["waves_mev"][wave]
        for key in ("field_residual_mev", "linear_residual", "min_reciprocal_gain"):
            item[key] = row[key]
        data.append(item)
    for limit in (30, 100):
        (base,) = (r for r in data if r["cutoff_gev"] == limit)
        for item in data:
            item[f"shift_from_{limit}_gev_kev"] = 1000 * (
                item["energy_mev"] - base["energy_mev"]
            )
    return data


def paired_eos() -> list[dict]:
    """Verify the node-preserving extension and compare the same 13 Fermi momenta."""
    before, after = (
        json.loads((RESULTS / name).read_text(encoding="utf-8-sig"))
        for name in ("key-quantities.json", "high-cutoff-150-from-default-bonn-b-scan.json")
    )
    if (
        before["mesons"]["B"] != after["mesons"]["B"]
        or before["constants"] != after["constants"]
    ):
        raise ValueError("Physical inputs differ between scans")
    output = []
    for low, high in zip(before["eos"], after["eos"], strict=True):
        kf = low["kf_fm_inv"]
        grid = Grid(**low["grid"])
        extended = replace(
            grid, k_max=150000, tail_split=30000, n_tail=grid.n_tail + 32, n_tail_upper=32
        )
        if not (
            low["status"] == high["status"] == "converged"
            and low["potential"] == high["potential"] == "B"
            and kf == high["kf_fm_inv"]
            and grid.k_max == 30000
            and low["settings"] == high["settings"]
            and extended == Grid(**high["grid"])
        ):
            raise ValueError(f"Incompatible scans at kF={kf}")
        paper = at_point("B", kf).get("energy_mev")
        output.append(
            {
                "kf_fm_inv": kf,
                "energy_30_gev_mev": low["energy_mev"],
                "energy_150_gev_mev": high["energy_mev"],
                "shift_kev": 1000 * (high["energy_mev"] - low["energy_mev"]),
                "paper_energy_mev": paper,
                "delta_150_gev_mev": None if paper is None else high["energy_mev"] - paper,
            }
        )
    return output


def grid_label(row: dict) -> str:
    upper = row["n_tail_upper"]
    order = f"{row['n_tail'] - upper}+{upper}" if upper else str(row["n_tail"])
    return f"{row['cutoff_gev']:g} / {order}"


def plot(path: Path, series: list[list[dict]]) -> None:
    """Separate keV grid changes from MeV differences against Tables 3 and 4."""
    fig = Figure(figsize=(12, 8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, gridspec_kw={"height_ratios": [1.35, 1]})
    fig.subplots_adjust(
        left=0.117, right=0.965, top=0.83, bottom=0.15, hspace=0.53, wspace=0.32
    )
    fig.text(
        0.048,
        0.937,
        "Bonn B  /  High-momentum integration",
        color=INK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.048,
        0.894,
        "Upper panels show changes relative to 100 GeV (128 nodes). "
        "Lower panels compare 150 GeV (160 nodes, single interval) with the paper.",
        color="#516379",
        fontsize=10,
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(axis="x", color="#e1e7ec")
        ax.axvline(0, color="#8391a1", lw=0.9)
    for ax, group, kf, color in zip(axes[0], series, MOMENTA, COLORS, strict=True):
        shifts = [row["shift_from_100_gev_kev"] for row in group]
        y = np.arange(len(group))
        ax.set_title(rf"$k_F={kf:.2f}$ fm$^{{-1}}$", loc="left", color=color, weight="bold")
        ax.set_yticks(y, [grid_label(row) for row in group])
        ax.set_ylim(len(group) - 0.45, -0.55)
        ax.set_xlim(-0.37 * max(shifts), 1.29 * max(shifts))
        ax.hlines(y, 0, shifts, color=color, lw=1.8)
        for i, value in enumerate(shifts):
            ax.plot(
                value, i, marker="D" if group[i]["n_tail_upper"] else "o", color=color, ms=5
            )
            label = "reference" if group[i]["cutoff_gev"] == 100 else f"{value:+.4g}"
            negative = value < -1e-4
            ax.annotate(
                label,
                (value, i),
                xytext=(-7 if negative else 7, 0),
                ha="right" if negative else "left",
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        ax.set_xlabel(r"Change in $\mathcal{E}/A$ (keV)", color=INK)
    axes[0, 0].set_ylabel(r"$k_{\max}$ (GeV) / tail nodes", labelpad=8, color=INK)
    keys = ["delta_energy_mev", "delta_potential_mev", "delta_kinetic_mev"]
    wave_keys = [f"delta_wave_{w}_mev" for w in WAVES]
    wave_labels = [rf"${{}}^{{{w[0]}}}{w[1]}_{{{w[2]}}}$" for w in WAVES]
    for ax, fields, labels, title in (
        (axes[1, 0], keys, [r"$\mathcal{E}/A$", "$V/A$", "$T/A$"], "Energy components"),
        (axes[1, 1], wave_keys, wave_labels, "Partial waves"),
    ):
        y = np.arange(len(fields))
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11)
        for i, (group, color, kf) in enumerate(zip(series, COLORS, MOMENTA, strict=True)):
            (row,) = (
                r
                for r in group
                if r["cutoff_gev"] == 150 and r["n_tail"] == 160 and not r["n_tail_upper"]
            )
            bars = ax.barh(
                y + (i - 0.5) * 0.37,
                [row[key] for key in fields],
                height=0.32,
                color=color,
                label=rf"$k_F={kf:.2f}$ fm$^{{-1}}$",
            )
            ax.bar_label(bars, fmt="%+.3f", padding=4, color=INK, fontsize=8)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.margins(x=0.16)
        ax.set_xlabel("Calculated minus paper (MeV)", color=INK)
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.052),
        fontsize=10,
    )
    fig.text(
        0.048,
        0.024,
        "First two rows use J up to 8, others up to 10. Diamonds add 32 nodes while keeping "
        "the old grid.  /  Brockmann & Machleidt, Tables 3 and 4.",
        color="#516379",
        fontsize=9,
    )
    fig.savefig(path, dpi=160)


def write_table(name: str, rows: list[dict]) -> None:
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    series = [comparison(kf) for kf in MOMENTA]
    anchors = [row for group in series for row in group]
    scan = paired_eos()
    write_table("high-cutoff-comparison.csv", anchors)
    write_table("high-cutoff-eos-comparison.csv", scan)
    plot(RESULTS / "high-cutoff-comparison.png", series)
    for row in anchors:
        print(
            f"kF={row['kf_fm_inv']:.2f} fm^-1, {grid_label(row):>12}, "
            f"E/A={row['energy_mev']:+.9f} MeV, vs paper {row['delta_energy_mev']:+.6f} MeV, "
            f"vs 100 GeV {row['shift_from_100_gev_kev']:+.8g} keV"
        )
    largest = max(scan, key=lambda row: abs(row["shift_kev"]))
    print(
        f"Largest shift extending 30 to 150 GeV: {largest['shift_kev']:+.6f} keV "
        f"at kF={largest['kf_fm_inv']:.3f} fm^-1"
    )


if __name__ == "__main__":
    main()
