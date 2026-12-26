"""Static figures generated from saved calculation records, not from live solver state."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

_INK = "#16283e"
_GRAY = "#59677a"
_LINE = "#dde4ec"
_MODEL = "#007880"
_PAPER = "#8191a3"
_ACCENT = "#a34a30"


def _setup(ax, title: str, ylabel: str, xlabel: str = r"$k_F$ (fm$^{-1}$)") -> None:
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=_LINE, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def _title(fig: Figure, rows: list[dict], record: dict) -> None:
    representative = rows[0]
    grid, settings = representative["grid"], representative["settings"]
    p = representative["potential"]
    tables = {"A": "7", "B": "3", "C": "8"}
    line = (
        f"Bonn {p}  /  positive-energy DBHF  /  "
        rf"$J_{{\max}}={grid['j_max']}$  /  $k_{{\max}}={grid['k_max'] / 1000:g}$ GeV"
        rf"  /  fit at $({settings['fit_low']:g},\,{settings['fit_high']:g})k_F$"
    )
    if settings.get("angle_average_start"):
        line += "  /  averaged starting energy"
    fig.text(0.05, 0.953, "Symmetric nuclear matter", weight="bold", fontsize=20, color=_INK)
    fig.text(0.05, 0.914, line, fontsize=10.5, color=_GRAY)
    table = tables[p]
    study = " and 4" if any("table4_waves_mev" in row for row in rows) else ""
    fig.text(
        0.05,
        0.024,
        f"Reference: Brockmann & Machleidt, Table {table}{study}. "
        "Paper markers are tabulated values; lines guide the eye.",
        fontsize=9,
        color=_GRAY,
    )
    if record.get("saturation") is not None:
        s = record["saturation"]
        fig.text(
            0.95,
            0.953,
            rf"LOCAL FIT   $k_F={s['kf_fm_inv']:.3f}$ fm$^{{-1}}$"
            rf"   |   $\mathcal{{E}}/A={s['energy_mev']:.2f}$ MeV",
            ha="right",
            va="center",
            fontsize=9.5,
            color=_MODEL,
        )


def _curve(
    ax,
    rows: list[dict],
    key: str,
    reference: list[dict],
    color: str = _MODEL,
    label: str = "Calculated",
    paper_legend: str = "Paper",
) -> None:
    ax.plot(
        [x["kf_fm_inv"] for x in rows],
        [x[key] for x in rows],
        "o-",
        color=color,
        linewidth=1.85,
        markersize=4.2,
        label=label,
        zorder=4,
    )
    if reference:
        ax.plot(
            [x["kf_fm_inv"] for x in reference],
            [x[key] for x in reference],
            "s--",
            color=_PAPER,
            linewidth=1.1,
            markersize=4.0,
            markerfacecolor="white",
            label=paper_legend,
            zorder=3,
        )


def _waves(ax, rows: list[dict]) -> None:
    candidate = min(
        (x for x in rows if "table4_waves_mev" in x),
        key=lambda r: abs(r["kf_fm_inv"] - 1.35),
        default=None,
    )
    ax.axvline(0, color=_LINE)
    if candidate is not None:
        keys = list(candidate["table4_waves_mev"])
        values = candidate["table4_waves_mev"]
        ref = candidate["paper"]["waves_mev"]
        x = np.arange(len(keys))
        ax.barh(
            x + 0.17, [values[k] for k in keys], height=0.32, color=_MODEL, label="Calculated"
        )
        ax.barh(x - 0.17, [ref[k] for k in keys], height=0.32, color=_PAPER, label="Paper")
    else:
        candidate = min(rows, key=lambda r: abs(r["kf_fm_inv"] - 1.35))
        values = candidate["waves_mev"]
        keys = sorted(values, key=lambda k: -abs(values[k]))[:12]
        x = np.arange(len(keys))
        ax.barh(x, [values[k] for k in keys], height=0.6, color=_MODEL, label="Calculated")
    labels = [
        r"$J\geq 4$" if name == "J>=4" else rf"${{}}^{name[0]}{name[1]}_{{{name[2:]}}}$"
        for name in keys
    ]
    ax.set_yticks(x, labels)
    ax.invert_yaxis()
    _setup(
        ax,
        rf"Partial waves at $k_F={candidate['kf_fm_inv']:g}$ fm$^{{-1}}$",
        "",
        r"Contribution to $V/A$ (MeV)",
    )
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=_LINE, linewidth=0.8)
    ax.legend(loc="lower right", ncols=1, fontsize=8.5)


def _sensitivity(ax, record: dict, rows: list[dict]) -> None:
    alternatives = [r for r in record.get("sensitivity", []) if "delta_to_default" in r]
    if not alternatives:
        _setup(ax, "Numerical convergence", r"Scalar field mismatch (MeV)")
        ax.semilogy(
            [r["kf_fm_inv"] for r in rows],
            [max(1e-14, r["field_residual_mev"]) for r in rows],
            "o-",
            color=_MODEL,
        )
        return
    short = {
        "radial and hole grid": "Radial + hole mesh",
        "partial wave cutoff": "Partial waves",
        "upper momentum and tail grid": "UV limit + tail mesh",
        "field tolerance": "Field tolerance",
        "two fit momenta": "Fit momenta",
        "angle-averaged start": "Averaged start",
    }
    labels = [short.get(r["study"], r["study"]) for r in alternatives]
    values = [r["delta_to_default"]["energy_mev"] for r in alternatives]
    x = np.arange(len(labels))
    ax.barh(
        x,
        values,
        height=0.52,
        color=[
            _ACCENT if label in ("Fit momenta", "Averaged start") else _MODEL
            for label in labels
        ],
    )
    ax.set_yticks(x, labels, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.invert_yaxis()
    ax.axvline(0, color=_GRAY, linewidth=0.7)
    _setup(
        ax,
        r"Sensitivity at $k_F=1.35$ fm$^{-1}$",
        "",
        r"$\Delta(\mathcal{E}/A)$ to default (MeV)",
    )
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=_LINE, linewidth=0.8)


def plot_result(source: Path, target: Path) -> None:
    """Plot EOS, self-energies, partial waves, and sensitivity/differences to a PNG or PDF."""
    if source.resolve() == target.resolve():
        raise ValueError("plot output cannot overwrite the input data")
    record = json.loads(source.read_text(encoding="utf-8"))
    rows = sorted(
        (r for r in record.get("eos", []) if r["status"] == "converged"),
        key=lambda row: row["kf_fm_inv"],
    )
    if not rows:
        raise ValueError("no converged nuclear matter rows to plot")
    potential = rows[0]["potential"]
    low, high = rows[0]["kf_fm_inv"], rows[-1]["kf_fm_inv"]
    pad = max((high - low) * 0.03, 0.06 if high == low else 1e-9)
    reference = [
        r
        for r in record.get("paper_eos", {}).get(potential, [])
        if low - pad <= r["kf_fm_inv"] <= high + pad
    ]
    if not reference:
        reference = [r["paper"] for r in rows if "paper" in r]
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": _INK,
        "axes.labelcolor": _INK,
        "axes.titleweight": "bold",
        "axes.edgecolor": _PAPER,
        "xtick.color": _GRAY,
        "ytick.color": _GRAY,
        "legend.frameon": False,
        "axes.formatter.useoffset": False,
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(11.6, 10.0), facecolor="white")
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 2)
        fig.subplots_adjust(
            left=0.16, right=0.955, top=0.86, bottom=0.09, hspace=0.58, wspace=0.38
        )
        _title(fig, rows, record)
        ax = axes[0, 0]
        _setup(ax, "Binding curve", r"$\mathcal{E}/A$ (MeV)")
        _curve(ax, rows, "energy_mev", reference)
        ax.legend(loc="best")
        ax = axes[0, 1]
        _setup(ax, "Energy difference at tabulated densities", r"Calculated $-$ paper (MeV)")
        matched = [r for r in rows if "delta" in r]
        ax.axhline(0, color=_PAPER, linewidth=0.9)
        ax.plot(
            [r["kf_fm_inv"] for r in matched],
            [r["delta"]["energy_mev"] for r in matched],
            "o-",
            color=_ACCENT,
            markersize=4.2,
        )
        if not matched:
            ax.text(0.5, 0.5, "No exact matches", ha="center", transform=ax.transAxes)
        ax = axes[1, 0]
        _setup(ax, "Effective Dirac mass", r"$\tilde M/M$")
        _curve(ax, rows, "mass_ratio", reference)
        ax = axes[1, 1]
        _setup(ax, "Scalar and vector fields", "Self-energy (MeV)")
        _curve(ax, rows, "scalar_mev", reference, label=r"$U_S$", paper_legend="Paper fields")
        _curve(
            ax,
            rows,
            "vector_mev",
            reference,
            color=_ACCENT,
            label=r"$U_V$",
            paper_legend="_skip",
        )
        ax.legend(loc="best", fontsize=8.5)
        _waves(axes[2, 0], rows)
        _sensitivity(axes[2, 1], record, rows)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=170)
