"""Offline, noninteractive plots derived only from the saved v1 comparison files."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .reference import ENERGY, FIELDS, TABLE_KEYS

INK = "#183446"
BLUE = "#0d628a"
RED = "#ba3a32"
GREEN = "#18836e"
LIGHT = "#cce8df"
GRAY = "#737e88"
GOLD = "#bc650b"
KF = "kf_fm_inv"
XLABEL = r"$k_F$  (fm$^{-1}$)"
FIELD_NAMES = (r"$U_S$", r"$U_0$", r"$U_V$")


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, weight="bold", pad=9)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(labelsize=9, colors=INK, length=3)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#adbac0")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ea", lw=0.7)


def _gaps(ax, points, xlim) -> None:
    failed = [p[KF] for p in points if p["status"] == "failed" and xlim[0] <= p[KF] <= xlim[1]]
    ax.scatter(
        failed,
        [0.98] * len(failed),
        marker="x",
        s=35,
        c=GOLD,
        zorder=7,
        transform=ax.get_xaxis_transform(),
        clip_on=False,
    )


def _curves(ax, panel: str, data: dict, ref: dict) -> None:
    points = data["computed_points"]["refined"]["A"]
    pes = data["PES"]["profiles"]
    profile = data["profile_A_1.35"]
    xlim = {"fig1": (1.04, 1.80), "fig2": (0, 1)}.get(panel, (1.095, 1.605))
    ylim = {
        "fig1": (-16.4, -0.8),
        "fig2": (-475, 423),
        "fig3": (-625, 575),
        "fig4": (-16.0, -10.8),
    }[panel]
    fields = panel in ("fig2", "fig3")
    title = {
        "fig1": "1   Equation of state",
        "fig2": r"2   Single-particle fields at $k_F=1.35$ fm$^{-1}$",
        "fig3": "3   Fields at the Fermi surface",
        "fig4": "4   Energy and two-momentum spread",
    }[panel]
    _style(
        ax,
        title,
        r"$p/k_F$" if panel == "fig2" else XLABEL,
        "Field  (MeV)" if fields else r"$E/A$  (MeV)",
    )
    ax.set(xlim=xlim, ylim=ylim)
    if panel != "fig2":
        _gaps(ax, points, xlim)
    for i, key in enumerate(FIELDS if fields else (ENERGY,)):
        curve = ref[panel]["curves"][key]
        x = np.array([r["x"] for r in curve])
        red = [r["value_mev"] for r in curve]
        ax.plot(x, red, color=RED, lw=1.35, ls=(0, (4, 2)), zorder=4)
        if panel == "fig2":
            p = np.array(profile["p_over_kf"])
            y = np.array(profile["fields_mev"][i])
        else:
            selection = [r for r in points if xlim[0] <= r[KF] <= xlim[1]]
            p = np.array([r[KF] for r in selection])
            y = np.array(
                [
                    r["fermi_fields_mev"][i]
                    if fields and r["status"] == "converged"
                    else r.get(ENERGY, np.nan)
                    for r in selection
                ]
            )
        # High-density rows after the failed interval are diagnostics, not a continuation.
        ax.plot(p, np.where(p < 1.7, y, np.nan), ".-", color=BLUE, lw=2.0, ms=4, zorder=3)
        if panel == "fig1":
            ax.scatter(
                p[p >= 1.7], y[p >= 1.7], s=35, edgecolors=BLUE, facecolors="white", zorder=5
            )
            controls = data["computed_points"]["unoccupied"]["A"]
            ax.scatter(
                [r[KF] for r in controls],
                [r.get(ENERGY, np.nan) for r in controls],
                color=GRAY,
                s=27,
                marker="^",
                zorder=6,
            )
        if fields:
            j = 4 if panel == "fig2" else 1
            dy = [-16, 10, 8][i] if panel == "fig2" else [19, 23, 8][i]
            ax.annotate(
                FIELD_NAMES[i],
                (p[j], y[j]),
                xytext=(0, dy),
                textcoords="offset points",
                color=INK,
                weight="bold",
                fontsize=11,
            )
        if key == FIELDS[-1] or panel == "fig1":
            continue
        if panel == "fig2":
            band = next(r for r in pes if r[KF] == 1.35)["envelope"][key]
            px, bands = np.array([0.0, 1.0]), [band, band]
        else:
            px = np.array([r[KF] for r in pes])
            bands = [r["envelope"][key] for r in pes]
        lo, hi = np.array([[b["lo"], b["hi"]] if b else [np.nan, np.nan] for b in bands]).T
        ax.fill_between(px, lo, hi, color=LIGHT, zorder=1)
        for boundary in (lo, hi):
            ax.plot(px, boundary, color=GREEN, lw=0.85, zorder=2)
        for edge in (0, 1):
            visible = [r.get("band_mev", [np.nan, np.nan])[edge] for r in curve]
            ax.plot(x, visible, ".", ms=2.3, color=GRAY, zorder=2)
    if fields:
        label = " / ".join(f"{c['rmse_mev']:.1f}" for c in data["figures"][panel].values())
        text = rf"RMSE  ($U_S,U_0,U_V$):  {label} MeV"
        position = (0.985, 0.375)
    else:
        stats = data["figures"][panel][ENERGY]
        text = f"RMSE  {stats['rmse_mev']:.2f} MeV   |   {stats['count']}/{stats['requested']} points"
        position = (0.035, 0.87) if panel == "fig1" else (0.5, 0.87)
    ax.text(
        *position,
        text,
        transform=ax.transAxes,
        fontsize=9,
        color=INK,
        ha="right" if fields else "left",
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=2),
    )


def _table(ax, data):
    ax.axis("off")
    cols = [
        "Table I",
        r"$\rho_0$  (fm$^{-3}$)",
        r"$E/A$  (MeV)",
        r"$K_\infty$  (MeV)",
        r"$M_D^*/M$",
    ]
    rows = []
    for name, r in data["table_I"].items():
        cells = [f"Bonn {name}"]
        for key, n in zip(TABLE_KEYS, (4, 3, 1, 4), strict=True):
            cells.append(f"{r['calculated'][key]:.{n}f}  ({r['difference'][key]:+.{n}f})")
        rows.append(cells)
    panel = ax.table(
        cellText=rows,
        colLabels=cols,
        cellLoc="center",
        bbox=(0, 0.04, 1, 0.91),
        colWidths=[0.12, 0.23, 0.22, 0.21, 0.22],
    )
    panel.auto_set_font_size(False)
    for (i, j), cell in panel.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if i == 0 else ("#e9f0f3" if i % 2 else "#f5f8f9"))
        color = "white" if i == 0 else INK
        if (
            i
            and j
            and not list(data["table_I"].values())[i - 1]["within_limit"][TABLE_KEYS[j - 1]]
        ):
            color = RED
        cell.set_text_props(
            color=color, fontsize=10, weight="bold" if not i or not j else "normal"
        )


def _diagnostics(data, directory):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.3))
    fig.subplots_adjust(
        left=0.08, right=0.975, top=0.865, bottom=0.09, hspace=0.44, wspace=0.22
    )
    fig.suptitle(
        "Numerical checks   /   Full Dirac space and PES controls",
        x=0.06,
        y=0.965,
        ha="left",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    ax = axes[0, 0]
    _style(ax, r"Intermediate mesh at $k_F=1.35$ fm$^{-1}$", "Radial nodes", r"$E/A$  (MeV)")
    checks = data["point_validation"]["grid_checks"]
    for names, orders, label, col in [
        (["paper", "intermediate36"], [24, 36], "Rational tail / 12 angles", GOLD),
        (
            [f"finite{n}" for n in (60, 72, 84, 96)],
            [60, 72, 84, 96],
            "Log tail / 64 angles",
            BLUE,
        ),
    ]:
        ax.plot(
            orders, [checks[k].get(ENERGY, np.nan) for k in names], "o-", label=label, color=col
        )
    high = checks["finite84-upper"]["energy_shift_mev"] * 1000
    ax.text(
        0.97,
        0.47,
        f"30 to 150 GeV:  {high:+.4f} keV",
        transform=ax.transAxes,
        ha="right",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax = axes[0, 1]
    _style(ax, "High density: separate grids, no continuation", XLABEL, r"$E/A$  (MeV)")
    for run, col, mark, label in [
        ("refined", BLUE, "o", "84"),
        ("high-density-check", GOLD, "s", "96"),
        ("dense", GREEN, "^", "120"),
    ]:
        if run not in data["computed_points"]:
            continue
        pts = [r for r in data["computed_points"][run]["A"] if r[KF] >= 1.45]
        ax.plot(
            [r[KF] for r in pts],
            [r.get(ENERGY, np.nan) for r in pts],
            ls="none",
            marker=mark,
            color=col,
            ms=5,
            mfc="white",
            label=label + " nodes",
        )
    series = data["figures"]["fig1"][ENERGY]["samples"]
    ax.plot(
        [r["x"] for r in series],
        [r["reference_mev"] for r in series],
        ls="--",
        color=RED,
        label="v1",
    )
    ax.set_xlim(1.44, 1.8)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax = axes[1, 0]
    _style(ax, "Saturation: change from 84 to 96 nodes", "Grid shift / stability threshold", "")
    for offset, (name, r) in enumerate(data["table_I"].items()):
        ax.barh(
            np.arange(4) + 0.23 * (offset - 1),
            [r["check_minus_refined"][k] / data["numerical_limits"][k] for k in TABLE_KEYS],
            height=0.2,
            label="Bonn " + name,
            color=(BLUE, GREEN, GOLD)[offset],
        )
    ax.set_yticks(range(4), [r"$\rho_0$", r"$E/A$", r"$K_\infty$", r"$M_D^*/M$"])
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlim(-1, 1)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax = axes[1, 1]
    _style(
        ax,
        "Positive-energy only: width of the 45-pair band",
        XLABEL,
        r"$\max(E/A)-\min(E/A)$  (MeV)",
    )
    for key, label, color in [("PES", "84 nodes", BLUE), ("PES_check", "96 nodes", GREEN)]:
        if key not in data:
            continue
        profiles = data[key]["profiles"]
        ax.plot(
            [r[KF] for r in profiles],
            [(r["envelope"][ENERGY] or {}).get("width", np.nan) for r in profiles],
            ".-",
            label=label,
            color=color,
        )
    ax.scatter(
        [1.1],
        [data["PES"]["reference"]["fig4_width_mev_at_1.10"]],
        marker="D",
        s=30,
        c=RED,
        label="v1 text",
    )
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(1.09, 1.61)
    fig.savefig(directory / "diagnostics.png", dpi=165)
    plt.close(fig)


def plot_results(report: Path, directory: Path) -> None:
    """Plot Figs. 1-4, Table I and diagnostics from the serialized comparison, no refitting."""
    data = json.loads(report.read_text(encoding="utf8"))
    ref = json.loads((directory / data["reference_file"]).read_text(encoding="utf8"))["figures"]
    fig = plt.figure(figsize=(13.6, 11.8))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=(1, 1, 0.51),
        left=0.075,
        right=0.97,
        top=0.855,
        bottom=0.065,
        wspace=0.21,
        hspace=0.41,
    )
    fig.text(
        0.06, 0.958, "Bonn A   /   Full Dirac space RBHF", color=INK, fontsize=20, weight="bold"
    )
    mesh = data["configuration"]["mesh"]
    fig.text(
        0.06,
        0.928,
        rf"Wang et al.  2103.12960v1     |     Symmetric matter     |     $J_{{\max}}={mesh['j_max']}$,  {mesh['momentum']} radial nodes,  {mesh['cutoff'] / 1000:g} GeV cutoff     |     Gaps indicate unavailable solutions",
        color=GRAY,
        fontsize=11,
    )
    legend = [
        Line2D([], [], ls="-", color=BLUE, marker=".", label="Full space"),
        Line2D([], [], ls="--", color=RED, label="v1 red line"),
        Patch(facecolor=LIGHT, edgecolor=GREEN, label="PES only (45 pairs)"),
        Line2D([], [], ls="none", color=GRAY, marker=".", label="v1 PES edges"),
        Line2D([], [], ls="none", color=GRAY, marker="^", label=r"All $W_1$"),
        Line2D([], [], ls="none", color=GOLD, marker="x", label="Failed full space"),
        Line2D(
            [], [], ls="none", color=BLUE, mfc="white", marker="o", label="Unstable vs grid"
        ),
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.052, 0.918),
        ncol=7,
        frameon=False,
        fontsize=9.7,
        columnspacing=1.25,
    )
    for i in range(4):
        _curves(fig.add_subplot(gs[i // 2, i % 2]), f"fig{i + 1}", data, ref)
    ax = fig.add_subplot(gs[2, :])
    _table(ax, data)
    ax.set_title(
        "Saturation   /   calculated value (calculated minus v1)",
        loc="left",
        color=INK,
        weight="bold",
        fontsize=12,
        pad=5,
    )
    fig.text(
        0.075,
        0.039,
        "Red entries exceed the project's comparison limits.   RMSE uses available samples only; reference curves are digitized, not numerical author data.",
        fontsize=10,
        color=GRAY,
    )
    fig.savefig(directory.parent / "visualization.wang-2021-v1.png", dpi=165)
    plt.close(fig)
    _diagnostics(data, directory)
