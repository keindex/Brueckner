"""Audit and compare saved full-Dirac Bonn ABC saturation convergence studies.

Run from any directory after the scans documented in
notes/bonn-abc-convergence-plan.md have completed. This script reads existing
solutions; iteration-only overrides must be explicitly identified and audited.
"""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import asdict, replace
from math import pi
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from rbhf.full_dirac.command import read_config
from rbhf.full_dirac.eos import stability
from rbhf.full_dirac.ladder import pair_grid
from rbhf.full_dirac.solver import identity, save
from rbhf.model import HBARC, MASS

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "results/bonn-abc-saturation"
OUT = ROOT / "refinement"
RUNS = {
    "n84-3gev": (ROOT / "3gev", ROOT / "cutoff-3gev.toml", True),
    "n84-30gev": (ROOT / "30gev", PROJECT / "config/wang-refined.toml", True),
    "n96-30gev": (
        PROJECT / "results/wang-2021-v1/check",
        PROJECT / "config/wang-check.toml",
        True,
    ),
    "n120-3gev": (OUT / "n120-3gev", OUT / "n120-3gev.toml", False),
    "n120-30gev": (OUT / "n120-30gev", PROJECT / "config/wang-dense.toml", False),
    "n120-150gev": (OUT / "n120-150gev", OUT / "n120-150gev.toml", False),
    "n168-30gev": (OUT / "n168-30gev", OUT / "n168-30gev.toml", False),
}
QUANTITIES = ("density_fm3", "kf_fm_inv", "energy_mev", "incompressibility_mev")


def read(path: Path) -> dict:
    """Load a UTF-8 saved numerical record."""
    return json.loads(path.read_text(encoding="utf8"))


def relative(path: Path) -> str:
    """Return a portable project-relative source path."""
    return path.relative_to(PROJECT).as_posix()


def check_nested_grid(base, extended) -> dict:
    """Verify an unchanged radial rule below 30 GeV and the added 30--150 GeV tail."""
    if replace(extended, cutoff=base.cutoff, extra=0) != base:
        raise ValueError("Tail extension also changed the base mesh")
    count = 0
    for kf in (1.2, 1.27, 1.32, 1.37, 1.44):
        for p in (np.array([0.0]), np.linspace(1e-5, 1.0, 13) * kf * HBARC):
            low, weights = pair_grid(p, kf * HBARC, base)
            high, all_weights = pair_grid(p, kf * HBARC, extended)
            size = low.shape[1]
            if not (
                np.array_equal(low, high[:, :size])
                and np.array_equal(weights, all_weights[:, :size])
                and high.shape[1] == size + extended.extra
                and np.all(high[:, size:] > base.cutoff)
                and np.all(high[:, size:] < extended.cutoff)
                and np.allclose(
                    all_weights[:, size:].sum(axis=1),
                    extended.cutoff - base.cutoff,
                    rtol=1e-12,
                    atol=1e-6,
                )
            ):
                raise ValueError("Tail extension moved base nodes or has invalid tail weights")
            count += len(p)
    return {"passed": True, "geometries": count, "added_nodes": extended.extra}


def audit_run(key: str) -> dict:
    """Audit a scan and report rho0 in fm^-3, kF in fm^-1 and energies in MeV."""
    directory, config_path, archived = RUNS[key]
    config = read_config(config_path)
    scan_path = directory / ("scan-audited.json" if key == "n168-30gev" else "scan.json")
    scan = read(scan_path)
    if set(scan) != set("ABC"):
        raise ValueError(f"Incomplete potential list: {directory}")
    output = {
        "source": relative(scan_path),
        "config": relative(config_path),
        "archived": archived,
        "mesh": asdict(config[0]),
        "sampling": asdict(config[1]),
        "settings": asdict(config[2]),
        "potentials": {},
    }
    for name, series in scan.items():
        rows = series["points"]
        sat = series["saturation"]
        fitted = stability(rows)
        if (
            not sat
            or sat["fit"] != fitted["fit"]
            or sat["spread"] != fitted["spread"]
            or not all(fitted["stable"].values())
        ):
            raise ValueError(f"Invalid or unstable saturation fit: {key}, Bonn {name}")
        fit, confirm = sat["fit"], sat["check"]
        raw_points, failed = [], []
        failed_startups, iteration_overrides = [], []
        loose = []
        tolerance_shifts = []
        for row in [*rows, confirm]:
            raw = read(directory / row["file"])
            point_config_path = row.get("config")
            point_config = (
                read_config(PROJECT / point_config_path) if point_config_path else config
            )
            if point_config_path:
                restored = replace(
                    point_config[2], mixing=config[2].mixing, max_iter=config[2].max_iter
                )
                if point_config[:2] != config[:2] or restored != config[2]:
                    raise ValueError("A point override changed physics, mesh, or tolerances")
                iteration_overrides.append(
                    {
                        "file": row["file"],
                        "config": point_config_path,
                        "settings": asdict(point_config[2]),
                    }
                )
            expected = identity(row["kf_fm_inv"], name, *point_config)
            if any(raw.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Incompatible checkpoint: {directory / row['file']}")
            if raw["status"] != row["status"]:
                raise ValueError(f"Status mismatch: {directory / row['file']}")
            for attempt in row.get("previous_attempts", []):
                old = read(directory / attempt["file"])
                expected_old = identity(row["kf_fm_inv"], name, *config)
                if (
                    old["status"] != "failed"
                    or any(old.get(k) != v for k, v in expected_old.items())
                    or any(old.get(k) != v for k, v in attempt.items() if k != "file")
                ):
                    raise ValueError("Invalid failed-startup provenance")
                failed_startups.append(attempt)
            if raw["status"] != "converged":
                failed.append({"file": row["file"], "error": raw.get("error")})
                if row is not confirm:
                    loose.append(row)
                continue
            if raw["energy_mev"] != row["energy_mev"]:
                raise ValueError("Scan and raw checkpoint energy disagree")
            if not (
                raw["residual_mev"] < point_config[2].tolerance
                and raw["history"][-1]["change_mev"] < point_config[2].energy_tolerance
                and abs(raw["density_fm3"] - 2 * raw["kf_fm_inv"] ** 3 / (3 * pi**2)) < 1e-13
                and abs(raw["energy_difference_mev"]) < 0.001
            ):
                raise ValueError(f"Point failed numerical checks: {row['file']}")
            raw_points.append(raw)
            first = next(
                h
                for h in raw["history"]
                if h["residual_mev"] < 0.001
                and h["change_mev"] is not None
                and h["change_mev"] < 0.0001
            )
            tolerance_shifts.append(first["energy_mev"] - raw["energy_mev"])
            if row is not confirm:
                loose.append(
                    {
                        **row,
                        "energy_mev": first["energy_mev"],
                        "mass_ratio": 1 + first["fermi_fields_mev"][0] / MASS,
                    }
                )
        if confirm["status"] != "converged" or not raw_points:
            raise ValueError(f"Unconfirmed minimum: {key}, {name}")
        index = min(
            (i for i in range(len(rows)) if rows[i]["status"] == "converged"),
            key=lambda i: rows[i]["energy_mev"],
        )
        section = rows[index - 4 : index + 5]
        rho = np.array([p["density_fm3"] for p in section])
        energy = np.array([p["energy_mev"] for p in section])
        spline = minimize_scalar(
            CubicSpline(rho, energy),
            bounds=(rho[0], rho[-1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if not (
            spline.success
            and abs(spline.x - fit["density_fm3"]) < 0.0001
            and fit["incompressibility_mev"] > 0
            and rho[3] < fit["density_fm3"] < rho[5]
            and confirm["energy_mev"] < min(energy[3], energy[5])
            and abs(sat["energy_check_mev"]) < 0.0001
            and abs(confirm["density_fm3"] - fit["density_fm3"]) < 1e-13
        ):
            raise ValueError(f"Minimum failed independent checks: {key}, {name}")
        looser = stability(loose)["fit"]
        output["potentials"][name] = {
            **{k: fit[k] for k in QUANTITIES},
            "mass_ratio": sat["mass_at_minimum"],
            "converged_scan_points": len(rows) - len(failed),
            "scan_points": len(rows),
            "failed": failed,
            "failed_startups_recovered": failed_startups,
            "iteration_overrides": iteration_overrides,
            "recovery": series.get("recovery"),
            "confirmed": True,
            "check_file": confirm["file"],
            "check_minus_fit_mev": sat["energy_check_mev"],
            "fit_spread": sat["spread"],
            "spline_minus_fit_fm3": float(spline.x - fit["density_fm3"]),
            "max_energy_closure_mev": max(abs(r["energy_difference_mev"]) for r in raw_points),
            "max_field_residual_mev": max(r["residual_mev"] for r in raw_points),
            "max_loose_minus_tight_energy_mev": max(map(abs, tolerance_shifts)),
            "loose_minus_tight_density_fm3": (
                looser["density_fm3"] - fit["density_fm3"] if looser else None
            ),
        }
    return output


def difference(before: dict, after: dict) -> dict:
    """Compute changes of separately fitted saturation points and matching kF samples."""
    result = {}
    first = read(PROJECT / before["source"])
    second = read(PROJECT / after["source"])
    for name in "ABC":
        delta = {
            k: after["potentials"][name][k] - before["potentials"][name][k] for k in QUANTITIES
        }
        a = {r["kf_fm_inv"]: r for r in first[name]["points"] if r["status"] == "converged"}
        b = {r["kf_fm_inv"]: r for r in second[name]["points"] if r["status"] == "converged"}
        common = sorted(a.keys() & b.keys())
        delta["matching_kf_energy_differences"] = [
            {"kf_fm_inv": k, "after_minus_before_mev": b[k]["energy_mev"] - a[k]["energy_mev"]}
            for k in common
        ]
        delta["max_matching_kf_energy_shift_mev"] = max(
            (abs(p["after_minus_before_mev"]) for p in delta["matching_kf_energy_differences"]),
            default=None,
        )
        result[name] = delta
    return result


def plots(record: dict) -> None:
    """Plot density sensitivity and local EOS values as standalone PNG and PDF figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "Microsoft YaHei", "font.size": 10, "axes.unicode_minus": False}
    )
    runs = record["runs"]
    colors = {"A": "#2166ac", "B": "#c05222", "C": "#237b59"}
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), constrained_layout=True)
    for name, color in colors.items():
        n = [84, 96, 120, 168]
        baseline = runs["n84-30gev"]["potentials"][name]["density_fm3"]
        shifts = [runs[f"n{k}-30gev"]["potentials"][name]["density_fm3"] - baseline for k in n]
        axes[0].plot(n, np.array(shifts) * 1000, "o-", color=color, label=f"Bonn {name}")
        axes[0].annotate(
            f"{shifts[-1] * 1000:+.2f}",
            (168, shifts[-1] * 1000),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            color=color,
        )
        for count, cutoffs, style, marker in [
            (120, [3, 30, 150], "-", "o"),
            (168, [30], "--", "s"),
        ]:
            values = [
                runs[f"n{count}-{k}gev"]["potentials"][name]["density_fm3"] for k in cutoffs
            ]
            axes[1].plot(
                cutoffs,
                values,
                style,
                marker=marker,
                markersize=4.5,
                color=color,
                alpha=1 if count == 120 else 0.7,
            )
        axes[1].annotate(
            name,
            (150, runs["n120-150gev"]["potentials"][name]["density_fm3"]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            color=color,
        )
    axes[0].set(
        title="30 GeV：加密径向网格",
        xlabel="30 GeV 以下的径向节点数",
        ylabel=r"相对 84 点的 $\Delta\rho_0$（$10^{-3}$ fm$^{-3}$）",
        xticks=[84, 96, 120, 168],
        xlim=(80, 174),
    )
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    axes[1].set(
        title="增大动量积分上限",
        xlabel="积分上限（GeV，对数坐标）",
        ylabel=r"$\rho_0$（fm$^{-3}$）",
        xscale="log",
        xlim=(2.7, 200),
    )
    axes[1].set_xticks([3, 30, 150], ["3", "30", "150"])
    axes[1].text(
        0.96,
        0.96,
        "圆点：120 点，3 / 30 / 150 GeV\n方点：168 点，30 GeV",
        transform=axes[1].transAxes,
        fontsize=9,
        va="top",
        ha="right",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dfe3e7", linewidth=0.7)
        ax.set_axisbelow(True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"density-convergence.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharey=False, constrained_layout=True)
    views = [
        ("n84-30gev", "84 点 / 30 GeV", "#8f9aa3", ":"),
        ("n120-30gev", "120 点 / 30 GeV", "#2166ac", "-"),
        ("n168-30gev", "168 点 / 30 GeV", "#c05222", "-"),
        ("n120-150gev", "120+26 点 / 150 GeV", "#237b59", "--"),
        ("n120-3gev", "120 点 / 3 GeV", "#8a5295", "-"),
    ]
    for ax, name in zip(axes, "ABC", strict=True):
        for key, label, color, style in views:
            rows = read(PROJECT / runs[key]["source"])[name]["points"]
            rho = [r["density_fm3"] for r in rows]
            energy = [
                r["energy_mev"] if r["status"] == "converged" else float("nan") for r in rows
            ]
            ax.plot(rho, energy, color=color, linestyle=style, label=label, linewidth=1.5)
            minimum = runs[key]["potentials"][name]
            ax.plot(minimum["density_fm3"], minimum["energy_mev"], "o", ms=4, color=color)
        ax.set(title=f"Bonn {name}", xlabel=r"$\rho$（fm$^{-3}$）", ylabel=r"$E/A$（MeV）")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"eos-convergence.{suffix}", dpi=180)
    plt.close(fig)


def report(record: dict) -> None:
    """Write a Chinese report, CSV table and a preview wrapper for the scientific chart."""
    rows = []
    for key, run in record["runs"].items():
        for name, value in run["potentials"].items():
            rows.append(
                {
                    "run": key,
                    "potential": name,
                    "radial_nodes": run["mesh"]["momentum"],
                    "tail_nodes": run["mesh"]["extra"],
                    "cutoff_gev": run["mesh"]["cutoff"] / 1000,
                    **{k: value[k] for k in QUANTITIES},
                    "mass_ratio": value["mass_ratio"],
                    "converged_scan_points": value["converged_scan_points"],
                    "scan_points": value["scan_points"],
                    "check_minus_fit_mev": value["check_minus_fit_mev"],
                    "fit_spread_fm3": value["fit_spread"]["density_fm3"],
                    "spline_minus_fit_fm3": value["spline_minus_fit_fm3"],
                }
            )
    with (OUT / "saturation.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    text = [
        "# Bonn A、B、C：径向格点和积分上限检查\n",
        "按[本批方案](../../../notes/bonn-abc-convergence-plan.md)执行。体系为零温对称核物质，采用全 Dirac 空间 RBHF；保持 Bonn 参数、起始能约定、角平均、分波和插值方案一致，仅改变下表列出的径向网格、积分上限和已注明的容差。$\\rho=2k_F^3/(3\\pi^2)$，能量扣除核子静质量。\n",
        "## 饱和点\n",
        "| 径向点数 + 尾部点数 | 上限（GeV） | Bonn A：$\\rho_0$ | Bonn B：$\\rho_0$ | Bonn C：$\\rho_0$ |",
        "|---:|---:|---:|---:|---:|",
    ]
    for run in record["runs"].values():
        m = run["mesh"]
        values = [run["potentials"][n]["density_fm3"] for n in "ABC"]
        label = f"{m['momentum']} + {m['extra']}"
        link = os.path.relpath(PROJECT / run["source"], OUT).replace("\\", "/")
        text.append(
            f"| [{label}]({link}) | {m['cutoff'] / 1000:g} | {values[0]:.8f} | {values[1]:.8f} | {values[2]:.8f} |"
        )
    text.extend(
        [
            "",
            "密度单位均为 $\\mathrm{fm}^{-3}$。表中保留较多位数用于比较数值变化，不能将末位理解为物理精度。84 点和 96 点使用前批保存数据，本次逐点核对原始配置、迭代历史和能量后重新拟合；120 和 168 点为本批计算。84 点的场与能量步长容差为 $10^{-3}$、$10^{-4}\\,\\mathrm{MeV}$，其余均为 $10^{-4}$、$10^{-5}\\,\\mathrm{MeV}$。",
            "",
            "![饱和密度的格点与上限对照](density-convergence.png)",
            "",
            "## 进一步加密的结果",
            "",
            "30 GeV、168 点的饱和点如下。拟合窗口与阶数变化量仅衡量局部插值敏感性，不代表总理论或数值误差。",
            "",
            "| 势 | $(E/A)_0$（MeV） | $K$（MeV） | 拟合密度最大偏移（fm^-3） | 独立回代减拟合能量（MeV） |",
            "|:---:|---:|---:|---:|---:|",
        ]
    )
    for name, value in record["runs"]["n168-30gev"]["potentials"].items():
        text.append(
            f"| {name} | {value['energy_mev']:.7f} | {value['incompressibility_mev']:.4f} | {value['fit_spread']['density_fm3']:.3e} | {value['check_minus_fit_mev']:+.3e} |"
        )
    text.extend(
        [
            "",
            "固定 30 GeV 时，84、96、120、168 点的饱和密度均随加密上移，最近一次变化有所缩小，但 Bonn A 仍有约 0.28% 的变化，B、C 分别约 0.12%、0.030%。因此不能把 168 点值当作已确立的连续极限。",
            "",
            "120 点 30→150 GeV 的密度变化最大约 $5.4\\times10^{-7}$ fm^-3，小于拟合窗口敏感性；能量变化约 $10^{-5}$ MeV，与迭代停止精度相近。30 GeV 以上尾部在本轮精度下很小，主要剩余差异来自 30 GeV 以下求积网格。",
            "",
            "150 GeV 的完整扫描使用 120+26 点。168+36 点、150 GeV 的预计算已停止，仅保留中间文件，不计入结果；本轮 168 点的完整扫描仅为 30 GeV。",
            "",
            "## 单独变化量",
            "",
            "所有差值为后者减前者；分别使用各组自己的饱和点。",
            "",
            "| 变化 | 势 | $\\Delta\\rho_0$（$\\mathrm{fm}^{-3}$） | $\\Delta(E/A)_0$（MeV） | $\\Delta K$（MeV） |",
            "|---|:---:|---:|---:|---:|",
        ]
    )
    for label, comparison in record["differences"].items():
        for name, values in comparison.items():
            text.append(
                f"| {label} | {name} | {values['density_fm3']:+.8f} | {values['energy_mev']:+.8f} | {values['incompressibility_mev']:+.4f} |"
            )
    text.extend(
        [
            "",
            "![饱和区每核子能量](eos-convergence.png)",
            "",
            "## 核验与适用范围",
            "",
            "各组均使用区间内部正曲率极小值，通过七、九、十一个点及三、四次拟合检查；极小值重新自洽回代，并以三次样条独立验证。每个检查点均校验完整物理参数、网格、迭代设置、密度换算和双能量公式闭合。失败点保留在原扫描中，图上相应曲线断开，不使用其他方案的点填补。",
            "",
            "168 点方案中，Bonn C 的 kF=1.24 fm^-1 默认 mixing=0.3 启动失败（nonpositive Dirac mass）。保留原记录；同一网格和收敛容差下 mixing=0.01 与 0.03 的独立重算均收敛，能量差小于 $5\\times10^{-6}$ MeV。审计表采用 mixing=0.01 的逐点结果，并在 [审计扫描](n168-30gev/scan-audited.json) 中记录配置和失败来源。",
            "",
            "150 GeV 方案原样保留相应 30 GeV 的节点和权重，仅追加尾部。逐元素检查覆盖多个费米动量和总动量。固定动量处的能量差、拟合窗口敏感性和回代误差均保存于 [key-quantities.json](key-quantities.json)。同一迭代轨迹首次达到原较松容差时的能量和饱和密度也已对照保存。",
            "",
            "本检查主要针对径向求积和指定积分上限范围。保持不变的角度、空穴积分、插值及分波设置仍需分别检查；30 至 150 GeV 的尾部很小本身不能证明 3 至 30 GeV 区间已达到连续极限。",
        ]
    )
    failed = [
        (key, n, f)
        for key, run in record["runs"].items()
        for n, p in run["potentials"].items()
        for f in p["failed"]
    ]
    if failed:
        text.extend(["", "### 失败点（不影响本表已通过的局部饱和拟合）", ""])
        text.extend(
            f"- {key}，Bonn {name}，{f['file']}：{f['error']}。" for key, name, f in failed
        )
    text.extend(
        [
            "",
            "## 复算",
            "",
            "在项目根目录运行。各组扫描均可用 `--resume` 继续；不修改配置时仅复用同一方案的检查点。原扫描中保留的失败点会重试；审计版扫描由最后的恢复命令重新构建。",
            "",
            "```powershell",
        ]
    )
    for key, run in record["runs"].items():
        if run["archived"]:
            continue
        directory = str(Path(run["source"]).parent).replace("\\", "/")
        points = "1.28 1.34 1.41" if key == "n120-3gev" else "1.27 1.32 1.37"
        text.append(
            f".\\.venv\\Scripts\\python.exe -X utf8 -m rbhf full-dirac eos --potentials ABC --config {run['config']} --directory {directory} --kf {points} --workers 3 --resume"
        )
    text.extend(
        [
            ".\\.venv\\Scripts\\python.exe -X utf8 -m rbhf full-dirac point --potential C --kf 1.24 --config results/bonn-abc-saturation/refinement/retries/n168-30gev-mixing001.toml --output results/bonn-abc-saturation/refinement/retries/C-1.240000000-m001.json --resume",
            ".\\.venv\\Scripts\\python.exe -X utf8 -m rbhf full-dirac point --potential C --kf 1.24 --config results/bonn-abc-saturation/refinement/retries/n168-30gev-damped.toml --output results/bonn-abc-saturation/refinement/retries/C-1.240000000.json --resume",
            ".\\.venv\\Scripts\\python.exe -X utf8 -m rbhf full-dirac point --potential C --kf 1.2668543768173572 --config results/bonn-abc-saturation/refinement/n168-30gev.toml --output results/bonn-abc-saturation/refinement/n168-30gev/C-1.266854377.json --resume",
            ".\\.venv\\Scripts\\python.exe -X utf8 scripts/recover_bonn_c_scan.py",
            ".\\.venv\\Scripts\\python.exe -X utf8 scripts/summarize_bonn_convergence.py",
            "```",
            "",
            "相关求解器与拟合的 17 项现有测试已通过；本批没有修改物理求解器。汇总审计脚本、C 点恢复脚本和原始点检查点均保留。完整数值表见 [saturation.csv](saturation.csv)，矢量图见 [密度对照 PDF](density-convergence.pdf) 和 [能量曲线 PDF](eos-convergence.pdf)。",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(text), encoding="utf8")
    html = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"></head><body>'
        '<img style="display:block;width:100%;height:auto" alt="Bonn A B C 饱和密度对径向格点和动量积分上限的敏感性" src="'
        + (OUT / "density-convergence.png").as_posix()
        + '"></body></html>\n'
    )
    (OUT / "comparison.html").write_text(html, encoding="utf8")


def main() -> None:
    """Audit all completed studies and save explicit saturation values and differences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    missing = [
        relative(d / ("scan-audited.json" if key == "n168-30gev" else "scan.json"))
        for key, (d, _, _) in RUNS.items()
        if not (d / ("scan-audited.json" if key == "n168-30gev" else "scan.json")).exists()
    ]
    if missing:
        parser.error("Scans not finished: " + ", ".join(missing))
    record = {
        "system": "zero-temperature symmetric nuclear matter, full Dirac-space RBHF",
        "density_formula": "rho = 2 k_F^3/(3 pi^2)",
        "units": {
            "density_fm3": "fm^-3",
            "kf_fm_inv": "fm^-1",
            "energy_mev": "MeV",
            "incompressibility_mev": "MeV",
        },
        "runs": {key: audit_run(key) for key in RUNS},
        "nested_grid_checks": {},
        "differences": {},
        "solver_source_sha256": {},
    }
    for n in (120,):
        base = read_config(RUNS[f"n{n}-30gev"][1])
        tail = read_config(RUNS[f"n{n}-150gev"][1])
        if base[1:] != tail[1:]:
            raise ValueError("Tail comparison changed sampling or iteration settings")
        record["nested_grid_checks"][str(n)] = check_nested_grid(base[0], tail[0])
    pairs = [
        ("84 → 96 点，30 GeV", "n84-30gev", "n96-30gev"),
        ("96 → 120 点，30 GeV", "n96-30gev", "n120-30gev"),
        ("120 → 168 点，30 GeV", "n120-30gev", "n168-30gev"),
        ("3 → 30 GeV，120 点", "n120-3gev", "n120-30gev"),
        ("30 → 150 GeV，120 点", "n120-30gev", "n120-150gev"),
    ]
    for label, a, b in pairs:
        record["differences"][label] = difference(record["runs"][a], record["runs"][b])
    for path in sorted((PROJECT / "src/rbhf/full_dirac").glob("*.py")):
        record["solver_source_sha256"][relative(path)] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    save(OUT / "key-quantities.json", record)
    plots(record)
    report(record)
    for key, run in record["runs"].items():
        for name, point in run["potentials"].items():
            print(
                f"{key:14s} Bonn {name}: rho0={point['density_fm3']:.9f} fm^-3; kF0={point['kf_fm_inv']:.8f} fm^-1; E0={point['energy_mev']:.8f} MeV; K={point['incompressibility_mev']:.4f} MeV; failed={len(point['failed'])}"
            )
    print("All fitted saturation points passed configuration and numerical consistency checks.")


if __name__ == "__main__":
    main()
