"""Command-line entry points for single densities, EOS, validation and plotting."""

import argparse
import sys
import tomllib
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import numpy as np

from .model import Grid
from .reference import eos_rows
from .reporting import (
    mesons,
    metadata,
    saturation,
    summarize,
    vacuum_record,
    write_csv,
    write_json,
)
from .solver import ConvergenceError, Settings, solve
from .validation import validate


def _read_config(
    path: Path | None, default_settings: Settings | None = None
) -> tuple[Grid, Settings]:
    tables = tomllib.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    unknown = tables.keys() - {"grid", "solver"}
    if unknown:
        raise ValueError(f"unknown config sections: {', '.join(sorted(unknown))}")
    try:
        solver = {**asdict(default_settings or Settings()), **tables.get("solver", {})}
        return Grid(**tables.get("grid", {})), Settings(**solver)
    except TypeError as e:
        raise ValueError(f"invalid TOML options: {e}") from e


def _emit_point(kf: float, potential: str, grid: Grid, settings: Settings) -> dict:
    try:
        row = summarize(solve(kf, potential, grid, settings))
    except (ConvergenceError, np.linalg.LinAlgError, ArithmeticError) as e:
        history = [asdict(h) for h in e.history] if isinstance(e, ConvergenceError) else []
        # Preserve the trace without introducing NaN/Infinity into JSON.
        for h in history:
            for key, value in h.items():
                if not isfinite(value):
                    h[key] = None
        print(f"Bonn {potential}, kF={kf:.4f}: FAILED ({e})", file=sys.stderr, flush=True)
        return {
            "status": "failed",
            "potential": potential,
            "kf_fm_inv": kf,
            "grid": asdict(grid),
            "settings": asdict(settings),
            "error": str(e),
            "history": history,
        }
    print(
        f"Bonn {potential}, kF={kf:.4f} fm^-1, rho={row['density_fm3']:.5f} fm^-3: "
        f"E/A={row['energy_mev']:+.4f} MeV, M*/M={row['mass_ratio']:.5f}, "
        f"U_S={row['scalar_mev']:+.3f}, U_V={row['vector_mev']:+.3f} MeV "
        f"[{row['iterations']} iterations; scalar mismatch {row['field_residual_mev']:.2g} MeV]",
        flush=True,
    )
    if row["min_reciprocal_gain"] < 1e-3:
        print(
            "  Warning: strong ladder amplification; refine the mesh and check for poles.",
            file=sys.stderr,
            flush=True,
        )
    return row


def _print_detail(row: dict) -> None:
    print(
        f"  M*={row['effective_mass_mev']:.4f} MeV; T/A={row['kinetic_mev']:+.5f}, "
        f"V/A={row['potential_mev']:+.5f} MeV; ladder residual {row['linear_residual']:.2g}; "
        f"minimum reciprocal gain {row['min_reciprocal_gain']:.3g}"
    )
    for p in row["spectrum"]:
        print(
            f"  p={p['p_fm_inv']:.4f} fm^-1: U(p)={p['u_mev']:+.4f}, "
            f"epsilon_p={p['epsilon_mev']:.4f} MeV (includes rest mass)"
        )
    print(
        "  Partial waves (MeV): "
        + ", ".join(f"{w}:{e:+.4f}" for w, e in row["waves_mev"].items())
    )
    if "delta" in row:
        print(f"  E/A minus paper: {row['delta']['energy_mev']:+.5f} MeV")


def _print_vacuum(rows: list[dict]) -> None:
    for row in rows:
        print(
            f"Bonn {row['potential']}: a_np={row['a_np_fm']:.6f} fm, a_t={row['a_t_fm']:.6f} fm "
            f"(vs Table 2: {row['delta']['a_np_fm']:+.6f}, {row['delta']['a_t_fm']:+.6f} fm)"
        )


def _print_saturation(sat: dict | None) -> None:
    if sat is not None:
        print(
            f"Local quadratic saturation: kF={sat['kf_fm_inv']:.4f} fm^-1, "
            f"rho={sat['density_fm3']:.5f} fm^-3, E/A={sat['energy_mev']:.4f} MeV, "
            f"K={sat['incompressibility_mev']:.1f} MeV"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rbhf", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    from .full_dirac.command import register

    register(sub.add_parser("full-dirac", help="Wang et al., arXiv:2103.12960v1"))
    point = sub.add_parser("point", help="solve at one Fermi momentum")
    point.add_argument(
        "--kf", type=float, default=1.35, help="Fermi momentum in fm^-1 (default: 1.35)"
    )
    eos = sub.add_parser("eos", help="scan an explicit list or a uniform grid of Fermi momenta")
    eos.add_argument("--kf", nargs="+", type=float, help="one or more Fermi momenta in fm^-1")
    eos.add_argument("--start", type=float, help="first Fermi momentum in fm^-1 (default: 1.0)")
    eos.add_argument("--stop", type=float, help="last Fermi momentum in fm^-1 (default: 1.6)")
    eos.add_argument("--points", type=int, help="number of points (default: 13)")
    asymmetric = sub.add_parser(
        "asymmetric", help="self-consistent compositions at fixed total density"
    )
    asymmetric.add_argument(
        "--density", type=float, default=0.16, help="total density in fm^-3"
    )
    asymmetric.add_argument("--delta", type=float, nargs="+", default=[0.0])
    asymmetric.add_argument(
        "--resume", action="store_true", help="resume a compatible checkpoint"
    )
    for cmd in (point, eos, asymmetric):
        cmd.add_argument(
            "--potential", choices=("A", "B", "C"), default="B", help="Bonn set (default: B)"
        )
        cmd.add_argument("--config", type=Path, help="TOML with [grid] and [solver] overrides")
        cmd.add_argument(
            "--output", type=Path, default=Path("results") / f"{cmd.prog.split()[-1]}.json"
        )
    eos.add_argument("--csv", type=Path, help="also write a scalar CSV table")
    vacuum = sub.add_parser("vacuum", help="Table 2: compute threshold scattering lengths")
    vacuum.add_argument("--potential", choices=("A", "B", "C", "all"), default="all")
    vacuum.add_argument("--output", type=Path, default=Path("results/vacuum.json"))
    validation = sub.add_parser("validate", help="recalculate paper benchmarks and grid study")
    validation.add_argument("--output", type=Path, default=Path("results/key-quantities.json"))
    validation.add_argument("--csv", type=Path, help="also write the Bonn B EOS as CSV")
    symmetry = sub.add_parser(
        "symmetry", help="extract second-, fourth- and sixth-order coefficients"
    )
    symmetry.add_argument(
        "--input", type=Path, required=True, help="checkpointed asymmetric scan"
    )
    symmetry.add_argument(
        "--compare", type=Path, help="same density and force on a different grid"
    )
    symmetry.add_argument(
        "--tolerance", type=Path, help="same grid with tighter self-consistency tolerance"
    )
    symmetry.add_argument("--output", type=Path, default=Path("results/symmetry-bonn-b.json"))
    symmetry.add_argument("--csv", type=Path, default=Path("results/symmetry-bonn-b.csv"))
    symmetry.add_argument("--plot", type=Path, default=Path("results/symmetry-bonn-b.png"))
    plot = sub.add_parser("plot", help="regenerate an EOS or benchmark plot from JSON")
    plot.add_argument("input", type=Path, help="output of eos, point or validate")
    plot.add_argument("--output", type=Path, default=Path("results/visualization.png"))
    return parser


def _momenta(args: argparse.Namespace) -> list[float]:
    if args.command == "point":
        out = [args.kf]
    elif args.kf is not None:
        if any(v is not None for v in (args.start, args.stop, args.points)):
            raise ValueError("use either --kf or --start/--stop/--points")
        out = sorted(set(args.kf))
    else:
        start = args.start if args.start is not None else 1.0
        stop = args.stop if args.stop is not None else 1.6
        count = args.points if args.points is not None else 13
        if not 0 < start < stop or count < 2 or not isfinite(stop):
            raise ValueError("require 0 < start < stop < infinity and points >= 2")
        out = np.linspace(start, stop, count).tolist()
    if any(not isfinite(kf) or kf <= 0 for kf in out):
        raise ValueError("kF must be finite and positive")
    return out


def _run(args: argparse.Namespace) -> int:
    command = args.command
    if command == "full-dirac":
        from .full_dirac.command import run

        return run(args)
    if command == "symmetry":
        from .symmetry_report import write_analysis

        record = write_analysis(
            args.input, args.output, args.compare, args.tolerance, args.csv, args.plot
        )
        for name, row in record["analysis"]["coefficients"].items():
            print(
                f"{name}: finite-window estimate={row['finite_window_estimate_mev']:+.8g} MeV; "
                f"{row['status']}; window spread={row['window_spread_mev']:.4g}; "
                f"grid shift={row['grid_shift_mev']}; tolerance shift={row['tolerance_shift_mev']}"
            )
        print(f"Wrote {args.output}, {args.csv}, {args.plot}")
        return (
            0
            if all(
                r["status"] == "numerically_stable"
                for r in record["analysis"]["coefficients"].values()
            )
            else 1
        )
    if command == "plot":
        from .plotting import plot_result

        plot_result(args.input, args.output)
        print(f"Wrote {args.output}")
        return 0
    csv_path = getattr(args, "csv", None)
    if csv_path is not None and args.output.resolve() == csv_path.resolve():
        raise ValueError("JSON and CSV need different output paths")
    config = getattr(args, "config", None)
    if config is not None and any(
        config.resolve() == path.resolve()
        for path in (args.output, csv_path)
        if path is not None
    ):
        raise ValueError("result paths cannot overwrite the input config")
    record = metadata(command)
    success = True
    if command == "asymmetric":
        from .asymmetric_run import scan_compositions

        grid, settings = _read_config(args.config, Settings(tolerance=1e-8, max_iterations=40))
        _, success = scan_compositions(
            args.density, args.delta, args.potential, grid, settings, args.output, args.resume
        )
        return 0 if success else 1
    if command == "vacuum":
        names = list("ABC") if args.potential == "all" else [args.potential]
        record["mesons"] = mesons(names)
        record["vacuum"] = [vacuum_record(p) for p in names]
        _print_vacuum(record["vacuum"])
    elif command == "validate":
        record["mesons"] = mesons(list("ABC"))
        record.update(validate(_emit_point))
        _print_vacuum(record["vacuum"])
        _print_saturation(record["saturation"])
        for row in record["sensitivity"]:
            if "delta_to_default" in row:
                diff = row["delta_to_default"]
                print(
                    f"  {row['study']} vs default: d(E/A)={diff['energy_mev']:+.7f}, "
                    f"dU_S={diff['scalar_mev']:+.4f}, dU_V={diff['vector_mev']:+.4f} MeV"
                )
        for check, passed in record["checks"].items():
            print(f"  {'PASS' if passed else 'FAIL'}: {check}")
        success = all(record["checks"].values())
    else:
        grid, settings = _read_config(args.config)
        record["mesons"] = mesons([args.potential])
        rows = [_emit_point(kf, args.potential, grid, settings) for kf in _momenta(args)]
        success = all(row["status"] == "converged" for row in rows)
        record["eos"] = rows
        if command == "point" and success:
            _print_detail(rows[0])
        if command == "eos":
            record["saturation"] = saturation(rows)
            _print_saturation(record["saturation"])
    if command != "vacuum":
        record["paper_eos"] = {name: eos_rows(name) for name in record["mesons"]}
    write_json(args.output, record)
    print(f"Wrote {args.output}")
    if csv_path is not None:
        write_csv(csv_path, record["eos"])
        print(f"Wrote {csv_path}")
    return 0 if success else 1


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and return a shell status; failed points are not reported as solutions."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, ArithmeticError, KeyError, OSError, np.linalg.LinAlgError) as e:
        parser.exit(2, f"rbhf: {e}\n")
