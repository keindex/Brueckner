"""Command line adapter for the independent Wang v1 solver."""

import argparse
import tomllib
from pathlib import Path

from .checks import ROOT
from .solver import Mesh, Sampling, Settings, print_point, solve


def read_config(path: Path | None) -> tuple[Mesh, Sampling, Settings]:
    """Read only the three full-space configuration sections."""
    data = tomllib.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if extra := data.keys() - {"mesh", "sampling", "solver"}:
        raise ValueError(f"unknown full Dirac configuration sections: {sorted(extra)}")
    try:
        return (
            Mesh(**data.get("mesh", {})),
            Sampling(**data.get("sampling", {})),
            Settings(**data.get("solver", {})),
        )
    except TypeError as exc:
        raise ValueError(f"invalid full Dirac configuration: {exc}") from exc


def register(parent: argparse.ArgumentParser) -> None:
    """Define the full-dirac subcommands independently from the legacy grid."""
    sub = parent.add_subparsers(dest="task", required=True)
    comparison = sub.add_parser(
        "compare", help="digitize v1 and compare saved scans to Figs. 1-4 and Table I"
    )
    comparison.add_argument("--directory", type=Path, default=ROOT)
    comparison.add_argument(
        "--paper", type=Path, default=Path("papers/Wang_2021_Full_Dirac_Space")
    )
    pes = sub.add_parser("pes", help="Bonn A two-momentum positive-only comparison band")
    pes.add_argument("--config", type=Path, required=True)
    pes.add_argument("--kf", type=float, nargs="+")
    pes.add_argument("--directory", type=Path, default=ROOT / "pes")
    pes.add_argument("--workers", type=int, default=1)
    pes.add_argument("--resume", action="store_true")
    eos = sub.add_parser("eos", help="scan kF and determine internal saturation minima")
    eos.add_argument("--potentials", default="ABC")
    eos.add_argument("--kf", type=float, nargs="+")
    eos.add_argument("--config", type=Path)
    eos.add_argument("--directory", type=Path, default=ROOT / "eos")
    eos.add_argument("--workers", type=int, default=1)
    eos.add_argument("--resume", action="store_true")
    eos.add_argument("--no-refine", action="store_true")
    point = sub.add_parser("point", help="solve the three momentum-dependent fields")
    point.add_argument("--potential", choices=list("ABC"), default="A")
    point.add_argument("--kf", type=float, default=1.35)
    point.add_argument("--config", type=Path)
    point.add_argument("--output", type=Path, default=ROOT / "point" / "single.json")
    point.add_argument("--resume", action="store_true")
    check = sub.add_parser("validate", help="Bonn A single-point stability checks")
    check.add_argument("--directory", type=Path, default=ROOT / "point")
    check.add_argument("--resume", action="store_true")


def run(args: argparse.Namespace) -> int:
    """Run the requested calculation without changing legacy output files."""
    if args.task == "compare":
        from .comparison import compare

        compare(args.directory, args.paper)
        return 0
    if args.task == "pes":
        from .pes import scan_pes

        mesh, sampling, _ = read_config(args.config)
        answer = scan_pes(args.directory, mesh, sampling, args.workers, args.resume, args.kf)
        for row in answer["fits"]:
            print("PES", row["pair"], "saturation:", row["fit"], "stable:", row["stable"])
        print("K range (MeV):", answer["K_range_mev"])
        return int(
            any(not p["envelope"]["complete"] for p in answer["profiles"])
            or (args.kf is None and answer["K_range_mev"] is None)
        )
    if args.task == "eos":
        from .eos import scan

        record = scan(
            args.directory,
            *read_config(args.config),
            names=args.potentials,
            workers=args.workers,
            resume=args.resume,
            refine=not args.no_refine,
            points=args.kf,
        )
        for name, series in record.items():
            if series["saturation"]:
                print(name, series["saturation"]["fit"], series["saturation"]["stable"])
        return int(
            any(
                any(p["status"] != "converged" for p in s["points"])
                or (
                    s["saturation"] is not None
                    and (
                        not s["saturation"].get("fit")
                        or "mass_at_minimum" not in s["saturation"]
                        or not all(s["saturation"]["stable"].values())
                    )
                )
                for s in record.values()
            )
        )
    if args.task == "validate":
        from .validation import validate_points

        result = validate_points(args.directory, args.resume)
        print(
            "Refined grid stable:",
            result["refined_point_stable"],
            "paper count stable:",
            result["paper_grid_stable"],
        )
        return 0 if result["refined_point_stable"] and result["traces_passed"] else 1
    if args.config and args.config.resolve() == args.output.resolve():
        raise ValueError("do not overwrite the input configuration")
    row = solve(
        args.kf, args.potential, *read_config(args.config), path=args.output, resume=args.resume
    )
    print_point(row)
    return 0 if row["status"] == "converged" else 1
