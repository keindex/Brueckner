"""Checkpoint an independently self-consistent asymmetry scan at fixed density."""

import argparse
from pathlib import Path

from rbhf.asymmetric_run import scan_compositions
from rbhf.cli import _read_config
from rbhf.solver import Settings


def main() -> int:
    """Run requested compositions, saving both successes and failures after each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density", type=float, default=0.16)
    parser.add_argument(
        "--delta",
        type=float,
        nargs="+",
        default=[0.0, *[s * i / 20 for i in range(1, 13) for s in (1, -1)]],
    )
    parser.add_argument("--potential", choices=["A", "B", "C"], default="B")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/asymmetric-bonn-b.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        if args.config and args.config.resolve() == args.output.resolve():
            raise ValueError("output cannot overwrite the input config")
        grid, settings = _read_config(args.config, Settings(tolerance=1e-8, max_iterations=40))
        _, success = scan_compositions(
            args.density, args.delta, args.potential, grid, settings, args.output, args.resume
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
