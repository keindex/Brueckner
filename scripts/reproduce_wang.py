"""Run Wang v1 kernel checks, independent density scans, and the final comparison.

Run from the project root. A nonzero solver status due to missing densities
is retained, but does not suppress other scans or the final diagnostic plots.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from rbhf.cli import main as rbhf
from rbhf.full_dirac.checks import ROOT
from rbhf.full_dirac.checks import main as kernel_checks
from rbhf.full_dirac.validation import scan_probes

# Independent outputs prevent accidental reuse of one prescription as another.
SCANS = (
    ("eos", "refined", "refined", ""),
    ("eos", "paper", "paper", ""),
    ("eos", "check", "check", "--kf 1.26 1.32 1.37"),
    ("eos", "unoccupied", "unoccupied", "--potentials A --no-refine --kf 1.24 1.37 1.50 1.60"),
    (
        "eos",
        "high-density-check",
        "check",
        "--potentials A --no-refine --kf 1.50 1.55 1.60 1.65 1.70 1.75 1.78",
    ),
    (
        "eos",
        "dense",
        "dense",
        "--potentials A --no-refine --kf 1.35 1.37 1.40 1.45 1.50 1.55 1.60 1.65 1.70 1.75 1.78",
    ),
    ("pes", "pes", "refined", ""),
    ("pes", "pes-check", "check", ""),
)


def main() -> int:
    """Return 1 for a partial reproduction, 2 for invalid input or unusable files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument(
        "--resume", action="store_true", help="reuse compatible completed points"
    )
    args = parser.parse_args()
    if not Path("config/wang-refined.toml").is_file():
        parser.error("run from the project root")
    started = perf_counter()
    resume = ["--resume"] if args.resume else []
    if kernel_checks() or rbhf(["full-dirac", "validate", *resume]):
        print("Preflight failed; not starting the scans.")
        return 1
    issues = []
    for task, name, grid, options in SCANS:
        status = rbhf(
            [
                "full-dirac",
                task,
                "--config",
                f"config/wang-{grid}.toml",
                "--directory",
                str(ROOT / name),
                "--workers",
                str(args.workers),
                *options.split(),
                *resume,
            ]
        )
        if status:
            issues.append(name)
    if not all(case["passed"] for case in scan_probes().values()):
        issues.append("trace-probes")
    if rbhf(["full-dirac", "compare"]):
        return 2
    report = ROOT.parent / "key-quantities.wang-2021-v1.json"
    state = json.loads(report.read_text(encoding="utf8"))["status"]
    print(
        f"Wang v1: {state}; incomplete or failed checks: {issues}; elapsed {perf_counter() - started:.1f} s"
    )
    return int(bool(issues) or state == "partial")


if __name__ == "__main__":
    raise SystemExit(main())
