"""Recheck the 30 to 150 GeV extension with a tighter scalar-field tolerance."""

from dataclasses import replace
from pathlib import Path

from rbhf import solve
from rbhf.cli import _read_config
from rbhf.reporting import mesons, metadata, summarize, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    record = metadata("cutoff-tolerance-check")
    record["mesons"] = mesons(["B"])
    record["eos"] = []
    for kf in (1.35, 1.60):
        energies = []
        for path in (None, ROOT / "config/high-cutoff-150-from-default.toml"):
            grid, settings = _read_config(path)
            row = summarize(solve(kf, "B", grid, replace(settings, tolerance=1e-8)))
            record["eos"].append(row)
            energies.append(row["energy_mev"])
            print(
                f"kF={kf:.2f} fm^-1, k_max={grid.k_max / 1000:g} GeV, "
                f"E/A={row['energy_mev']:+.9f} MeV, "
                f"field mismatch={row['field_residual_mev']:.3g} MeV",
                flush=True,
            )
        print(f"Energy change: {1000 * (energies[1] - energies[0]):+.8f} keV")
    write_json(ROOT / "results/high-cutoff-tolerance-check.json", record)


if __name__ == "__main__":
    main()
