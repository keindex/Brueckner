"""Build machine-readable tables from the saved keindex/DBHF comparison runs."""

import csv
import json
from pathlib import Path

from compare_keindex import (
    JS,
    KF,
    KFS,
    OUT,
    REV,
    local,
    read,
)


def _run(path: Path) -> dict:
    """Read one remote EOS scan and require every requested point."""
    result = read(path)
    runs = {row["kf_fm_inverse"]: row for row in result["runs"]}
    if set(runs) != set(KFS):
        raise ValueError(f"Unexpected density grid in {path}")
    if any(not run["numerically_converged"] for run in runs.values()):
        raise ValueError(f"Unconverged reference runs in {path}")
    return runs


def _wave(row: dict, angular_momentum: int, isospin: int, label: str) -> float:
    """Select one explicitly identified LSJ contribution."""
    return next(
        entry["potential_mev"]
        for entry in row["waves"]
        if entry["J"] == angular_momentum
        and entry["T"] == isospin
        and entry["channel"] == label
    )


def main() -> None:
    """Join EOS scans, cutoff probes, and independent validation outputs."""
    remote_j1 = _run(OUT / "standard/results.json")
    remote_j10 = _run(OUT / "standard-J10/results.json")
    frozen_source = read(OUT / "frozen.json")
    nested_source = read(OUT / "nested.json")
    rows = []
    for kf in KFS:
        db1 = remote_j1[kf]
        db10 = remote_j10[kf]
        local_j1 = local(kf, 1, 2000)
        local_j10 = local(kf, 10, 2000)
        rows.append(
            {
                "kf_fm_inv": kf,
                "density_fm3": db1["energy"]["density_fm_minus3"],
                "dbhf_default_J1_2GeV_MeV": db1["energy"]["binding_eq20_mev"],
                "dbhf_J10_2GeV_MeV": db10["energy"]["binding_eq20_mev"],
                "rbhf_J1_2GeV_MeV": local_j1["energy_mev"],
                "rbhf_J10_2GeV_MeV": local_j10["energy_mev"],
                "rbhf_minus_dbhf_J10_MeV": (
                    local_j10["energy_mev"] - db10["energy"]["binding_eq20_mev"]
                ),
                "dbhf_J1_residual_MeV": db1["history"][-1]["field_residual_mev"],
                "dbhf_J10_residual_MeV": db10["history"][-1]["field_residual_mev"],
                "dbhf_J10_E20_E21_difference_MeV": (
                    db10["energy"]["energy_consistency_error_mev"]
                ),
            }
        )

    frozen = []
    for scan in frozen_source["sets"]:
        frozen.append(
            {
                "cutoff_MeV": scan["cutoff_mev"],
                "frozen_field_potential_MeV": scan["potential_mev"],
                "frozen_field_E20_MeV": scan["kinetic_mev"] + scan["potential_mev"],
                "1P1_potential_MeV": _wave(scan, 1, 0, "1P1"),
                "J2_potential_sum_MeV": sum(
                    wave["potential_mev"] for wave in scan["waves"] if wave["J"] == 2
                ),
            }
        )

    local_three = local(KF, 10, 3000)
    remote_three = read(OUT / "paper-numba-cold.json")
    result = {
        "reference": {
            "repository": "https://github.com/keindex/DBHF",
            "commit": REV,
            "symmetric_matter_potential": "Bonn A",
        },
        "matched_2GeV_eos": rows,
        "jmax_scan_at_kf_1p35": [
            {
                "jmax": j,
                "E20_MeV": read(OUT / f"j-scan/J{j}.json")["energy"]["binding_eq20_mev"],
            }
            for j in JS
        ],
        "frozen_2GeV_fields_cutoff_scan": frozen,
        "nested_1P1_cutoff_scan": nested_source,
        "same_nodes_static_equation_probe": read(OUT / "matched-probe.json"),
        "potential_parameters": read(OUT / "potential-match.json"),
        "refined_3GeV_comparison": {
            "local_E20_MeV": local_three["energy_mev"],
            "local_E21_MeV": local_three["spectrum_energy_mev"],
            "local_field_residual_MeV": local_three["residual_mev"],
            "remote_E20_MeV": remote_three["energy"]["binding_eq20_mev"],
            "remote_E21_MeV": remote_three["energy"]["binding_eq21_mev"],
            "remote_field_residual_MeV": remote_three["history"][-1]["field_residual_mev"],
            "local_minus_remote_MeV": (
                local_three["energy_mev"] - remote_three["energy"]["binding_eq20_mev"]
            ),
            "local_fermi_fields_MeV": local_three["fermi_fields_mev"],
            "remote_fermi_fields_MeV": [
                remote_three[key][-1] for key in ("U_S_mev", "U_0_mev", "U_V_mev")
            ],
        },
        "validation_scope": {
            "user_repository_claim": "converged discretized fixed point; mesh and paper reproduction unvalidated",
            "cutoff": "fixed-field and nested-grid checks do not establish an infinite-cutoff limit",
            "local_high_density": "the 30 GeV Bonn A solve at kF=1.6 fm^-1 did not converge",
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (OUT / "eos-comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(OUT / "summary.json")
    print(OUT / "eos-comparison.csv")


if __name__ == "__main__":
    main()
