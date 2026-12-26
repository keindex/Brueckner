"""Rebuild the audited 168-point scan from saved, explicitly identified retries.

The original failed scan and all checkpoints remain unchanged. Run after the
smaller-mixing retry and the independent fitted-minimum calculation finish.
"""

from summarize_bonn_convergence import PROJECT, read, relative

from rbhf.full_dirac.command import read_config
from rbhf.full_dirac.eos import stability
from rbhf.full_dirac.solver import identity, save


def main() -> None:
    """Replace one failed startup with its converged retry and confirm the new fit."""
    root = PROJECT / "results/bonn-abc-saturation/refinement"
    directory = root / "n168-30gev"
    source = directory / "scan.json"
    scan = read(source)
    config_path = root / "n168-30gev.toml"
    config = read_config(config_path)
    retry_path = root / "retries/C-1.240000000-m001.json"
    retry_config = root / "retries/n168-30gev-mixing001.toml"
    raw = read(retry_path)
    expected = identity(1.24, "C", *read_config(retry_config))
    if raw["status"] != "converged" or any(raw.get(k) != v for k, v in expected.items()):
        raise ValueError("The smaller-mixing retry has not converged with its stated inputs")
    fields = (
        "potential",
        "kf_fm_inv",
        "density_fm3",
        "energy_mev",
        "mass_ratio",
        "fermi_fields_mev",
        "kinetic_mev",
        "potential_mev",
        "spectrum_energy_mev",
        "energy_difference_mev",
        "iterations",
        "residual_mev",
        "status",
        "error",
        "seconds",
    )
    for index, row in enumerate(scan["C"]["points"]):
        if row["kf_fm_inv"] != 1.24:
            continue
        if row["status"] != "failed":
            raise ValueError("The original failed-startup record changed")
        scan["C"]["points"][index] = {
            **{k: raw[k] for k in fields if k in raw},
            "file": "../retries/" + retry_path.name,
            "config": relative(retry_config),
            "previous_attempts": [row],
        }
        break
    else:
        raise ValueError("The original scan has no C kF=1.24 point")
    sat = stability(scan["C"]["points"])
    if not sat["fit"] or not all(sat["stable"].values()):
        raise ValueError("The recovered scan does not have a stable minimum")
    kf = sat["fit"]["kf_fm_inv"]
    check_path = directory / f"C-{kf:.9f}.json"
    check = read(check_path)
    expected = identity(kf, "C", *config)
    if check["status"] != "converged" or any(check.get(k) != v for k, v in expected.items()):
        raise ValueError("The independent minimum checkpoint is not ready or is incompatible")
    sat["check"] = {**{k: check[k] for k in fields if k in check}, "file": check_path.name}
    sat["mass_at_minimum"] = check["mass_ratio"]
    sat["energy_check_mev"] = check["energy_mev"] - sat["fit"]["energy_mev"]
    scan["C"]["saturation"] = sat

    # A second successful retry provides an independent iteration-path comparison.
    other_path = root / "retries/C-1.240000000.json"
    other_config = root / "retries/n168-30gev-damped.toml"
    other = read(other_path)
    expected = identity(1.24, "C", *read_config(other_config))
    if other["status"] != "converged" or any(other.get(k) != v for k, v in expected.items()):
        raise ValueError("The independent mixing=0.03 retry is incomplete or incompatible")
    scan["C"]["recovery"] = {
        "original_scan": relative(source),
        "default_config": relative(config_path),
        "selected_retry": relative(retry_path),
        "selected_config": relative(retry_config),
        "independent_retry": relative(other_path),
        "independent_config": relative(other_config),
        "independent_minus_selected_energy_mev": other["energy_mev"] - raw["energy_mev"],
        "independent_residual_mev": other["residual_mev"],
    }
    save(directory / "scan-audited.json", scan)
    print("Saved", relative(directory / "scan-audited.json"))
    print("Bonn C minimum:", sat["fit"])
    print("Independent minimum minus fit (MeV):", sat["energy_check_mev"])


if __name__ == "__main__":
    main()
