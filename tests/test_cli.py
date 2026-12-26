"""Smoke tests for published commands, serialization and the saturation estimator."""

import json

import pytest

from rbhf.cli import main
from rbhf.reporting import saturation


def test_vacuum_command(tmp_path):
    output = tmp_path / "vacuum.json"
    assert main(["vacuum", "--potential", "B", "--output", str(output)]) == 0
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["kind"] == "vacuum"
    assert record["vacuum"][0]["a_np_fm"] == pytest.approx(-23.747, abs=0.001)
    assert record["units"]["a_np_fm"] == ["a_np", "fm"]


def test_failed_point_writes_history(tmp_path):
    config = tmp_path / "test.toml"
    config.write_text(
        "[grid]\nj_max=1\nn_k=4\nn_tail=5\nn_s=4\nn_q=4\n[solver]\nmax_iterations=1\n",
        encoding="utf-8",
    )
    output = tmp_path / "error.json"
    assert main(["point", "--config", str(config), "--output", str(output)]) == 1
    row = json.loads(output.read_text(encoding="utf-8"))["eos"][0]
    assert row["status"] == "failed" and len(row["history"]) == 1
    assert "energy_mev" not in row


def test_validation_of_user_inputs(tmp_path):
    output = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as err:
        main(["point", "--kf", "nan", "--output", str(output)])
    assert err.value.code == 2
    assert not output.exists()


def test_eos_config_and_csv(tmp_path):
    import csv

    config = tmp_path / "mesh.toml"
    config.write_text(
        "[grid]\nj_max=2\nn_s=4\nn_q=4\nn_theta=48\nn_tail=24\n"
        "[solver]\nangle_average_start=true\n",
        encoding="utf-8",
    )
    output, table = tmp_path / "data.json", tmp_path / "summary.csv"
    args = ["eos", "--kf", "1.35", "1.24", "1.35", "--config", str(config)]
    assert main([*args, "--output", str(output), "--csv", str(table)]) == 0
    record = json.loads(output.read_text(encoding="utf-8"))
    first, second = record["eos"]
    assert first["settings"]["angle_average_start"] is True
    assert first["kf_fm_inv"] == 1.24 and "paper" not in first
    assert second["kf_fm_inv"] == 1.35 and second["paper"]["energy_mev"] == -13.55
    assert record["saturation"] is None
    rows = list(csv.DictReader(table.read_text(encoding="utf-8").splitlines()))
    assert rows[0]["delta_energy_mev"] == ""
    assert float(rows[1]["energy_mev"]) == second["energy_mev"]


def test_saturation_fit_and_missing_window():
    rows = [
        {
            "potential": "B",
            "status": "converged",
            "kf_fm_inv": x,
            "energy_mev": 60 * (x - 1.34) ** 2 - 14,
        }
        for x in (1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5)
    ]
    sat = saturation(rows)
    assert sat["kf_fm_inv"] == pytest.approx(1.34)
    assert sat["energy_mev"] == pytest.approx(-14)
    assert sat["incompressibility_mev"] == pytest.approx(120 * 1.34**2)
    rows[2]["status"] = "failed"
    assert saturation(rows) is None


def test_symmetry_command_and_output_protection(tmp_path):
    import numpy as np

    def record(grid):
        delta = np.arange(-12, 13) / 20
        return dict(
            kind="asymmetric",
            method="analytic test",
            samples=[
                dict(
                    status="converged",
                    density_fm3=0.16,
                    potential="B",
                    grid={"n_s": grid},
                    settings={},
                    delta=float(d),
                    energy_mev=float(-16 + 32 * d * d + 0.6 * d**4 + 0.2 * d**6),
                )
                for d in delta
            ],
        )

    source, comparison = tmp_path / "primary.json", tmp_path / "comparison.json"
    source.write_text(json.dumps(record(8)), encoding="utf-8")
    comparison.write_text(json.dumps(record(6)), encoding="utf-8")
    output, csv, plot = (
        tmp_path / "output.json",
        tmp_path / "table.csv",
        tmp_path / "figure.png",
    )
    args = [
        "symmetry",
        "--input",
        str(source),
        "--output",
        str(output),
        "--csv",
        str(csv),
        "--plot",
        str(plot),
    ]
    assert main(args) == 1
    tight = tmp_path / "tight.json"
    tight_record = record(8)
    for row in tight_record["samples"]:
        row["settings"] = {"tolerance": 1e-10}
    tight.write_text(json.dumps(tight_record), encoding="utf-8")
    primary_record = json.loads(source.read_text(encoding="utf-8"))
    for row in primary_record["samples"]:
        row["settings"] = {"tolerance": 1e-8}
    source.write_text(json.dumps(primary_record), encoding="utf-8")
    assert main([*args, "--compare", str(comparison), "--tolerance", str(tight)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["analysis"]["coefficients"]["S6_mev"]["value_mev"] == pytest.approx(
        0.2, abs=1e-8
    )
    assert result["analysis"]["coefficients"]["S6_mev"]["tolerance_shift_mev"] == pytest.approx(
        0
    )
    assert len(csv.read_text().splitlines()) == 4 and plot.stat().st_size > 1000
    before = source.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([*args, "--output", str(source)])
    assert error.value.code == 2 and source.read_bytes() == before


def test_asymmetric_failure_and_resume_validation(tmp_path):
    config, output = tmp_path / "mesh.toml", tmp_path / "samples.json"
    config.write_text(
        chr(10).join(
            [
                "[grid]",
                "j_max=0",
                "n_s=2",
                "n_q=2",
                "n_k=4",
                "n_tail=16",
                "n_theta=32",
                "[solver]",
                "max_iterations=1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    args = [
        "asymmetric",
        "--density",
        ".16",
        "--delta",
        ".1",
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    assert main(args) == 1
    record = json.loads(output.read_text(encoding="utf-8"))
    row = record["samples"][0]
    assert row["status"] == "failed" and "energy_mev" not in row
    assert len(row["history"]) == 1
    before = output.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([*args, "--density", ".17", "--resume"])
    assert error.value.code == 2 and output.read_bytes() == before


def test_symmetry_tolerance_comparison_is_recorded(tmp_path):
    delta = [-0.6, -0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45, 0.6]

    def record(tolerance, offset):
        return dict(
            kind="asymmetric",
            method="analytic test",
            samples=[
                dict(
                    status="converged",
                    density_fm3=0.16,
                    potential="B",
                    grid={"n_s": 8},
                    settings={"tolerance": tolerance},
                    delta=d,
                    energy_mev=-16 + 32 * d * d + 0.6 * d**4 + 0.2 * d**6 + offset * d * d,
                )
                for d in delta
            ],
        )

    primary, tight = tmp_path / "p.json", tmp_path / "t.json"
    primary.write_text(json.dumps(record(1e-8, 0)), encoding="utf-8")
    tight.write_text(json.dumps(record(1e-10, 0.001)), encoding="utf-8")
    output = tmp_path / "analysis.json"
    assert (
        main(
            [
                "symmetry",
                "--input",
                str(primary),
                "--tolerance",
                str(tight),
                "--output",
                str(output),
                "--csv",
                str(tmp_path / "a.csv"),
                "--plot",
                str(tmp_path / "a.png"),
            ]
        )
        == 1
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["analysis"]["coefficients"]["S2_mev"]["tolerance_shift_mev"] == pytest.approx(
        0.001
    )
