"""Independent numerical checks for saturation fits and missing samples."""

import numpy as np
import pytest

from rbhf.full_dirac.eos import fit, stability


def test_curve_with_known_minimum_and_missing_data():
    data = [
        dict(
            density_fm3=rho,
            energy_mev=-16.0 + 230.0 / 18 * ((rho - 0.16) / 0.16) ** 2,
            mass_ratio=0.6,
            status="converged",
        )
        for rho in np.linspace(0.12, 0.2, 17)
    ]
    sat = stability(data)
    assert all(sat["stable"].values())
    assert sat["fit"]["density_fm3"] == pytest.approx(0.16)
    assert sat["fit"]["incompressibility_mev"] == pytest.approx(230.0)
    assert fit(data[:9]) is None
    assert fit(data + [data[10]]) is None
    data[6]["status"] = "failed"
    assert fit(data) is None


def test_pes_two_point_equations_and_missing_pairs():
    from scipy.interpolate import CubicSpline

    from rbhf.full_dirac.pes import PAIRS, _pairs, envelope
    from rbhf.full_dirac.solver import HoleGrid, Mesh
    from rbhf.model import MASS

    grid = HoleGrid(260.0, Mesh())
    m, u0 = 610.0, 263.0
    test = np.arange(1, 11) * grid.kf / 10
    sp = (m - MASS) * m / np.hypot(m, test) + u0
    values = np.broadcast_to(np.r_[sp, 15.0, -29.0, -13.0], (5, 3, 13))
    spline = CubicSpline(np.linspace(550.0, 670.0, 5), values)
    rows = _pairs(grid, spline, 600.0)
    assert len(rows) == len(PAIRS) == 45
    assert envelope(rows)["complete"]
    for r in rows:
        assert r["mass_ratio"] == pytest.approx(m / MASS)
        assert r["timelike_mev"] == pytest.approx(u0)
        assert r["energy_mev"] == -14.0
        assert r["energy_difference_mev"] == -1.0
    rows[0]["status"] = "failed"
    for subset in (rows, rows[1:]):
        band = envelope(subset)
        assert not band["complete"] and band["count"] == 44
        assert band["failed"] == [[1, 2]]
        assert band["energy_mev"] is None
        assert band["partial_energy_mev"]["width"] == 0.0


def test_comparison_preserves_failed_density_and_does_not_use_coarse_grid():
    from rbhf.full_dirac.comparison import compare_curves, compare_table
    from rbhf.full_dirac.reference import TABLE_KEYS

    ref = {
        "fig1": {
            "curves": {
                "energy_mev": [
                    dict(x=x, value_mev=-14.0, readout_scale_mev=0.1) for x in (1.1, 1.15, 1.2)
                ]
            }
        }
    }
    eos = [
        dict(kf_fm_inv=x, status=state, energy_mev=energy)
        for x, state, energy in [
            (1.10, "converged", -15.0),
            (1.15, "failed", 100.0),
            (1.20, "converged", -12.0),
        ]
    ]
    stats = compare_curves(ref, eos, {}, [])["fig1"]["energy_mev"]
    assert stats["count"] == 2 and stats["requested"] == 3
    assert stats["samples"][1]["calculated_mev"] is None
    assert stats["rmse_mev"] == pytest.approx(np.sqrt(2.5))
    assert stats["max_abs_mev"] == 2.0
    assert stats["samples"][0]["difference_mev"] == -1.0
    table = {"A": dict(zip(TABLE_KEYS, (0.16, -15.0, 230.0, 0.6), strict=True))}
    sat = dict(
        fit={**table["A"], "kf_fm_inv": 1.3},
        mass_at_minimum=0.61,
        energy_check_mev=0.0,
        stable=dict.fromkeys(TABLE_KEYS, True),
        spread=dict.fromkeys(TABLE_KEYS, 0.0),
    )
    runs = {
        label: {"A": {"saturation": sat if label != "paper" else {"fit": None}}}
        for label in ("refined", "paper", "check")
    }
    out = compare_table(runs, table)["A"]
    assert out["difference"]["mass_ratio"] == pytest.approx(0.01)
    assert out["paper_count_diagnostic"] is None
    assert all(out["stable"].values())


def test_raster_calibration_separates_legend_and_covered_edges():
    from rbhf.full_dirac.reference import digitize

    rgb = np.full((614, 787, 3), 255, dtype=np.uint8)
    rgb[130:161] = 192
    rgb[134:140] = [240, 0, 0]
    rgb[258:262] = [240, 0, 0]
    rgb[305:310] = [240, 0, 0]
    rgb[388:415] = 192
    rgb[410:416] = [240, 0, 0]
    fig = digitize("fig2", rgb)
    assert fig["curves"]["spatial_mev"][50]["value_mev"] == pytest.approx(-3.8297872)
    assert fig["curves"]["timelike_mev"][50]["band_pixels"] == [160, 130]
    assert "band_pixels" not in fig["curves"]["scalar_mev"][50]
    with pytest.raises(ValueError, match="recalibrate"):
        digitize("fig2", rgb[1:])


def test_incompatible_pes_checkpoint(tmp_path):
    from rbhf.full_dirac.pes import _density
    from rbhf.full_dirac.solver import Mesh, Sampling

    (tmp_path / "pes-1.3500.json").write_text("{}")
    with pytest.raises(ValueError, match="incompatible PES"):
        _density((1.35, Mesh(), Sampling(), tmp_path, True))
