"""Probe the Bonn B low-J ladder as a function of the numerical UV bound."""

from dataclasses import asdict
from pathlib import Path

from threadpoolctl import threadpool_limits

from rbhf import Grid, solve
from rbhf.matter import HoleIntegral, energy_pairs
from rbhf.model import HBARC
from rbhf.reporting import mesons, metadata, write_json

# MeV. Resolve the rapid variation around 5–7 GeV and compare the higher bounds.
CUTOFFS = (
    3000,
    4000,
    5000,
    5500,
    6000,
    6500,
    7000,
    8000,
    10000,
    12000,
    20000,
    30000,
    40000,
    60000,
)


@threadpool_limits.wrap(limits=1, user_api="blas")
def main() -> None:
    """Hold the default self-consistent mass fixed and recompute Eq. (99) for J <= 1."""
    point = solve(1.35, potential="B")
    kf = point.kf_fm_inv * HBARC
    mass = point.effective_mass_mev
    record = metadata("fixed-mass-cutoff-diagnostic")
    record.update(
        mesons=mesons([point.potential]),
        kf_fm_inv=point.kf_fm_inv,
        effective_mass_mev=mass,
        mass_grid=asdict(point.grid),
        mass_settings=asdict(point.settings),
        description="Bonn B, fixed effective mass from the default solution, J <= 1 only.",
        cutoff_study=[],
    )
    print(f"Fixed M* = {mass:.6f} MeV at kF = {point.kf_fm_inv:g} fm^-1, Bonn B")
    for limit in CUTOFFS:
        grid = Grid(j_max=1, n_k=12, n_tail=64, n_theta=96, k_max=limit)
        integral = HoleIntegral(energy_pairs(kf, grid), kf, point.potential, grid)
        waves, residual, indicator = integral.evaluate(mass)
        record["cutoff_study"].append(
            dict(
                grid=asdict(grid),
                waves_mev=waves,
                linear_residual=residual,
                min_reciprocal_gain=indicator,
            )
        )
        print(
            f"k_max={limit:5d} MeV, 1P1={waves['1P1']:+.6f} MeV, "
            f"residual={residual:.3g}, min reciprocal gain={indicator:.3g}"
        )
    target = Path("results/cutoff-diagnostic.json")
    write_json(target, record)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
