"""Save an independent two-hole/single-particle energy-normalization check."""

from dataclasses import asdict
from math import fsum
from pathlib import Path

import numexpr as ne
from threadpoolctl import threadpool_limits

from rbhf.asymmetric import PairIntegral, occupied_pairs, single_pairs
from rbhf.model import Grid
from rbhf.quadrature import gauss
from rbhf.reporting import metadata, write_json
from rbhf.symmetry import free_gas_coefficients


@threadpool_limits.wrap(limits=1)
def validate() -> dict:
    """Return mixed-pair V/A (MeV) from two independent integration routes."""
    first, second, m1, m2 = 290.0, 230.0, 585.0, 620.0
    total = first**3 + second**3
    record = metadata("asymmetric-validation")
    record["inputs"] = dict(
        fermi_momenta_mev=[first, second], effective_masses_mev=[m1, m2], potential="B"
    )
    record["energy_identity"] = []
    old_threads = ne.set_num_threads(1)
    try:
        for order in (4, 6, 8):
            grid = Grid(j_max=1, n_s=order, n_q=order, n_t=3, n_k=6, n_tail=28, n_theta=48)
            holes = occupied_pairs(first, second, total, grid)
            energy = fsum(
                PairIntegral(holes, first, second, "B", grid, False)
                .evaluate(m1, m2)
                .waves.values()
            )
            direct = 0.0
            for lo, hi in ((0.0, second), (second, first)):
                momenta, weights = gauss(6, lo, hi)
                for p, w in zip(momenta, weights, strict=True):
                    integral = PairIntegral(
                        single_pairs(p, second, grid), first, second, "B", grid, False
                    )
                    direct += (
                        3 / total * w * p * p * fsum(integral.evaluate(m1, m2).waves.values())
                    )
            row = dict(
                grid=asdict(grid),
                two_hole_mev=energy,
                single_particle_mev=direct,
                difference_mev=energy - direct,
            )
            record["energy_identity"].append(row)
            print(
                f"n_s=n_q={order}: Vnp/A={energy:+.10f} MeV, independent={direct:+.10f} MeV, difference={energy - direct:+.8g} MeV",
                flush=True,
            )
    finally:
        ne.set_num_threads(old_threads)
    record["free_gas"] = dict(density_fm3=0.16, coefficients_mev=free_gas_coefficients(0.16))
    print(
        "Relativistic free-gas benchmark at rho=.16 fm^-3:",
        record["free_gas"]["coefficients_mev"],
        flush=True,
    )
    return record


if __name__ == "__main__":
    write_json(Path("results/asymmetric-validation.json"), validate())
