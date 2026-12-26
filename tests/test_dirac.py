"""Independent equal-mass and reciprocity checks of the two-mass OBE kernel."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from rbhf.dirac import MixedProjection, _transform
from rbhf.model import Grid
from rbhf.potential import Projection


def test_helicity_lsj_transform():
    for j in range(6):
        u = _transform(j)
        assert_allclose(u @ u.T, np.eye(len(u)), atol=1e-12)


@pytest.mark.parametrize("potential", list("ABC"))
@pytest.mark.parametrize("j_max", [2, 6])
def test_two_mass_kernel_matches_existing(potential, j_max):
    p = np.array([[0.0, 80.0, 250.0, 1500.0], [30.0, 160.0, 500.0, 15000.0]])
    grid = Grid(j_max=j_max, n_theta=96)
    original = dict()
    for channel, values in Projection(p, potential, grid).blocks(600.0):
        for a, ell_a in enumerate(channel.orbitals):
            for b, ell_b in enumerate(channel.orbitals):
                original[channel.j, ell_a, ell_b, channel.spin] = values[:, a, b]
    for j, states, values in MixedProjection(p, potential, grid).blocks(600.0, 600.0):
        for a, (ell_a, spin_a) in enumerate(states):
            for b, (ell_b, spin_b) in enumerate(states):
                expected = original.get((j, ell_a, ell_b, spin_a)) if spin_a == spin_b else None
                if expected is None:
                    expected = np.zeros_like(values[:, a, b])
                assert_allclose(
                    values[:, a, b],
                    expected,
                    atol=2e-12,
                    rtol=2e-9,
                    err_msg=f"J={j}, {states[a]} - {states[b]}",
                )


def test_unequal_mass_reciprocity():
    p = np.array([[0.0, 100.0, 250.0, 700.0]])
    projection = MixedProjection(p, "B", Grid(j_max=2, n_theta=48))
    for j, states, values in projection.blocks(580.0, 630.0):
        assert_allclose(
            values,
            values.transpose(0, 2, 1, 4, 3),
            atol=2e-12,
            rtol=2e-9,
            err_msg=f"J={j}, states={states}",
        )
