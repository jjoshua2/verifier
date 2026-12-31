"""Every occupied spin sector needs the prescribed twist."""
import numpy as np
import pytest
from qrec_verify import continuum as ct


@pytest.mark.parametrize("lattice,dim", [("square", 2), ("bcc", 3), ("fcc", 3)])
@pytest.mark.parametrize("angle", [0., .25])
@pytest.mark.parametrize("populations", [(1, 1), (1, 0), (0, 1)])
def test_twist_each_occupied_spin(lattice, dim, angle, populations):
    a, b = populations
    cell = ct.make_cell(dim, lattice, a, b, 5., [angle] * dim)
    x = (np.random.default_rng(71).random((16, a + b, dim)) @ cell.A).reshape(16, -1)

    def passed(delta):
        def lp(y):
            r = y.reshape(len(y), a + b, dim)
            return 1j * (r.sum(1) @ cell.ks + r[:, -1, :] @ delta)
        return next(g["pass"] for g in ct.state_gates(lp, cell, x) if g["name"] == "twist")

    assert passed(np.zeros(dim))
    for direction in cell.B:
        assert not passed(direction * .25)
