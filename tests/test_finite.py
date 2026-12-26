"""A verifier must reject invalid results even when the running maximum starts at zero."""
from types import SimpleNamespace

import numpy as np

from qrec_verify import continuum as CT, molecule as MOL, score as SC


def _gas(dim):
    return dict(instance_id="test/HEG", model=f"HEG{dim}D", lattice="square" if dim == 2 else "sc",
                n_sites=2, boundary="P", params={"N_up": 2, "N_dn": 0, "rs": 2.0}, rows=[])


def test_nan_in_transformed_configurations():
    cell = CT.cell_from_instance(_gas(2))
    x = np.array([[.2, .1, .4, .7]])
    # Finite on the original configuration only. A NaN must survive the
    # maximum reduction even if an earlier comparison had zero error.
    def lp(y):
        return np.where((y == x).all(axis=1), 0j, complex(np.nan, np.nan))
    assert all(not g["pass"] for g in CT.state_gates(lp, cell, x))
    mol = MOL.molecule_of(MOL.small_instance("h4:2"))
    x = np.arange(12, dtype=float)[None, :]
    assert not MOL.state_gates(lp, mol, x)[0]["pass"]


def test_kernel_checks_finite_and_shape(monkeypatch):
    system = SimpleNamespace(hamiltonian=None)
    x = np.ones((3, 2))
    for ref, got, ok in [(np.ones(3), np.ones(3), True), (np.ones(3), np.ones(1), False),
                         (np.full(3, np.inf), np.ones(3), False)]:
        monkeypatch.setattr(SC, "generic_local_energy", lambda *a: ref)
        with np.errstate(invalid="ignore"):
            check = SC.kernel_check(system, None, {}, None, x, ek=got)
        assert check["pass"] is ok
