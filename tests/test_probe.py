"""Research-only probes, numerical failures and good controls."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

import op_verify
from qrec_verify import continuum as CT, molecule as MOL, probe, research as R, score as SC
from test_pair import fixture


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


def _args(tmp_path, state):
    return SimpleNamespace(instance_file=str(tmp_path / "instance.json"), state=state, mps=None, seed=1,
                           params=None, out=None, kernel=None, host_chunk=None)


@pytest.mark.parametrize("dim", [2, 3])
def test_fast_swap_and_twist_probe(dim, tmp_path, monkeypatch):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    inst = _gas(dim)
    cell = CT.cell_from_instance(inst)
    model = CT.slater_model(cell)
    v = model.init(jax.random.PRNGKey(0), np.ones((1, 2 * dim)))
    state = SimpleNamespace(model=model, variables=v, close=lambda: None)
    monkeypatch.setattr(probe.EX, "load_state", lambda *a, **kw: state)
    args = _args(tmp_path, "jax:state.py:build")
    r = probe.run(inst, args)
    assert r["pass"] and r["diagnostic_only"] and not r["qualified"], r
    assert not R.full_budget(inst, r) and "energy_total" not in r
    state.model = SimpleNamespace(apply=lambda v, x: jnp.zeros(len(x)))
    r = probe.run(inst, args)
    assert not r["pass"] and any(c["name"] == "antisymmetry" and not c["pass"] for c in r["checks"])
    state.model = SimpleNamespace(apply=lambda v, x: jnp.full(len(x), -jnp.inf))
    r = probe.run(inst, args)
    assert not r["pass"] and "no support" in r["error"]


def test_hydrogen_decay_probe(tmp_path, monkeypatch):
    import jax.numpy as jnp
    inst = MOL.small_instance("h1")
    state = SimpleNamespace(model=SimpleNamespace(apply=lambda v, x: -jnp.linalg.norm(x, axis=-1)),
                            variables={}, close=lambda: None)
    monkeypatch.setattr(probe.EX, "load_state", lambda *a, **kw: state)
    args = _args(tmp_path, "jax:state.py:build")
    r = probe.run(inst, args)
    assert r["pass"], r
    state.model.apply = lambda v, x: jnp.zeros(len(x))
    assert not probe.run(inst, args)["pass"]


@pytest.mark.parametrize("name", ["Atom/Be_q0_s0_none", "Molecule/HLi-R3.015_q0_s0_none"])
def test_atoms_in_space_probe(name, tmp_path, monkeypatch):
    """Atoms and molecules without a basis set take the checks in continuous space, not the ones of a Gaussian basis."""
    from qrec_verify import atoms, instance as I
    inst = I.load(name)
    model, variables = atoms.exponential_model(atoms.molecule_of(inst), 2.0)[:2]
    monkeypatch.setattr(probe.EX, "load_state", lambda *a, **kw: SimpleNamespace(model=model, variables=variables, kernel=None, close=lambda: None))
    r = probe.run(inst, _args(tmp_path, "jax:state.py:build"))
    assert "error" not in r and len(r["checks"]) > 3, r


def test_gaussian_determinants(tmp_path, monkeypatch):
    pytest.importorskip("pyscf")
    from qrec_verify import chem_large
    monkeypatch.setattr(chem_large, "factorised", lambda *a: pytest.fail("built the integrals"))
    inst = MOL.small_instance("h2:1.4")
    inst["params"]["basis"] = "sto-3g"
    path = tmp_path / "state.npz"
    args = _args(tmp_path, f"det:{path}")
    for value, ok in [(np.ones((2, 1)), True), (np.zeros((2, 1)), False), (np.ones((3, 1)), False)]:
        np.savez(path, phi_up=value, phi_dn=value)
        r = probe.run(inst, args)
        assert r["pass"] is ok and not r["qualified"], r


def test_mps_file_probe(tmp_path):
    from test_mps import write_mps, fake_inst
    inst = fake_inst("J1J2", 2, 2, "O", J1=1., J2=0.)
    args = _args(tmp_path, None)
    args.mps = str(tmp_path / "m.h5")
    write_mps(args.mps, [np.ones((1, 2, 1))] * 4, list(range(4)), "spin-half")
    r = probe.run(inst, args)
    assert r["pass"] and "dense_cost" in r and not r["qualified"], r
    assert not probe.run(dict(inst, n_sites=5), args)["pass"]


def test_cli_probe_lattice(tmp_path):
    args = fixture(tmp_path)
    out = tmp_path / "result.json"
    rc = op_verify.main(["probe", *args[:6], "--seed", "9", "--out", str(out)])
    result = json.loads(out.read_text())
    assert rc == 0 and result["pass"] and not result["qualified"], result
    assert result["checks"][-1]["name"] == "generic_local_energy_finite"
