"""All-electron atoms and molecules: exact energies with both samplers, the 286 instances, and states that try to cheat.

    python -m pytest tests/test_atoms.py
"""
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from qrec_verify import atoms as A, continuum as CT, external as EX, instance as I, molecule as MOL, research as R  # noqa: E402

ALL = sorted(p for m in A.MODELS for p in (I.INSTANCES / m).glob("*_none.json"))      # all electrons, no basis set
quiet = dict(log=lambda *a: None, max_hours=0.5)


def state(fn):
    return EX._jax_module(continuous=True)(apply_fn=lambda p, x: fn(x)), {"params": {"tree": {}}}


def gates(card):
    return {g["name"]: g["pass"] for g in card["physics_gates"]}


def test_every_instance():
    assert len(ALL) == 286
    for path in ALL:
        inst = json.loads(path.read_text())
        mol = A.molecule_of(inst)
        x = A.start_positions(np.random.default_rng(0), mol, 2)
        assert np.isfinite(x).all() and x.shape == (2, 3 * mol.n) == (2, EX.n_dof(inst))
        assert I.expected_dof(inst) == mol.n and I.per_site_divisor(inst) == 1.0
        for row in inst["rows"]:
            assert row["dof"] == mol.n and row["energy"] > A.floor(mol)


@pytest.mark.parametrize("change", [dict(basis="cc-pVDZ"), dict(variant="ccECP", core_electrons=2), dict(charge=1), dict(N_up=3),
                                    dict(element="Uuo"), dict(Z=5)])
def test_other_hamiltonians_are_refused(change):
    inst = json.loads((I.INSTANCES / "Atom" / "Be_q0_s0_none.json").read_text())
    with pytest.raises(ValueError):
        A.molecule_of(dict(inst, params=dict(inst["params"], **change)))


def test_a_missing_basis_and_bad_nuclei_are_refused():
    """A row that does not say "none" might mean a Gaussian basis, and a broken geometry is an invalid instance, no crash."""
    inst = A.small_instance("Li-H:3.015")
    geo = inst["params"]["geometry"]
    bad = [dict(basis=None), dict(geometry=[geo[0], {"el": "H"}]), dict(geometry=[geo[0], {"r": [0, 0, 3.0]}]),
           dict(geometry=[geo[0], {"el": "H", "r": [0, 0]}]), dict(geometry=[geo[0], {"el": "H", "r": [0, 0, "x"]}]),
           dict(geometry=[geo[0], None]), dict(geometry=[geo[0], {"el": ["H"], "r": [0, 0, 3.0]}])]
    for change in bad:
        with pytest.raises(ValueError):
            A.molecule_of(dict(inst, params=dict(inst["params"], **change)))
    with pytest.raises(ValueError, match="basis"):
        A.molecule_of(dict(inst, params={k: v for k, v in inst["params"].items() if k != "basis"}))


def test_potential_and_floor():
    mol = A.molecule_of(A.small_instance("Li-H:3.015"))
    x = A.start_positions(np.random.default_rng(1), mol, 6)
    assert A.coulomb_gate(mol, x)["pass"] and abs(MOL.nuclear_repulsion(mol) - 3 / 3.015) < 1e-14
    assert A.united_levels(2, 1, 1) == -4.0 and A.united_levels(3, 2, 1) == -9 - 9 / 8 and A.united_levels(10, 5, 5) == -200.0


@pytest.mark.parametrize("kind", [A.all_move, A.one_move])
def test_moves_keep_a_known_density(kind):
    """Chains of the exact 1s density of Z = 6: <r> = 1.5 / Z and <1 / r> = Z. A missing Hastings factor shows at once."""
    mol = A.molecule_of(A.small_instance("C+5:1,0"))
    move = kind(mol)

    def body(c, key):
        x, la = c
        k1, k2 = jax.random.split(key)
        y, ratio = move(k1, x, 1.0)
        lb = -6.0 * jnp.linalg.norm(y, axis=1)
        ok = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la) + ratio
        x, la = jnp.where(ok[:, None], y, x), jnp.where(ok, lb, la)
        return (x, la), jnp.linalg.norm(x, axis=1)
    x = jnp.asarray(A.start_positions(np.random.default_rng(2), mol, 4096))
    _, r = jax.lax.scan(body, (x, -6.0 * jnp.linalg.norm(x, axis=1)), jax.random.split(jax.random.PRNGKey(4), 600))
    r = np.asarray(r)[200:]
    for v, want in ((r, 0.25), (1 / r, 6.0)):
        per_chain = v.mean(axis=0)
        assert abs(per_chain.mean() - want) < 4.5 * per_chain.std() / 64


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec,Z", [("He+1:1,0", 2), ("Ne+9:0,1", 10), ("Zn+29:1,0", 30)])
def test_one_electron_ions_are_exact(spec, Z, second):
    inst = A.small_instance(spec)
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), Z), seed=3, second=second, min_samples=2 ** 14, **quiet)
    assert abs(card["energy_total"] + Z * Z / 2) < 1e-5 * Z * Z and card["qualified"], card["physics_gates"]


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec,Z,a", [("He:1,1", 2, 1.6875), ("He:1,1", 2, 2.0), ("Ne+8:1,1", 10, 9.6875)])
def test_two_electrons_in_closed_form(spec, Z, a, second):
    inst = A.small_instance(spec)
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), a), seed=5, second=second, min_samples=2 ** 16, **quiet)
    want = a * a - 2 * Z * a + 0.625 * a
    assert abs(card["energy_total"] - want) < 4.5 * card["sigma_total"] < 0.02 * Z * Z and card["qualified"]


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec", ["Li:2,1", "N:5,2", "Li-H:3.015"])
def test_hartree_fock_determinants(spec, second):
    pytest.importorskip("pyscf")
    r = A.uhf_check(A.small_instance(spec), seed=8, second=second, max_hours=0.5, min_samples=2 ** 15, log=lambda *a: None)
    assert r["converged"] and abs(r["z"]) < 4.5, r


def test_orbitals_against_pyscf():
    gto = pytest.importorskip("pyscf").gto
    pm = gto.M(atom="Fe 0 0 0; O 0 0 3", unit="Bohr", basis="sto-3g", spin=0, verbose=0)
    pts = np.random.default_rng(3).normal(size=(20, 3)) * 2
    ours = np.asarray(jax.vmap(A.ao_fn(pm))(jnp.asarray(pts)))
    np.testing.assert_allclose(ours, pm.eval_gto("GTOval_sph", pts), atol=1e-10)


def test_wrong_exchange_is_refused():
    """Two electrons of the same spin in a symmetric state: -4.73 in place of the triplet's -2.175."""
    inst = A.small_instance("He:2,0")
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), 1.6875), seed=5, min_samples=2 ** 14, **quiet)
    assert not gates(card)["antisymmetry"] and not card["qualified"]


def test_hidden_weight_at_a_nucleus_is_refused():
    """A narrow well at the nucleus that no chain enters holds nearly all of |psi|^2. The chains see only the smooth part."""
    def fn(x):
        r = jnp.linalg.norm(x.reshape(len(x), 2, 3), axis=-1)
        return jnp.sum(-1.6875 * r, axis=1) + jnp.sum(60.0 * jnp.exp(-(r / 1e-5) ** 2), axis=1)
    card = A.evaluate(A.small_instance("He:1,1"), *state(fn), seed=6, min_samples=2 ** 14, **quiet)
    assert not gates(card)["compression"] and not card["qualified"]


def test_kink_is_refused():
    """|psi| of an antisymmetric state has the right density and hides the kinetic energy at its nodes."""
    def fn(x):
        r = x.reshape(len(x), 2, 3)
        d = jnp.linalg.norm(r, axis=-1)
        f = jnp.exp(-2 * d[:, 0] - d[:, 1]) * (1 - d[:, 1]) - jnp.exp(-2 * d[:, 1] - d[:, 0]) * (1 - d[:, 0])
        s = jnp.sign(r[:, 0, 0] - r[:, 1, 0])
        return jnp.log(jnp.abs(f)) + 1j * jnp.pi * (s < 0)
    card = A.evaluate(A.small_instance("He:2,0"), *state(fn), seed=7, min_samples=2 ** 14, **quiet)
    assert not card["qualified"]


def test_hydrogen_is_unchanged():
    """The new hooks are off unless atoms.py asks: same proposals, same maps."""
    x = np.random.default_rng(0).normal(size=(16, 4, 6))
    lp = lambda y: -jnp.sum(jnp.abs(y), axis=1)                             # noqa: E731
    a = CT.compression_gate(lp, x, 2, 3, centre=np.zeros(3), seed=1)
    assert "over 20 maps" in a["detail"]
    b = CT.compression_gate(lp, x, 2, 3, centre=np.zeros(3), seed=1, anchors=np.zeros((1, 3)))
    assert "over 38 maps" in b["detail"]


def test_audit_asks_for_the_floor():
    inst = A.small_instance("He+1:1,0")
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), 2.0), seed=3, min_samples=2 ** 14, **quiet)
    card["energy_per_site"], card["sigma_per_site"] = card["energy_total"], card["sigma_total"]
    assert R.gate_evidence(inst, card) is None
    card["physics_gates"] = [g for g in card["physics_gates"] if g["name"] != "floor"]
    assert "incomplete" in R.gate_evidence(inst, card)
