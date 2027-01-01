"""Atoms and molecules with ccECP, BFD, Stuttgart and eCEPP pseudopotentials (qrec_verify/ecp.py).

    python -m pytest tests/test_pseudopotentials.py
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax.config.update("jax_enable_x64", True)
from qrec_verify import atoms as A, ecp as E, instance as I, research as R  # noqa: E402
from qrec_verify.continuum import logpsi_fn  # noqa: E402

ROWS = [d for p in sorted([*(ROOT / "instances/Atom").glob("*.json"), *(ROOT / "instances/Molecule").glob("*.json")])
        if (d := json.loads(p.read_text()))["params"].get("variant")]
BY = {d["instance_id"].split("/")[1]: d for d in ROWS}
quiet = dict(log=lambda *_: None)


def test_every_instance():
    """146 rows get their table on the right nuclei, with the electron counts of the row."""
    for name, d in BY.items():
        mol, p = A.molecule_of(d), d["params"]
        assert mol.potentials and all(("polarization" in t) == name.endswith("_ecepp") for _, t in mol.potentials)
        assert mol.n == p["N_up"] + p["N_dn"] == I.expected_dof(d) == d["n_electrons"] and I.per_site_divisor(d) == 1.0
        for a, t in mol.potentials:
            assert mol.charges[a] == mol.all_electron[a] - t["core"] and mol.all_electron[a] > 2
        # the core potential cancels the attraction at the nucleus but for Stuttgart: -Z / r + Z exp(-a r^2) / r
        if name.endswith(("ccecp", "bfd", "ecepp", "eceppnocpp")):
            assert all(sum(c for q, _, c in t["channels"]["local"] if q == -1) == mol.charges[a] for a, t in mol.potentials)
    assert len(ROWS) == 146


@pytest.mark.parametrize("name", ["Li_q0_s1_none_ccecp", "Kr_q0_s0_none_ccecp", "HLi-R3.01392_q0_s0_none_stu", "Li_q0_s1_none_ecepp",
                                  "Li_q0_s1_none_eceppnocpp", "BH3-cccbdbexp_q0_s0_none_ecepp"])
def test_the_floor_is_below_the_rows(name):
    d = BY[name]
    low = A.floor(A.molecule_of(d))
    listed = min(r["energy"] for r in d["rows"])
    assert low < listed
    if name.startswith("Li_"):                               # one electron: the floor is the exact energy, less its margin
        assert listed - low < 1e-3


def test_the_grid_of_the_floor_on_hydrogen():
    exact = -9 / 2 - 4 * 9 / 8                               # charge 3, five electrons of one spin: 1s, 2s and 2p
    assert exact * 1.0021 < E.atom_levels(3.0, None, 5, 1.0) < exact


@pytest.mark.parametrize("change", [dict(variant="ccECP (Annaberdiyev et al.), frozen core"), dict(core_electrons=4), dict(variant="GTH"),
                                    dict(variant="ccecp (N; H all-electron)"), dict(cutoff=1.0)])
def test_other_potentials_are_refused(change):
    d = json.loads(json.dumps(BY["C_q0_s2_none_ccecp"]))
    d["params"].update(change)
    with pytest.raises(ValueError):
        A.molecule_of(d)


def test_a_potential_in_a_gaussian_basis_is_refused():
    """The integrals of chem.py are all-electron ones. No row of QMBL asks for both."""
    from qrec_verify import chem
    d = BY["Be_q0_s0_none_ccecp"]
    both = dict(d, params=dict(d["params"], basis="cc-pVDZ"))
    assert chem.is_chem(both)
    for call in (chem.params, chem.molecule, chem.integrals):
        with pytest.raises(ValueError, match="pseudopotential"):
            call(both)


def test_nothing_is_assumed_about_a_potential():
    """The wording for second-row atoms with all-electron first-row ones needs each atom to be one of the two; a channel above f is refused."""
    words = dict(variant="ccecp", variant_note="ccECP on the second-row atoms (Na-Ar) only; first-row atoms and H all-electron")
    assert set(E.assignment(words, ["Si", "O", "H"])) == {"Si"}
    with pytest.raises(ValueError):
        E.assignment(words, ["Si", "Fe"])
    mol = A.molecule_of(BY["Li_q0_s1_none_ccecp"])
    t = json.loads(json.dumps(mol.potentials[0][1]))
    t["channels"]["4"] = [[0, 1.0, 1.0]]
    with pytest.raises(ValueError, match="angular momentum 4"):
        E.energy_fn(replace(mol, potentials=((0, t),)), lambda x: -x[:, 0] ** 2 + 0j)


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_a_projector_that_is_not_a_number_fails(bad):
    mol = A.molecule_of(BY["Li_q0_s1_none_ccecp"])
    x = np.random.default_rng(0).normal(size=(4, 3)) * 0.5
    good = lambda y: -jnp.linalg.norm(y, axis=-1) + 0j                      # noqa: E731
    assert E.gate(mol, good, x)["pass"]
    # only configurations that the sampler never gave: the turned electron
    other = lambda y: jnp.where(jnp.min(jnp.max(jnp.abs(y[:, None] - x[None]), -1), 1) < 1e-14, good(y), bad)     # noqa: E731
    r = E.gate(mol, other, x)
    assert not r["pass"] and r["value"] == math.inf


def test_a_comparison_that_overflows_fails():
    """Both values can be finite and their difference and size not, and inf / inf is no number."""
    big = 1.7e308 + 1.7e308j
    for a, b in ((big, -big), (-big, big), (np.nan, 1.0), (1.0, np.nan), (np.inf, np.inf), (1.0, complex(0, np.inf))):
        assert E.mismatch(a, b) == math.inf
    big = np.finfo(float).max                                                  # finite numbers whose size is not
    assert E.mismatch(big, complex(big, big)) == E.mismatch(complex(big, big), complex(big, big)) == E.mismatch(big, -big) == math.inf
    x = np.finfo(float).max / math.sqrt(2)
    y = np.nextafter(x, np.inf)                                                # only the size of the second one overflows
    assert E.mismatch(complex(y, y), complex(x, x)) == E.mismatch(complex(x, x), complex(y, y)) == math.inf
    assert E.mismatch(2.0 + 0j, 2.0) == 0.0 and E.mismatch(-3.0, -4.0) == 0.25 and E.mismatch(0.5, 0.0) == 0.5


@pytest.mark.parametrize("second", [False, True])
def test_rules_and_turns(second):
    from scipy.special import sph_harm_y
    q, w = E.rule(second)
    th, ph = np.arccos(np.clip(q[:, 2], -1, 1)), np.arctan2(q[:, 1], q[:, 0])
    assert w.sum() == pytest.approx(1) and len(q) == (26 if second else 12)
    for l in range(1, 8 if second else 6):
        assert max(abs(np.sum(w * sph_harm_y(l, m, th, ph))) for m in range(-l, l + 1)) < 1e-14
    mol = E.PseudoMolecule(np.zeros((1, 3)), np.array([4.0]), 2, 2, potentials=((0, E.tables()["ccecp"]["C"]),), salt=5)
    x = np.random.default_rng(0).normal(size=(20000, 12))
    T = np.asarray(E.turns(mol, jnp.asarray(x))).reshape(-1, 3, 3)
    assert np.allclose(T @ np.swapaxes(T, 1, 2), np.eye(3), atol=1e-12) and np.allclose(np.linalg.det(T), 1)
    # moments of the uniform distribution over turns: <R> = 0, <R_ij^2> = 1/3, <R_ij^4> = 1/5
    assert np.abs(T.mean(0)).max() < 0.01 and np.abs((T ** 2).mean(0) - 1 / 3).max() < 0.01 and np.abs((T ** 4).mean(0) - 0.2).max() < 0.01
    again = np.asarray(E.turns(mol, jnp.asarray(x[:50])))
    assert np.array_equal(again.reshape(-1, 3, 3), T[:200])
    assert not np.allclose(np.asarray(E.turns(replace(mol, salt=6), jnp.asarray(x[:50]))), again)


@pytest.mark.parametrize("l", [0, 1, 2])
def test_projector_on_one_electron(l):
    """psi = Y_l0 f(r) + a constant: the projector on l' gives (its own part) / psi, for every l' of krypton's table."""
    t = E.tables()["ccecp"]["Kr"]
    mol = E.PseudoMolecule(np.zeros((1, 3)), np.array([8.0]), 1, 0, potentials=((0, t),), salt=1)
    P = [lambda c: 0 * c + 1, lambda c: c, lambda c: (3 * c * c - 1) / 2][l]

    def parts(r):
        d = jnp.linalg.norm(r, axis=-1)
        return P(r[..., 2] / d) * jnp.exp(-d), (0.3 + 0 * d if l else 0 * d)
    lp = lambda x: jnp.log((sum(parts(x))).astype(complex))                  # noqa: E731
    x = np.random.default_rng(2).normal(size=(64, 3)) * 0.4
    a, b = (np.asarray(v) for v in parts(jnp.asarray(x)))
    r = np.linalg.norm(x, axis=1)
    U = {k: sum(c * r ** p * np.exp(-z * r * r) for p, z, c in terms) for k, terms in t["channels"].items()}
    want = U["local"] + (U[str(l)] * a + U["0"] * b) / (a + b)
    for second in (False, True):
        m = replace(mol, second=second)
        assert np.allclose(np.asarray(E.energy_fn(m, lp)(jnp.asarray(x))), want, rtol=1e-9, atol=1e-9)
        assert E.gate(m, lp, x)["pass"]


@pytest.mark.parametrize("name,basis,second", [
    ("C_q0_s2_none_ccecp", "cc-pvdz", False), ("C_q0_s2_none_ccecp", "cc-pvdz", True), ("Si_q0_s2_none_bfd", "cc-pvdz", False),
    ("N_q0_s3_none_stu", "cc-pvdz", True), ("Kr_q0_s0_none_ccecp", "cc-pvdz", True), ("HLi-R3.01392_q0_s0_none_stu", "cc-pvdz", False),
    ("Be_q0_s0_none_ecepp", "cc-pvdz", False), ("HLi-R3.01392_q0_s0_none_ecepp", "cc-pvdz", True), ("C_q0_s2_none_ecepp", "cc-pvdz", True),
    ("O_q0_s2_none_eceppnocpp", "cc-pvdz", False), ("Sc_q0_s1_none_ccecp", "lanl2dz", False)])
def test_hartree_fock_determinants(name, basis, second):
    """pyscf's determinant with pyscf's own integrals of the potential, sampled by the verifier."""
    pytest.importorskip("pyscf")
    d = BY[name]
    model, v, exact, info = A.uhf_model(d, basis)
    card = A.evaluate(d, model, v, seed=3, second=second, min_samples=2 ** 13, **quiet)
    assert info["converged"] and abs(card["energy_total"] - exact) < 4 * card["sigma_total"], (exact, card["energy_total"])
    assert {g["name"] for g in card["physics_gates"]} >= {"pseudopotential", "floor"} and all(g["pass"] for g in card["physics_gates"])
    problem = R.gate_evidence(d, dict(card, physics_gates=[g for g in card["physics_gates"] if g["name"] != "pseudopotential"]))
    assert problem                                           # the audit asks for the check of the potential


def test_leaving_the_projector_out_is_seen():
    """The energy with the nonlocal part dropped differs by many error bars, so the determinant tests do see it."""
    pytest.importorskip("pyscf")
    d = BY["C_q0_s2_none_ccecp"]
    mol = A.molecule_of(d)
    model, v, *_ = A.uhf_model(d, "cc-pvdz")
    x = jnp.asarray(A.start_positions(np.random.default_rng(0), mol, 256))
    lp = logpsi_fn(model, v)
    assert float(jnp.mean(E.energy_fn(mol, lp)(x).real - E.local_fn(mol)(x))) > 0.1


def test_core_polarization():
    """Lithium's one valence electron: the lowest level of the radial equation is just below the listed energies, -0.19783 with core
    polarization and -0.19585 without. For two nuclei and three electrons, the compiled term equals the field written out."""
    for name, listed in (("Li_q0_s1_none_ecepp", -0.19783), ("Li_q0_s1_none_eceppnocpp", -0.19585)):
        t = dict(A.molecule_of(BY[name]).potentials)[0]
        level = E.atom_levels(1.0, t, 1, 1.0) / 1.002
        assert BY[name]["rows"][0]["energy"] == listed and listed - 5e-5 < level < listed
    mol = E.PseudoMolecule(np.array([[0, 0, 0], [0, 0, 3.0]]), np.array([1.0, 1.0]), 2, 1, potentials=((0, E.tables()["ecepp"]["Li"]),))
    bare = replace(mol, potentials=((0, {k: v for k, v in mol.potentials[0][1].items() if k != "polarization"}),))
    x = np.random.default_rng(0).normal(size=(5, 9)) * 2
    ours = np.asarray(E.local_fn(mol)(jnp.asarray(x)) - E.local_fn(bare)(jnp.asarray(x)))
    for e, y in zip(ours, x.reshape(5, 3, 3)):
        F = np.array([0, 0, -1 / 9])
        for r in y:
            s = math.sqrt(sum(r * r))
            F = F + r / s ** 3 * (1 - math.exp(-s * s / 0.9152 ** 2)) ** 2
        assert abs(e + 0.1907 / 2 * sum(F * F)) < 1e-13
    lp = lambda x: -jnp.sum(jnp.linalg.norm(x.reshape(-1, 3, 3), axis=-1), axis=1) + 0j       # noqa: E731
    assert E.gate(mol, lp, x)["pass"]


def test_leaving_the_core_polarization_out_is_seen():
    """The determinants of the two beryllium rows are the same function; the energies differ by the term's mean, 5 mhartree."""
    pytest.importorskip("pyscf")
    (*_, a, _), (*_, b, _) = (A.uhf_model(BY[f"Be_q0_s0_none_{v}"], "cc-pvdz") for v in ("ecepp", "eceppnocpp"))
    assert -8e-3 < a - b < -3e-3


def test_an_estimated_floor_is_not_called_a_bound():
    assert "lower_bound" not in A.info(BY["Li_q0_s1_none_ecepp"]) and A.info(BY["Li_q0_s1_none_ecepp"])["estimated_lower_bound"] < 0


def test_the_note_on_listed_energies():
    assert "core polarization" in A.info(BY["Be_q0_s0_none_ecepp"])["note"]
    assert not any("note" in A.info(BY[k]) for k in ("Li_q0_s1_none_ecepp", "Be_q0_s0_none_eceppnocpp"))


def test_no_record_where_the_listed_energy_has_another_hamiltonian():
    """A pair of a beryllium row with core polarization says so and claims nothing. The same numbers do get a gap without it."""
    from research_cards import comparison_pair
    import op_verify as OV
    for v, other in (("ecepp", True), ("eceppnocpp", False)):
        inst = BY[f"Be_q0_s0_none_{v}"]
        a, b = comparison_pair(inst, -1.02)
        r = OV.combine(inst, a, b)
        assert ("cannot be compared" in r.get("listed_energies", "")) == other == (r["gap"] is None)
        assert not (other and r["new_record"]) and (r["target"] is None) == other


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("v,other", [("ecepp", True), ("eceppnocpp", False)])
def test_no_claim_where_the_listed_energy_has_another_hamiltonian(v, other, listed):
    """A pair without any problem is verified. It is ready for a claim only where the listed energies mean the same, listed or not."""
    from research_cards import comparison_pair
    import op_verify as OV
    inst = BY[f"Be_q0_s0_none_{v}"]
    inst = inst if listed else dict(inst, rows=[])
    a, b = comparison_pair(inst, -1.02)
    r = OV.combine(inst, a, b)
    assert r["verified"] and r["claim_ready"] != other
    assert bool(r.get("first_state_candidate")) == (not other and not listed) and bool(r["new_record"]) == (not other and listed)


def test_mixed_pseudopotential_pair_has_no_comparison():
    from research_cards import comparison_pair
    import op_verify as OV
    inst = BY["Be_q0_s0_none_eceppnocpp"]
    a, _ = comparison_pair(inst, -1.02)
    _, b = comparison_pair(BY["Be_q0_s0_none_ecepp"], -1.02)
    assert a["hamiltonian_sha256"] != b["hamiltonian_sha256"]
    r = OV.combine(inst, a, dict(b, instance_id=inst["instance_id"]))
    assert not r["verified"] and not r["new_record"] and "gap" not in r and "energy_total" not in r


def test_a_basis_instance_has_no_such_note():
    d = json.loads((I.INSTANCES / "Atom" / "Be_q0_s0_sto3g.json").read_text())
    assert A.not_comparable(d) is None
    assert sum(A.not_comparable(x) is not None for x in ROWS) == 13


@pytest.mark.parametrize("v", ["ecepp", "eceppnocpp"])
def test_no_margin_where_the_listed_energy_has_another_hamiltonian(v):
    inst = BY[f"Be_q0_s0_none_{v}"]
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), 1.0), seed=3, min_samples=2 ** 12, max_hours=0.5, **quiet)
    against = {"record", "margin_per_site", "z_vs_record", "beats_qmbl_bar", "beats_project_bar"} & set(card)
    assert card["energy_total"] is not None and ("listed_energies" in card) == (v == "ecepp") == (not against)


@pytest.mark.parametrize("key,claims", [("Atom/Be_q0_s0_none_ecepp", False), ("Atom/Be_q0_s0_none_eceppnocpp", True), ("Atom/Be_q0_s0_none", True)])
def test_no_claim_against_another_hamiltonian(key, claims):
    """score.claim_rule goes by the instance, whether or not the card carries the note."""
    from qrec_verify import score as SC
    inst = I.load(key)
    e = I.target(inst)["energy"] - 0.01
    card = dict(qualified=True, energy_total=e, energy_per_site=e, sigma_total=1e-3, sigma_per_site=1e-3)
    for c in (card, dict(card, listed_energies="not comparable")):
        out = SC.claim_rule(inst, c)
        assert out["claim"] == claims and out["n_qualified"] == 1 and ("cannot be compared" in out.get("why_not", "")) != claims
