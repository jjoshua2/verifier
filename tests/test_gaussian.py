"""Atoms and molecules in a Gaussian basis (qrec_verify/chem.py) against pyscf: open shells, sets from basis/, large sets.

    python -m pytest tests/test_gaussian.py
"""
import json
from pathlib import Path
import sys

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("pyscf")
jax.config.update("jax_enable_x64", True)
from adapters.mps_numpy import write_mps  # noqa: E402
from qrec_verify import chem, chem_large, external as EX, hamiltonians as Hm, instance as I, mps as MPS, score as SC  # noqa: E402

ROWS = [d for p in sorted([*(ROOT / "instances/Atom").glob("*.json"), *(ROOT / "instances/Molecule").glob("*.json")])
        if str((d := json.loads(p.read_text()))["params"]["basis"]).lower() != "none"]
BY = {d["instance_id"].split("/")[1]: d for d in ROWS}
SMALL = [k for k in BY if k.endswith("sto3g")]
SIZE = {"augccpcvqz": (46, 109), "augccpcv5z": (80, 181), "sto3g": (1, 5), "6311g": (3, 13), "roosaugdzano": (9, 23)}
quiet = dict(log=lambda *_: None)


def test_every_instance():
    """The number of functions of each published set and the electrons."""
    assert len(ROWS) == 30 and sum(chem.n_orbitals(d) > chem.MAX_ORBITALS for d in ROWS) == 20            # as RESEARCH.md says
    for name, d in BY.items():
        assert chem.is_chem(d) and not I.in_space(d) and I.per_site_divisor(d) == 1.0
        mol, p = chem.molecule(d), d["params"]
        h, heavy = SIZE[name.rsplit("_", 1)[1]]
        assert mol.nao == sum(h if mol.atom_symbol(k) == "H" else heavy for k in range(mol.natm))
        assert mol.nelec == (p["N_up"], p["N_dn"]) and I.expected_dof(d) == sum(mol.nelec) and mol.natm == d["n_sites"]
        assert EX.n_dof(d) == 2 * mol.nao


@pytest.mark.parametrize("change", [dict(variant="ccECP"), dict(charge=1), dict(N_up=1, N_dn=3, core_electrons=2)])
def test_other_hamiltonians_are_refused(change):
    d = json.loads(json.dumps(BY["Be_q0_s0_sto3g"]))
    d["params"].update(change)
    with pytest.raises(ValueError):
        chem.params(d)


@pytest.mark.parametrize("name", SMALL)
def test_exact_diagonalisation_of_open_shells(name):
    """NetKet's operator, pyscf's full CI with the verifier's integrals and pyscf's own full CI agree."""
    d = BY[name]
    e = np.linalg.eigvalsh(Hm.build(d).hamiltonian.to_dense())[0]
    f = chem.fci_energy(d)
    assert e == pytest.approx(f["fci_loewdin"], abs=1e-8) == pytest.approx(f["fci_canonical"], abs=1e-8)
    assert SC.known_state(d)["pass"]


@pytest.mark.parametrize("second", [False, True])
def test_an_open_shell_is_sampled(second):
    """The exact ground state of boron (3 up, 2 down) scores its energy with zero variance."""
    import flax.linen as nn
    import jax.numpy as jnp
    d = BY["B_q0_s1_sto3g"]
    system = Hm.build(d)
    w, v = np.linalg.eigh(system.hamiltonian.to_dense())
    psi, hi = v[:, 0].astype(complex), system.hilbert

    class Table(nn.Module):
        @nn.compact
        def __call__(self, x):
            return jnp.log(self.param("psi", lambda _: jnp.asarray(psi))[hi.states_to_numbers(x)])
    ser = SC.collect_adaptive(system, Table(), {"params": {"psi": jnp.asarray(psi)}},
                              (SC.second_sampler if second else SC.default_sampler)(system, d), seed=2, n_burn=64, block=16,
                              min_samples=2048, sigma_target_total=None, max_seconds=600, **quiet)
    x = np.asarray(ser["e_loc"])
    assert np.allclose(x[np.isfinite(x)], w[0], atol=1e-7) and x.size >= 2048


def test_an_element_that_a_set_lacks_is_refused():
    with pytest.raises(ValueError, match="no aug-cc-pCV5Z functions for Na"):
        chem.basis_set("aug-cc-pCV5Z", ["Na"])


def _hf(d):
    """pyscf's closed-shell or restricted open-shell Hartree-Fock."""
    from pyscf import scf
    mol = chem.molecule(d)
    return (scf.RHF if mol.spin == 0 else scf.ROHF)(mol).run(conv_tol=1e-11)


def unchecked_reference(inst):
    """Some occupied subspaces give good HF energies despite instability
    elsewhere. Preserve that low-level test. Never score these full bases.
    """
    with pytest.raises(ValueError, match="unstable Loewdin"):
        chem_large.preflight(inst)
    mol = chem.molecule(inst)
    X = chem.loewdin(mol.intor("int1e_ovlp"))
    h = X.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ X
    Lp = chem_large.to_orbitals(chem_large.cholesky_ao(mol), X)
    return dict(X=X, n_orb=mol.nao, h=0.5 * (h + h.T), Lp=Lp, e_nuc=mol.energy_nuc())


@pytest.mark.parametrize("name,listed", [("Be_q0_s0_augccpcv5z", -14.57301), ("Li_q0_s1_augccpcv5z", -7.432747)])
def test_the_listed_energies_of_the_core_set(name, listed, tmp_path):
    """Li and Be in aug-cc-pCV5Z, read from Psi4's copy. The smallest overlap is 6e-7 to 1e-6, where pyscf drops a combination of the
    functions and loses 0.2 mhartree. In all of the space, unrestricted Hartree-Fock gives the listed energies, and the
    verifier the same for its determinant."""
    from pyscf import scf
    d = BY[name]
    mol, (nu, nd) = chem.molecule(d), (d["params"]["N_up"], d["params"]["N_dn"])
    X = chem.loewdin(mol.intor("int1e_ovlp"))
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-11

    def levels(f, s, **_):
        e, c = zip(*(np.linalg.eigh(X.T @ f[k] @ X) for k in (0, 1)))
        return np.array(e), np.array([X @ q for q in c])
    mf.eig = levels
    mf.kernel()
    assert mf.converged and abs(mf.e_tot - listed) < 5e-6
    ints = unchecked_reference(d)
    phi = [np.linalg.solve(ints["X"], mf.mo_coeff[k][:, :n]) for k, n in ((0, nu), (1, nd))]
    assert min(chem_large.det_energy(ints, *phi), chem_large.det_energy(ints, *phi[::-1])) == pytest.approx(mf.e_tot, abs=1e-7)


@pytest.mark.parametrize("name", ["O_q0_s2_sto3g", "H2O-ge8915f_q0_s0_6311g", "H2O-ge8915f_q0_s0_roosaugdzano"])
def test_a_determinant_as_mps_and_as_det(name, tmp_path):
    """pyscf's Hartree-Fock determinant as a matrix product state in its own orbitals, and in the Loewdin orbitals."""
    d = BY[name]
    mf, (nu, nd) = _hf(d), (d["params"]["N_up"], d["params"]["N_dn"])
    n = nu + 0
    ts = [np.eye(4)[3 if k < nd else 1].reshape(1, 4, 1) for k in range(n)]
    path = write_mps(str(tmp_path / "s.h5"), ts, range(n), "electron", energy=mf.e_tot, orbitals=mf.mo_coeff[:, :n])
    card = MPS.evaluate(d, path, seed=1, n_samples=16, **quiet)
    assert card["qualified"] and card["energy_total"] == pytest.approx(mf.e_tot, abs=1e-8)
    ints = chem_large.factorised(d)
    phi = np.linalg.solve(ints["X"], mf.mo_coeff)
    assert chem_large.det_energy(ints, phi[:, :nd], phi[:, :nu]) == pytest.approx(mf.e_tot, abs=1e-8)
    listed = min(r["energy"] for r in d["rows"])
    if name.endswith("6311g"):
        assert mf.e_tot == pytest.approx(listed, abs=5e-4)
    else:          # two listed Hartree-Fock values are not reached in the row's own spin state or basis (RESEARCH.md)
        assert abs(mf.e_tot - listed) > 3e-3


def test_a_large_set(tmp_path):
    """LiH in aug-cc-pCVQZ, 155 functions: the determinant from Cholesky vectors and as a matrix product state."""
    d = BY["HLi-R3.015_q0_s0_augccpcvqz"]
    mf = _hf(d)
    ts = [np.eye(4)[3 if k < 2 else 0].reshape(1, 4, 1) for k in range(6)]
    path = write_mps(str(tmp_path / "s.h5"), ts, range(6), "electron", energy=mf.e_tot, orbitals=mf.mo_coeff[:, :6])
    assert MPS.evaluate(d, path, seed=1, n_samples=16, **quiet)["energy_total"] == pytest.approx(mf.e_tot, abs=1e-8)
    ints = unchecked_reference(d)
    phi = np.linalg.solve(ints["X"], mf.mo_coeff[:, :2])
    assert chem_large.det_energy(ints, phi, phi) == pytest.approx(mf.e_tot, abs=1e-7)
    assert mf.e_tot == pytest.approx(-7.98737, abs=2e-4)                   # close to the Hartree-Fock limit of LiH at 3.015 bohr


@pytest.mark.parametrize("second", [False, True])
def test_two_electrons_move_at_once(second):
    """A state on a few determinants two hops apart, with nothing in between, and one on all of them: every chain visits
    them all, in proportion to |psi|^2. With single hops alone a chain never leaves the determinant where it starts."""
    import jax.numpy as jnp
    d = BY["Be_q0_s0_sto3g"]
    system = Hm.build(d)
    x = np.asarray(system.hilbert.all_states())
    n = system.n_sites

    def row(dn, up):
        v = np.zeros(2 * n)
        v[list(dn)] = v[[n + u for u in up]] = 1
        return int(np.nonzero((x == v).all(1))[0][0])
    few = [row((0, 1), (0, 1)), row((0, 2), (0, 3)), row((0, 3), (0, 4)), row((1, 4), (0, 2))]
    p = np.zeros(len(x))
    p[few] = [4, 1, 2, 3]
    make = SC.second_sampler if second else SC.default_sampler

    def visits(sampler, prob, block=2000):
        table = jnp.asarray(0.5 * np.log(np.maximum(prob, 1e-300)))
        f = lambda _, s: table[system.hilbert.states_to_numbers(s)]                    # noqa: E731
        start = jnp.asarray(x[np.resize(np.nonzero(prob)[0], sampler.n_chains)], dtype=sampler.dtype)
        s = sampler.init_state(f, {}, seed=5).replace(σ=start)
        out, _ = sampler.sample(f, {}, state=sampler.reset(f, {}, state=s), chain_length=block)
        ix = np.asarray(system.hilbert.states_to_numbers(np.asarray(out).reshape(-1, 2 * n))).reshape(sampler.n_chains, block)
        return np.stack([(ix == k).mean(1) for k in range(len(x))], 1)
    v = visits(make(system, d), p)
    assert (v[:, few] > 0).all()
    np.testing.assert_allclose(v.mean(0), p / p.sum(), atol=0.01)
    old = visits(SC.fermion_sampler(system, d_max=2 if second else 1), p)
    assert (old > 0).sum(1).max() == 1
    q = np.random.default_rng(1).random(len(x)) ** 2
    np.testing.assert_allclose(visits(make(system, d), q).mean(0), q / q.sum(), atol=0.002)


@pytest.mark.parametrize("second", [False, True])
def test_one_orbital_has_no_two_electron_move(second):
    """Hydrogen in STO-3G has one function and no other orbital to go to, so the sampler is built without that move."""
    d = json.loads(json.dumps(BY["B_q0_s1_sto3g"]))
    d.update(instance_id="test/H", n_electrons=1, rows=[])
    d["params"].update(element="H", Z=1, N_up=1, N_dn=0)
    system = Hm.build(d)
    sampler = SC.second_sampler(system, d) if second else SC.default_sampler(system, d)
    assert len(sampler.rule.rules) == 2


@pytest.mark.parametrize("name", ["Hchain/chain_10_O_R1_ccpvdz", "Hchain/chain_10_O_R1.4_ccpvtz"])
def test_unstable_full_basis_fails_before_two_electron_work(name, monkeypatch):
    from pyscf import ao2mo
    inst = I.load(name)
    monkeypatch.setattr(ao2mo, "kernel", lambda *a, **k: pytest.fail("built dense integrals"))
    monkeypatch.setattr(chem_large, "cholesky_ao", lambda *a, **k: pytest.fail("built Cholesky vectors"))
    with pytest.raises(ValueError, match="unstable Loewdin"):
        chem_large.preflight(inst)
    with pytest.raises(ValueError, match="unstable Loewdin"):
        Hm.build(inst)


def test_dense_and_factorised_have_independent_integral_checks():
    from pyscf import ao2mo
    inst = BY["Be_q0_s0_sto3g"]
    dense = chem.integrals(inst)
    mol, X, h = (dense[key] for key in ("mol", "X", "h"))
    fac = chem_large.factorised(inst)
    assert fac["integral_checks"]["cd_rank"] == len(fac["Lp"])
    assert fac["integral_checks"]["cd_tol"] == fac["cd_tol"]
    for ints in dense, fac:
        report = ints["integral_checks"]
        assert report["overlap_min"] > 0 and report["coefficient_norm"] <= chem.FRAME_NORM
        assert max(report["max_exchange_error"], report["max_coulomb_error"]) < 1e-7
    packed = ao2mo.restore(4, dense["eri"], len(h))
    for value in (-.03, np.nan):
        bad = packed.copy()
        bad[0, 0] = value
        with pytest.raises(ValueError, match="integrals"):
            chem.integral_checks(mol, X, h, packed=bad)
    with pytest.raises(ValueError, match="direct AO J/K"):
        chem.integral_checks(mol, X, h, packed=packed * 1.01)
    with pytest.raises(ValueError, match="direct AO J/K"):
        chem.integral_checks(mol, X, h, Lp=fac["Lp"] * 1.01)


def test_reduced_frame_remains_available_on_ill_conditioned_basis():
    inst = I.load("Hchain/chain_10_O_R1_ccpvdz")
    vals, vecs = np.linalg.eigh(chem.molecule(inst).intor("int1e_ovlp"))
    reduced = chem.attach_orbitals(inst, vecs[:, -6:] / np.sqrt(vals[-6:]))
    result = chem.integrals(reduced)
    assert result["n_orb"] == 6 and result["integral_checks"]["max_coulomb_error"] < 1e-7
