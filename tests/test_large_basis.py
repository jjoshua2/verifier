"""Integrals of a state's own orbitals in a large basis (chem.own_integrals), and the size of every hydrogen chain row.

    python -m pytest tests/test_large_basis.py
"""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("pyscf")
from adapters.mps_numpy import write_mps  # noqa: E402
from qrec_verify import chem, instance as I, mps as MPS  # noqa: E402


def orbitals(mol, m, seed=0):
    X = chem.loewdin(mol.intor("int1e_ovlp"))
    return X @ np.linalg.qr(np.random.default_rng(seed).normal(size=(mol.nao, m)))[0]


@pytest.fixture(scope="module")
def chain():
    """20 atoms at 3.6 bohr in cc-pVDZ, 100 functions: far pairs of atoms have no integrals."""
    inst = json.loads(json.dumps(I.load("Hchain/chain_10_O_R1.8_ccpvdz")))
    inst.update(instance_id="test/H20", n_sites=20, rows=[])
    inst["params"].update(N_up=10, N_dn=10, R=3.6)
    return inst, chem.molecule(inst)


@pytest.mark.parametrize("gb", [2.0, 1e-3])
def test_equal_to_pyscf(chain, gb):
    from pyscf import ao2mo
    C = orbitals(chain[1], 7)
    assert np.abs(chem.own_integrals(chain[1], C, max_gb=gb) - ao2mo.kernel(chain[1], C, compact=True)).max() < 1e-10


def test_a_stopped_transformation_continues(chain, monkeypatch, tmp_path):
    inst, mol = chain
    C = orbitals(mol, 5)
    whole = chem.own_integrals(mol, C, max_gb=1e-3)
    monkeypatch.setattr(chem, "SAVE_EVERY", 0.0)
    monkeypatch.setenv("QREC_CACHE", str(tmp_path))
    plain, calls = chem.own_integrals, []

    def small(*a, **k):
        keep = k["save"]

        def stop(at, V):
            keep(at, V)
            calls.append(at)
            if len(calls) == 3:
                raise KeyboardInterrupt
        return plain(*a, **dict(k, max_gb=1e-3, save=stop))
    monkeypatch.setattr(chem, "own_integrals", small)
    with pytest.raises(KeyboardInterrupt):
        chem._large(inst, mol, C)
    assert np.array_equal(chem._large(inst, mol, C), whole) and calls[3] == calls[2] + 1
    n = len(calls)
    assert np.array_equal(chem._large(inst, mol, C), whole) and len(calls) == n            # the second score only reads
    (file,) = tmp_path.iterdir()
    file.write_bytes(file.read_bytes()[:-300])                                             # a damaged file is not used
    assert np.array_equal(chem._large(inst, mol, C), whole)
    other = C @ np.linalg.qr(np.random.default_rng(1).normal(size=(5, 5)))[0]
    assert not np.allclose(chem._large(inst, mol, other), whole)


def test_a_changed_saved_state_is_not_used(monkeypatch, tmp_path, capsys):
    """Each field of the file on its own, everything else valid: the count of finished parts, the numbers, the type, the checksum."""
    inst = dict(I.load("Hchain/chain_10_O_R1.8_ccpvdz"), n_sites=4)
    inst["params"] = dict(inst["params"], N_up=2, N_dn=2)
    mol = chem.molecule(inst)
    C = orbitals(mol, 4)
    monkeypatch.setenv("QREC_CACHE", str(tmp_path))
    plain = chem.own_integrals
    monkeypatch.setattr(chem, "own_integrals", lambda *a, **k: plain(*a, **dict(k, max_gb=1e-6)))
    whole = chem._large(inst, mol, C)
    (file,) = tmp_path.iterdir()
    with np.load(file) as z:
        good = {k: z[k] for k in z.files}
    parts = int(good["at"])
    assert parts > 2
    nan = good["V"].copy()
    nan[0, 0] = np.nan
    changes = [dict(at=k) for k in (1, parts - 1, -1, parts + 1)] + [
        dict(V=good["V"] * (1 + 1e-12)), dict(V=nan), dict(V=good["V"].astype(np.float32)), dict(V=good["V"][:-1]), dict(at="x"),
        dict(check="0" * 64)]
    capsys.readouterr()
    for change in changes:
        np.savez(file, **dict(good, **change))
        assert np.array_equal(chem._large(inst, mol, C), whole), change
        assert "start again" in capsys.readouterr().out, change
    np.savez(file, **good)
    assert np.array_equal(chem._large(inst, mol, C), whole) and "start again" not in capsys.readouterr().out
    with pytest.raises(ValueError):
        plain(mol, C, state=(10 ** 6, good["V"]))


def test_a_state_through_the_new_route(chain, monkeypatch, tmp_path):
    """The restricted Hartree-Fock determinant as a matrix product state in its own 10 orbitals has pyscf's energy."""
    from pyscf import scf
    inst, mol = chain
    monkeypatch.setattr(chem, "OWN_FROM", 1)
    monkeypatch.setenv("QREC_CACHE", str(tmp_path))
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    ts = [np.eye(4)[3].reshape(1, 4, 1)] * 10
    path = write_mps(str(tmp_path / "s.h5"), ts, range(10), "electron", energy=mf.e_tot, orbitals=mf.mo_coeff[:, :10])
    card = MPS.evaluate(inst, path, seed=1, n_samples=16, log=lambda *_: None)
    assert card["qualified"] and card["energy_total"] == pytest.approx(mf.e_tot, abs=1e-8)


def test_every_large_chain_row():
    """The 52 rows without a sampled route of their own: each has a pyscf basis, half as many occupied orbitals as the 128 that a state
    may use at least, and own orbitals that the verifier accepts."""
    bases = ("ccpvdz", "ccpvtz", "ccpvqz", "ccpv5z", "augccpvtz", "augccpvqz")
    rows = [d for p in sorted((ROOT / "instances/Hchain").glob("*.json")) if p.stem.endswith(bases)
            for d in [json.loads(p.read_text())]]
    sizes = {}
    for d in rows:
        mol = chem.molecule(d)
        per = {"cc-pvdz": 5, "cc-pvtz": 14, "cc-pvqz": 30, "cc-pv5z": 55, "aug-cc-pvtz": 23, "aug-cc-pvqz": 46}
        assert mol.nao == d["n_sites"] * per[d["params"]["basis"].lower()]
        if mol.nao > chem.MAX_ORBITALS:
            sizes[d["instance_id"]] = mol.nao
        assert d["params"]["N_up"] <= chem.MAX_ORBITALS // 2
    assert max(sizes.values()) == 2750


def test_a_determinant_in_batches(monkeypatch):
    """The kernel takes as many configurations at once as fit in KERNEL_GB, down to one. Its energies do not depend on it."""
    import jax
    from qrec_verify import chem_large as CL
    jax.config.update("jax_enable_x64", True)
    rng, n, k = np.random.default_rng(0), 7, 11
    ints = dict(n_orb=n, h=rng.normal(size=(n, n)), Lp=rng.normal(size=(k, n * (n + 1) // 2)), e_nuc=0.3)
    x = np.array([np.concatenate([rng.permutation(n) < 2, rng.permutation(n) < 3]) for _ in range(23)], np.int8)
    dn, up = rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
    once = np.asarray(CL.det_local_energy_fn(ints, dn, up, 2, 3)(x))
    # One vector, four vectors with a remainder, and five configurations with a remainder.
    for gb in (0.0, 4 * 24 * 5 * n / 1e9, 5 * 24 * k * 5 * n / 1e9):
        monkeypatch.setattr(CL, "KERNEL_GB", gb)
        np.testing.assert_allclose(CL.det_local_energy_fn(ints, dn, up, 2, 3)(x), once, rtol=1e-9)


@pytest.mark.parametrize("nd,nu", [(0, 3), (2, 3), (2, 2), (3, 0), (0, 0)])
def test_projected_determinant_against_density_matrix(nd, nu):
    from qrec_verify import chem_large as CL
    rng, n = np.random.default_rng(24), 9
    h = rng.normal(size=(n, n))
    ints = dict(n_orb=n, h=h + h.T, Lp=rng.normal(size=(67, n * (n + 1) // 2)), e_nuc=0.3)
    spins = [rng.normal(size=(n, m)) for m in (nd, nu)]
    P = [a @ np.linalg.solve(a.T @ a, a.T) for a in spins]
    e = ints["e_nuc"] + sum(np.trace(ints["h"] @ p) for p in P)
    for v in CL.unpack(ints["Lp"], n):
        e += 0.5 * (sum(np.trace(v @ p) for p in P) ** 2 - sum(np.trace(v @ p @ v @ p) for p in P))
    assert CL.det_energy(ints, *spins) == pytest.approx(e, abs=1e-10)


def test_invalid_determinant_is_refused():
    from qrec_verify import chem_large as CL
    for bad in (np.ones((3, 2)), np.eye(3, dtype=complex), np.full((3, 1), np.nan)):
        with pytest.raises(ValueError):
            CL.det_energy(dict(n_orb=3), bad, np.zeros((3, 0)))


def test_determinant_keeps_occupied_space_under_badly_conditioned_change():
    from qrec_verify import chem_large as CL
    rng, n = np.random.default_rng(42), 50
    h = rng.normal(size=(n, n))
    ints = dict(n_orb=n, h=h + h.T, Lp=rng.normal(scale=.05, size=(71, n * (n + 1) // 2)), e_nuc=1.)
    p = rng.normal(size=(n, 5))
    expected = CL.det_energy(ints, p, p)
    p[:, 1] = p[:, 0] + 1e-7 * p[:, 1]
    assert CL.det_energy(ints, p, p) == pytest.approx(expected, abs=1e-7)
    p[:, 1] = p[:, 0]
    with pytest.raises(ValueError, match="rank-deficient"):
        CL.det_energy(ints, p, p)


@pytest.mark.parametrize("nd,nu", [(0, 2), (2, 2), (3, 1), (4, 4)])
def test_connected_against_explicit_creation_and_annihilation(nd, nu):
    from collections import defaultdict
    from itertools import product
    from qrec_verify import chem_large as CL
    n, rng = 4, np.random.default_rng(738)
    h = rng.normal(size=(n, n))
    h += h.T
    Lp = rng.normal(size=(11, n * (n + 1) // 2))
    eri = CL.dense_eri(Lp, n)
    x = np.r_[rng.permutation(n) < nd, rng.permutation(n) < nu].astype(np.int8)
    truth = defaultdict(float)
    truth[tuple(x)] = .25

    def apply(coefficient, remove, create):
        y = x.copy()
        for indices, target in ((remove, 0), (create, 1)):
            for mode in indices:
                if y[mode] == target:
                    return
                if y[:mode].sum() % 2:
                    coefficient = -coefficient
                y[mode] = target
        truth[tuple(y)] += coefficient

    for a in (0, n):
        for p, q in product(range(n), repeat=2):
            apply(h[p, q], [a + q], [a + p])
            for b in (0, n):
                for r, s in product(range(n), repeat=2):
                    apply(.5 * eri[p, q, r, s], [a + q, b + s], [b + r, a + p])
    ys, ms = CL.connected(x, h, Lp, .25)
    assert len(ms) == len(truth) == CL.n_connected(n, nd, nu)
    assert set(map(tuple, ys)) == set(truth)
    np.testing.assert_allclose(ms, [truth[tuple(row)] for row in ys], rtol=1e-12, atol=1e-12)


def test_actual_cholesky_rank_must_fit(monkeypatch):
    from qrec_verify import chem_large as CL
    mol = chem.molecule(I.load("Atom/Be_q0_s0_sto3g"))
    monkeypatch.setattr(CL, "MAX_GB", 16 * mol.nao * (mol.nao + 1) / 2 / 1e9)
    with pytest.raises(ValueError, match="rank exceeds"):
        CL.cholesky_ao(mol)
