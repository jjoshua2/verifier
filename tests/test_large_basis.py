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
