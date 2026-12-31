"""Spin chains, the open Hubbard chain, the 576-site kagome torus and the triangular XC cylinder.

    python -m pytest tests/test_last_lattices.py
"""
from itertools import combinations
import json
from pathlib import Path
import sys

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax.config.update("jax_enable_x64", True)
from qrec_verify import external as EX, hamiltonians as Hm, instance as I, mps as MPS, score as SC  # noqa: E402

SPINS = [f"J1J2/chain_100_P_{j}" for j in ("0.1", "0.2", "0.3", "0.4", "0.6")] + [
    "Heisenberg/kagome-2r3x2r3-4x4_576_P", "J1J2/triangular-XC6x24_144_PO_0.12"]


def spin_chain(n, b, J2):
    return {"model": "J1J2", "lattice": "chain", "n_sites": n, "boundary": b, "params": {"J2": J2}, "rows": [], "instance_id": "t"}


def dense_spins(n, bonds):
    """sum J s_i . s_j in Pauli matrices on the S^z = 0 sector, from bit patterns: J (2 swap - 1)."""
    states = [sum(1 << i for i in c) for c in combinations(range(n), n // 2)]
    at, H = {s: k for k, s in enumerate(states)}, np.zeros((len(states),) * 2)
    for k, s in enumerate(states):
        for i, j, J in bonds:
            same = (s >> i & 1) == (s >> j & 1)
            H[k, k] += J if same else -J
            if not same:
                H[at[s ^ (1 << i) ^ (1 << j)], k] += 2 * J
    return H


def ground(system):
    from scipy.sparse.linalg import eigsh
    return float(eigsh(system.hamiltonian.to_sparse(), k=1, which="SA", return_eigenvectors=False)[0])


@pytest.mark.parametrize("iid", SPINS)
def test_known_state_at_full_size(iid):
    inst = I.load(iid)
    r = SC.neel_check(inst)
    assert r["pass"], r
    assert EX.n_dof(inst) == I.expected_dof(inst) == inst["n_sites"]


@pytest.mark.parametrize("b,J2", [("P", 0.3), ("O", 0.6)])
def test_spin_chain_against_an_independent_matrix(b, J2):
    n = 10
    bonds = [(i, (i + d) % n, J) for d, J in ((1, 1.0), (2, J2)) for i in range(n if b == "P" else n - d)]
    assert ground(Hm.build(spin_chain(n, b, J2))) == pytest.approx(np.linalg.eigvalsh(dense_spins(n, bonds))[0], abs=1e-9)


def test_dimer_state_of_the_100_site_chain():
    """J2 = 1/2: the product of singlets on every other bond is the exact ground state, -3 N / 2 in Pauli units."""
    n = 100
    sl = Hm.spin_lattice(dict(spin_chain(n, "P", 0.5), instance_id="J1J2/chain_100_P_0.5"))
    # <s_i . s_j> is -3 inside a dimer and 0 between dimers
    dimer = {frozenset((i, i + 1)) for i in range(0, n, 2)}
    e = sum(-3.0 * J for key, J in (("nn", 1.0), ("nnn", 0.5)) for i, j, _ in sl[key] if frozenset((i, j)) in dimer)
    assert e == -1.5 * n and len(sl["nn"]) == len(sl["nnn"]) == n
    assert ground(Hm.build(spin_chain(12, "P", 0.5))) == pytest.approx(-18.0, abs=1e-8)
    assert MPS.hamiltonian_terms(I.load("J1J2/chain_100_P_0.4"))[2].count((0, 2, "heis", 0.4)) == 1


def test_hubbard_chain():
    inst = I.load("Hubbard/chain_24_O_10_8")
    s = Hm.build(inst)
    assert (s.n_sites, s.meta["n_up"], s.meta["n_dn"], s.meta["U"], s.meta["axes"]) == (24, 10, 10, 8.0, ("O", "O"))
    assert sorted(s.graph.edges()) == [(i, i + 1) for i in range(23)] and I.expected_dof(inst) == 20
    levels = -2 * np.cos(np.pi * np.arange(1, 25) / 25)                       # an open chain without interaction
    assert SC.fermi_sea_reference(inst)["E_kin_FS"] == pytest.approx(2 * levels[:10].sum(), abs=1e-10)
    small = lambda n, nf, U: ground(Hm.build({"model": "Hubbard", "lattice": "chain", "n_sites": n, "boundary": "O",  # noqa: E731
                                              "params": {"Nf": nf, "U": U}, "rows": [], "instance_id": "t"}))
    n, nf, U = 6, 2, 8.0                                                       # no signs between neighbours on an open chain
    occ = [sum(1 << i for i in c) for c in combinations(range(n), nf)]
    at, h = {o: k for k, o in enumerate(occ)}, np.zeros((len(occ),) * 2)
    for k, o in enumerate(occ):
        for i in range(n - 1):
            if (o >> i & 1) != (o >> (i + 1) & 1):
                h[at[o ^ (3 << i)], k] = -1.0
    one = np.eye(len(occ))
    H = np.kron(h, one) + np.kron(one, h) + np.diag([U * bin(a & b).count("1") for a in occ for b in occ])
    assert small(n, nf, U) == pytest.approx(np.linalg.eigvalsh(H)[0], abs=1e-8)


def test_fermi_sea_near_open_edges():
    """The density of an open chain is not uniform: the U term from Slater determinants written out, and 33.6 on the instance."""
    chain = lambda n, nf, b="O": {"model": "Hubbard", "lattice": "chain", "n_sites": n, "boundary": b,  # noqa: E731
                                  "params": {"Nf": nf, "U": 8.0}, "rows": [], "instance_id": "t"}
    n, nf = 6, 2
    orb = np.linalg.eigh(-np.eye(n, k=1) - np.eye(n, k=-1))[1][:, :nf]
    occ = list(combinations(range(n), nf))
    w = np.array([np.linalg.det(orb[list(c)]) ** 2 for c in occ])
    u = 8.0 * sum(a * b * len(set(p) & set(q)) for a, p in zip(w, occ) for b, q in zip(w, occ))
    assert SC.fermi_sea_reference(chain(n, nf))["U_term"] == pytest.approx(u, abs=1e-10) and abs(u - 8.0 * nf * nf / n) > 0.1
    r = SC.fermi_sea_reference(I.load("Hubbard/chain_24_O_10_8"))
    assert r["U_term"] == pytest.approx(33.6, abs=1e-10) and r["expected_total"] == pytest.approx(r["E_kin_FS"] + 33.6, abs=1e-10)
    assert SC.fermi_sea_reference(chain(6, 3, "P"))["U_term"] == 8.0 * 9 / 6
    square = dict(chain(9, 2), lattice="square")                               # two electrons in three orbitals, two of them degenerate
    assert SC.fermi_sea_reference(square)["expected_total"] is None


def _count(pos, periods, length):
    """Pairs at this distance on the torus or cylinder, by brute force over images."""
    total = 0
    for s in periods:
        total += int(np.sum(np.abs(np.linalg.norm(pos[:, None] - pos[None] + s, axis=-1) - length) < 1e-9))
    return total // 2


def test_commands_on_the_open_hubbard_chain(capsys):
    """fermi-sea prints the exact energy without interaction. neel-check, a check of spins, says so and does not crash."""
    import op_verify as OV
    path = str(I.INSTANCES / "Hubbard/chain_24_O_10_8.json")
    assert OV.main(["fermi-sea", "--instance-file", path]) == 0 and "33.6" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        OV.main(["neel-check", "--instance-file", path])
    assert stop.value.code == 2 and "fermi-sea" in capsys.readouterr().err


def test_kagome_and_cylinder_geometry():
    a1, a2 = np.array([1.0, 0.0]), np.array([0.5, 3 ** 0.5 / 2])
    cl = Hm.frustrated_cluster("kagome-2r3x2r3", (4, 4))
    pos = np.array(cl["coords"])
    b1, b2 = 8 * (a1 + a2), 8 * (2 * a2 - a1)
    assert np.linalg.norm(b1) == pytest.approx(8 * 3 ** 0.5) and b1 @ b2 == pytest.approx(0.5 * b1 @ b1)
    f = (pos - pos[0]) @ np.linalg.inv(np.array([b1, b2]))
    assert len({tuple(np.round(v, 6) % 1.0) for v in f}) == 576              # different sites, filling the torus of 192 cells
    corner = np.array([0.5 * a1, 0.5 * a2, 0.5 * (a1 + a2)])                  # each a site of the infinite kagome lattice
    g = (pos[:, None] - corner) @ np.linalg.inv(np.array([a1, a2]))
    assert np.all(np.any(np.all(np.abs(g - np.round(g)) < 1e-9, axis=-1), axis=1))
    images = [i * b1 + j * b2 for i in (-1, 0, 1) for j in (-1, 0, 1)]
    assert len(cl["nn"]) == _count(pos, images, 0.5) == 1152
    w, L = 6, 24
    xc = Hm.triangular_xc(w, L)
    pos = np.array([c1 * a1 + c2 * a2 for c1, c2 in xc["coords"]])
    assert np.allclose(sorted({round(v, 9) for v in pos[:, 0]}), np.arange(0, 24, 0.5))   # zigzag ends
    images = [np.array([0, k * w * 3 ** 0.5 / 2]) for k in (-1, 0, 1)]
    assert len(xc["nn"]) == _count(pos, images, 1.0) == w * (L - 1) + w * (2 * L - 1)
    assert len(xc["nnn"]) == _count(pos, images, 3 ** 0.5) == w * L + w * (2 * L - 3)


def test_other_shapes_are_refused():
    xc = json.loads((ROOT / "instances/J1J2/triangular-XC6x24_144_PO_0.12.json").read_text())
    for change in (dict(boundary="P"), dict(n_sites=140), dict(lattice="triangular-YC6x24")):
        with pytest.raises(ValueError):
            Hm.spin_lattice(dict(xc, **change))
    with pytest.raises(ValueError):
        Hm.spin_lattice(spin_chain(10, "A", 0.1))


@pytest.mark.parametrize("second", [False, True])
def test_a_spin_chain_is_sampled(second):
    """The exact ground state of 10 sites scores its energy with zero variance."""
    import jax.numpy as jnp
    import flax.linen as nn
    inst = spin_chain(10, "P", 0.3)
    system = Hm.build(inst)
    v = np.linalg.eigh(system.hamiltonian.to_dense())
    psi, hi = v[1][:, 0], system.hilbert

    class Table(nn.Module):
        @nn.compact
        def __call__(self, x):
            c = self.param("psi", lambda _: jnp.asarray(psi, complex))
            return jnp.log(c[hi.states_to_numbers(x)])
    sampler = SC.second_sampler(system, inst) if second else SC.spin_sampler(system, n_chains=64, n_replicas=8)
    ser = SC.collect_adaptive(system, Table(), {"params": {"psi": jnp.asarray(psi, complex)}}, sampler, seed=5, n_burn=64, block=16, min_samples=4096, sigma_target_total=None,
                              max_seconds=600, log=lambda *_: None)
    e = np.asarray(ser["e_loc"])
    assert np.allclose(e, v[0][0], atol=1e-8) and e.size >= 4096


@pytest.mark.parametrize("listed", [True, False])
def test_the_assumed_ends_of_the_cylinder_are_marked(monkeypatch, listed):
    """A sound pair is verified for the Hamiltonian as built. It is never a claim or a record, listed energies or not."""
    import op_verify as OV
    assert [k for k in SPINS if I.provisional(I.load(k))] == [SPINS[-1]]
    monkeypatch.setattr(OV.R, "audit", lambda *a, **k: [])
    for key in (SPINS[-1], SPINS[0]):
        inst = I.load(key)
        inst = inst if listed else dict(inst, rows=[])
        n = inst["n_sites"]
        a, b = (dict(seed=k, energy_per_site=-9.0, sigma_per_site=1e-4, energy_total=-9.0 * n, sigma_total=1e-4 * n, status="pass",
                     state_hash="x", variant=v, qualified=True) for k, v in ((1, "first"), (2, "second")))
        r, end = OV.combine(inst, a, b), key == SPINS[-1]
        assert r["verified"] and r["claim_ready"] != end and ("open ends" in r.get("provisional", "")) == end
        if end:
            assert r["target"] is r["gap"] is None and r["below_estimates"] == [] and "exact_check" not in r
        assert bool(r.get("first_state_candidate")) == (not end and not listed) and bool(r["new_record"]) == (not end and listed)
        c = dict(a)
        OV.R.stamp(inst, c, {})
        assert ("provisional" in c) == end


def test_a_score_on_the_cylinder_is_not_compared_with_the_listed_energies():
    """Far below every listed energy or exact value, and still without a margin, a mark or an alarm."""
    from qrec_verify import measure as Me
    e = np.random.default_rng(0).normal(-900, 0.1, (16, 128))
    for key in (SPINS[-1], SPINS[0]):
        row = dict(energy=-100.0, bound_type="exact", method="ED", sigma=None)
        inst = I.load(key)
        for rows in (inst["rows"], [dict(inst["rows"][0], **row)]):
            c = Me.scorecard(dict(inst, rows=rows), dict(e_loc=e, logabs=None, acc=None))
            assert ({"record", "beats_qmbl_bar", "exact_check", "plausibility", "qmbl_record", "below_references"} & set(c) == set()) \
                == (key == SPINS[-1])
        low = dict(qualified=True, energy_total=-900.0, sigma_total=1e-3, energy_per_site=-6.0, sigma_per_site=1e-5)
        out = SC.claim_rule(I.load(key), low)
        assert out["claim"] != (key == SPINS[-1]) and out.get("why_not", "").startswith("provisional") == (key == SPINS[-1])
