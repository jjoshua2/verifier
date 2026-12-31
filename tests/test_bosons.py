"""Holstein, Hubbard-Holstein and Bose-Hubbard: exact energies on small systems with both samplers, the matrix elements
of both codes against an exact diagonalisation written apart, known states on all 80 instances, and states that try to cheat.

    python -m pytest tests/test_bosons.py
"""
import json
import math
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import ed_bosons as ED  # noqa: E402
from qrec_verify import bosons as B, external as EX, hamiltonians as Hm, instance as I, score as SC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TABLE = f"jax:{ROOT / 'tests' / 'data' / 'occupation_table.py'}:build"
ALL = sorted(p for m in B.MODELS for p in (I.INSTANCES / m).glob("*.json"))

# instance, total number of phonons kept in the exact diagonalisation
CASES = [("Holstein/chain_3_P_f1_w1_g1.2", 10), ("Holstein/chain_4_P_f2_w1_g0.8", 7), ("Holstein/chain_4_A_f2_w1_g0.8", 7),
         ("Holstein/chain_4_O_f3_w2_g1", 7), ("Holstein/chain_3_P_e2_w2_g1", 8), ("HubbardHolstein/chain_4_A_e4_U3_w2_g1", 4),
         ("HubbardHolstein/chain_3_O_e3_U4_w1_g0.5", 8), ("BoseHubbard/chain_5_P_b5_U3", None),
         ("BoseHubbard/square_9_P_b4_U8.5", None), ("BoseHubbard/chain_4_O_b6_U1", None),
         ("BoseHubbard/chain_4_A_b3_U2", None)]


def table(monkeypatch, tmp_path, rows, psi, inst):
    ED.save(tmp_path / "state.npz", rows, psi)
    monkeypatch.setenv("QMBL_ISOLATE", "0")                     # the child is tested in test_isolation.py
    return EX.load_state(TABLE, str(tmp_path / "state.npz"), inst)


def score(inst, st, second, n=16384, seed=3):
    return SC.evaluate(inst, st.model, st.variables, seed=seed, second=second, min_samples=n, max_hours=0.5,
                       log=lambda *a: None)


@pytest.mark.parametrize("spec,total", CASES)
def test_matrix_elements_of_both_codes(spec, total):
    inst = B.small_instance(spec)
    rows, H = ED.matrix(inst, total)
    assert abs(H - H.T).max() < 1e-14
    pick = np.random.default_rng(0).choice(len(rows), min(len(rows), 60), replace=False)
    at = {tuple(r): i for i, r in enumerate(rows.tolist())}
    xp, mels = (np.asarray(v) for v in Hm.build(inst).hamiltonian.get_conn_padded(rows[pick].astype(np.int8)))
    for k, r in enumerate(pick):
        want = {j: v for j, v in zip(H[r].indices, H[r].data) if v}
        for con in (zip(xp[k].tolist(), mels[k]), B.connections(inst, rows[r])):
            got, outside = {}, 0
            for y, v in con:
                if v and tuple(y) in at:
                    got[at[tuple(y)]] = got.get(at[tuple(y)], 0.0) + v
                outside += tuple(y) not in at
            assert set(got) == set(want) and all(abs(got[j] - want[j]) < 1e-13 for j in want)
            assert not outside or (total is not None and rows[r][-inst["n_sites"]:].sum() == total)


@pytest.mark.parametrize("spec,energy", [
    ("Holstein/chain_4_P_f1_w0.5_g1", -2.834349023519), ("Holstein/chain_6_P_f1_w1_g1", -2.471477664238)])
def test_exact_diagonalisation_reaches_certified_energies(spec, energy):
    """Intervals of width 2e-12 from the certified bounds in the research index."""
    e = ED.ground(I.load(spec), 22 if "chain_4" in spec else 14)[2]
    assert energy - 1e-11 < e < energy + 2e-9


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec,total", CASES)
def test_exact_states_and_others(monkeypatch, tmp_path, spec, total, second):
    inst = B.small_instance(spec)
    rows, H, e0, v = ED.ground(inst, total)
    card = score(inst, table(monkeypatch, tmp_path, rows, v, inst), second, 8192)
    assert abs(card["energy_total"] - e0) < 1e-7 and card["qualified"]          # zero variance
    assert card["max_occupation"] == B.MAX_OCC
    noise = np.random.default_rng(5).normal(size=len(v))
    phi = v * np.exp(0.3 * noise - 0.03 * rows.sum(axis=1) * rows[:, -1])          # some other state, its energy by summation
    e = float(phi @ (H @ phi) / (phi @ phi))
    card = score(inst, table(monkeypatch, tmp_path, rows, phi, inst), second, 32768)
    assert e > e0 + 1e-3 and abs(card["energy_total"] - e) < 4.5 * card["sigma_total"] < 0.2
    assert all(c["pass"] for c in card["kernel_checks"])


def test_bosons_on_an_antiperiodic_ring():
    """One boson on four sites: levels +-sqrt(2) twice, against -2, 0, 0, 2 on the periodic ring. Both ways over the edge, and the root of a
    filled site."""
    for b, levels in (("A", [-2 ** 0.5] * 2 + [2 ** 0.5] * 2), ("P", [-2, 0, 0, 2])):
        assert np.allclose(np.linalg.eigvalsh(ED.matrix(B.small_instance(f"BoseHubbard/chain_4_{b}_b1_U0"))[1].toarray()), levels)
    inst = B.small_instance("BoseHubbard/chain_4_A_b3_U0")
    H = Hm.build(inst).hamiltonian
    for x, y in (([2, 0, 0, 1], [1, 0, 0, 2]), ([1, 0, 0, 2], [2, 0, 0, 1])):
        xp, mels = (np.asarray(v)[0] for v in H.get_conn_padded(np.array([x], np.int8)))
        assert dict(zip(map(tuple, xp.tolist()), mels))[tuple(y)] == pytest.approx(2.0)
        assert [v for z, v in B.connections(inst, x) if z == y] == [pytest.approx(2.0)]
    for b in "APO":
        assert B.known_state(B.small_instance(f"BoseHubbard/chain_5_{b}_b7_U3"))["pass"]


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.stem)
def test_every_instance(path):
    inst = json.loads(path.read_text())
    assert B.known_state(inst)["pass"]
    assert B.small_instance(inst["instance_id"])["params"].keys() == inst["params"].keys()
    low = B.floor(inst)["energy"]
    for row in inst["rows"]:
        assert row["dof"] == I.expected_dof(inst) and row["energy"] > low
    assert I.per_site_divisor(inst) == inst["n_sites"]


def test_instance_count():
    assert len(ALL) == 80


@pytest.mark.parametrize("spec,total", CASES)
def test_floor_is_below_the_ground_state(spec, total):
    inst = B.small_instance(spec)
    assert B.floor(inst)["energy"] < ED.ground(inst, total)[2]


def coherent(inst, a, top=None):
    """One electron spread evenly over the chain, every oscillator at its site shifted by a: weight at every phonon number."""
    import jax.numpy as jnp
    n = inst["n_sites"]

    def build():
        def log_psi(p, x):
            e, m = x[:, :n].astype(float), x[:, n:].astype(float)
            on = jnp.sum(e * m, axis=1)
            lp = on * jnp.log(a) - 0.5 * jax.scipy.special.gammaln(m + 1).sum(axis=1) + 1j * jnp.pi * on
            return jnp.where(jnp.sum((1 - e) * m, axis=1) > 0, -jnp.inf, lp)
        return log_psi
    st = EX._jax_module()(apply_fn=build())
    return st, {"params": {"tree": {}}}


@pytest.mark.parametrize("second", [False, True])
def test_cutoff_cannot_lower_the_energy(monkeypatch, second):
    """A state with much weight above the verifier's cutoff. Sampling below the cutoff and still counting psi(m + 1) above
    it lands below the exact ground state. The verifier's number is the energy of the cut state, above it."""
    inst, top, a = B.small_instance("Holstein/chain_4_P_f1_w1_g1"), 2, 6.0
    exact = ED.ground(inst, 14)[2]
    m = np.arange(top + 1)
    weight = a ** (2 * m) / np.array([math.factorial(k) for k in m], float)
    weight /= weight.sum()
    naive = -2 * weight[0] + float(np.sum(weight * (m - m / a - a)))          # H psi / psi with the full state
    cut = naive + weight[top] * a                                         # without the step from top to top + 1
    assert naive < exact - 0.2 and cut > exact
    monkeypatch.setattr(B, "MAX_OCC", top)
    B._OPERATOR.clear()
    jax.clear_caches()
    try:
        model, variables = coherent(inst, a)
        card = SC.evaluate(inst, model, variables, seed=5, second=second, min_samples=32768, max_hours=0.5, log=lambda *x: None)
    finally:
        B._OPERATOR.clear()
        jax.clear_caches()
    assert abs(card["energy_total"] - cut) < 4.5 * card["sigma_total"] and card["energy_total"] > exact


def test_a_drifting_state_is_refused():
    """A state that answers differently each time is not one wave function."""
    inst, calls = B.small_instance("Holstein/chain_3_P_f1_w1_g1"), [0]

    def fn(x):
        calls[0] += 1
        return -0.5 * x[:, 3:].sum(axis=1) * (1 + 1e-3 * calls[0]) + 0j
    host = EX.HostLogPsi(fn, 6)
    card = SC.evaluate(inst, EX._host_module()(host=host), {"params": {}}, seed=1, min_samples=8192, max_hours=0.5,
                       log=lambda *a: None)
    assert not card["qualified"]


def test_an_impossible_energy_is_refused():
    inst = I.load("Holstein/chain_6_P_f1_w1_g1")
    assert not B.floor_gate(inst, -3.01, 1e-3)["pass"] and B.floor_gate(inst, -2.99, 1e-3)["pass"]


@pytest.mark.parametrize("change", [dict(params=dict(t=1, w=1, g=1, spinless=True, N=1, V=2)), dict(boundary="PA"),
                                    dict(params=dict(t=2, w=1, g=1, spinless=True, N=1)), dict(lattice="square"),
                                    dict(params=dict(t=1, w=0, g=1, spinless=True, N=1)),
                                    dict(params=dict(t=1, w=1, g=1, spinless=False, N=1))])
def test_other_hamiltonians_are_refused(change):
    with pytest.raises(ValueError):
        Hm.build(dict(I.load("Holstein/chain_6_P_f1_w1_g1"), **change))


def test_probe_and_known_state_commands(tmp_path, capfd):
    import op_verify
    path = ROOT / "instances" / "Holstein" / "chain_4_P_f1_w0.5_g1.json"
    rows, _, _, v = ED.ground(json.loads(path.read_text()), 12)
    ED.save(tmp_path / "state.npz", rows, v)
    assert op_verify.main(["neel-check", "--instance-file", str(path)]) == 0
    assert op_verify.main(["probe", "--instance-file", str(path), "--state", TABLE, "--params", str(tmp_path / "state.npz"),
                           "--seed", "3"]) == 0
    assert '"pass": true' in capfd.readouterr().out


def test_the_audit_asks_for_the_limit_on_a_site():
    """A score is one of the state cut to MAX_OCC bosons on a site, and the card has to say so."""
    from qrec_verify import research as R, score as SC
    inst = B.small_instance("Holstein/chain_4_P_f1_w1_g1")
    c = dict(n_steps=2 * B.SETTINGS["block"], physics_gates=[dict(name="floor")], repeat_check={"pass": True, "n": 8}, max_occupation=B.MAX_OCC,
             kernel_checks=[{"pass": True, "when": f"block {k}"} for k in range(2)])
    c["physics_gates"][0]["pass"] = True
    c["repeat_check"].update(tol=SC.REPEAT_CHECK["tol"], max_diff=0.)
    for i, g in enumerate(c["kernel_checks"]):
        g.update(n=SC.KERNEL_CHECK["n" if not i else "n_block"], rtol=SC.KERNEL_CHECK["rtol"], max_abs_diff=0., max_rel=0.)
    c["gates"] = [dict(name=k, status="pass") for k in ("chains", "acceptance", "modes", *getattr(R, "SPREAD_GATES", ()))]
    assert R.gate_evidence(inst, c) is None
    for bad in (None, 64, "127", True):
        assert "limit on the bosons" in R.gate_evidence(inst, dict(c, max_occupation=bad))
    del c["max_occupation"]
    assert "limit on the bosons" in R.gate_evidence(inst, c)
