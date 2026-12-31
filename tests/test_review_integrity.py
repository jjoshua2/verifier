"""Independent partner, parameter identity and ill-conditioned gauge controls."""
import math

import jax
import numpy as np
import pytest

import op_verify
from qrec_verify import instance as I, measure, research as R
from research_cards import card


def test_variable_identity_includes_structure_and_scalar_shapes():
    a = np.float64(1)
    assert len({measure.state_hash(t) for t in ({"w": a}, {"b": a}, [a], (a,), {"w": np.array([a])})}) == 5
    assert measure.state_hash({"b": a, "w": a}) == measure.state_hash({"w": a, "b": a})


def test_bound_identity():
    i = I.load("Hubbard/square_16_P_4_8")
    a = card(i, dict(state_hash="x", seed=1, energy_per_site=-.2, sigma_per_site=.01, qualified=True, status="pass"))
    def stamped(**changes):
        meta = dict(a["research"], framework="jax", entry_point="f", state_file_sha256="a"*64)
        meta.update(changes)
        b = dict(a, state_hash="x")
        R.stamp(i, b, meta)
        prev = b["state_hash"]
        R.stamp(i, b, meta)
        assert b["state_hash"] == prev
        return prev
    base = stamped()
    assert base != stamped(entry_point="g")
    assert base != stamped(state_file_sha256="b"*64)
    assert base != stamped(checkpoint_sha256="c"*64)
    assert base == stamped(kernel_sha256="d"*64)


def test_nonobject_and_wrong_hamiltonian():
    inst = I.load("TFIsing/square_144_O_4")
    for bad in [None, [], "card", {"energy_per_site": float("nan")}, {"research": ["invalid"]}]:
        out = op_verify.combine(inst, bad, {})
        assert out["problems"] and not out["claim_ready"] and not out["verified"]
    cards = [card(inst, dict(seed=i, energy_per_site=-4., sigma_per_site=.0, state_hash="h", qualified=True,
                              variant=variant, status="pass")) for i, variant in enumerate(("first", "second"))]
    assert op_verify.combine(inst, *cards)["verified"]
    other = I.load("TFIsing/square_144_O_2")
    out = op_verify.combine(other, *cards)
    assert not out["verified"] and not out["claim_ready"] and not out["new_record"]
    assert all(c["instance_id"] == inst["instance_id"] for c in out["measurements"])
    assert "gap" not in out
    assert R.hamiltonian_digest(inst) != R.hamiltonian_digest(other)
    assert R.hamiltonian_digest(inst) == R.hamiltonian_digest(dict(inst, rows=[]))
    assert R.hamiltonian_digest(inst) == R.hamiltonian_digest(dict(inst, state_orbitals=np.eye(3)))


@pytest.mark.parametrize("ill", [False, True])
def test_gauge_with_exact_inverse(tmp_path, ill):
    pytest.importorskip("h5py")
    from adapters.mps_numpy import write_mps
    from qrec_verify import mps as M
    jax.config.update("jax_enable_x64", True)
    inst = I.load("TFIsing/chain_10_P_1")
    a, b = (np.array([[3000., 3001.], [3001., 3002.]]), np.array([[-3002.,3001.],[3001.,-3000.]])) if ill else (np.eye(2), np.eye(2))
    np.testing.assert_array_equal(a @ b, np.eye(2))
    ts = [a[None,:,:], b[:,:,None]] + [np.ones((1,2,1))]*8
    p = write_mps(str(tmp_path / "state.h5"), ts, np.arange(10), "spin-half", instance_id=inst["instance_id"])
    result = M.evaluate(inst, p, seed=1)
    if result["qualified"]:
        assert abs(result["energy_total"]+9.) <= 1e-8
        assert math.isfinite(result["sampling"]["qr_log_norm_squared"])
    else:
        assert ill and any(g["name"] == "gauge" and g["status"] == "fail" for g in result["gates"])


@pytest.mark.parametrize("complex_state", [True, False])
def test_ising_environment_reuse(complex_state):
    from qrec_verify import mps as M
    rng = np.random.default_rng(354)
    n, m = 17, 19
    d = [1, 2, 3, 4] + [7] * (n - 5) + [2, 1]
    t = [rng.normal(size=(a, 2, b)) for a, b in zip(d, d[1:])]
    if complex_state:
        t = [a + 1j*rng.normal(size=a.shape) for a in t]
    rc, _ = M.right_canonical(t)
    idx = M.perfect_samples(rc, m, rng)
    base = M.amplitudes(rc, idx)
    rows = np.repeat(idx[:, None, :], n + 2, axis=1)
    rows[:, np.arange(n), np.arange(n)] ^= 1
    rows = rows[:, rng.permutation(n + 2)]
    actual = M.single_flip_amplitudes(rc, idx, rows, base)
    expected = M.amplitudes(rc, rows.reshape(-1, n)).reshape(m, -1)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-11)
    rows[0, 1] = 1 - idx[0]
    assert M.single_flip_amplitudes(rc, idx, rows, base) is None


def test_missing_qr_cannot_prove_a_research_claim():
    inst = I.load("TFIsing/square_144_O_4")
    c = card(inst, dict(seed=2, energy_per_site=-4., sigma_per_site=0., state_hash="h",
                        qualified=True, status="pass"), mps=True)
    assert R.full_budget(inst, c)
    del c["sampling"]["qr_log_norm_squared"]
    assert not R.full_budget(inst, c)
    assert R.full_budget(inst, c, upstream=True)
    assert R.audit_card(inst, c, "A")
