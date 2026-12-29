"""Pack only zero-coupling self padding. Keep all chain draws and dense checks."""
from types import SimpleNamespace
import json
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from qrec_verify import score as S, hamiltonians as H, instance as I, research as R
from research_cards import card

jax.config.update("jax_enable_x64", True)


class Wave:
    @staticmethod
    def apply(v, x):
        return (x @ jnp.arange(x.shape[-1])) * (.01 + .025j)


@pytest.mark.parametrize("chunk", [1, 7, 64, 257])
def test_spin_padding(chunk):
    op = H.build(I.load("J1J2/square_16_P_0.5"))
    x = np.asarray(op.hilbert.all_states())[::1234]
    x = np.concatenate((x, x[:2], x[:2]))
    old, new = [S.own_local_energy_fn(op, Wave(), chunk, compact=c) for c in (False, True)]
    ref, got = old({}, x), new({}, x)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(new.zero_mean[-1], old.zero_mean[-1], rtol=1e-13, atol=1e-13)
    assert new.compact_work["samples"] == len(x) and new.compact_work["padding_skipped"] > 0
    assert S.kernel_check(op, Wave(), {}, new, x, ek=got, control=new.zero_mean[-1])["pass"]
    bad = S.kernel_check(op, Wave(), {}, new, x, ek=got, control=new.zero_mean[-1] + 1.)
    assert not bad["pass"] and not bad["control_check"]["pass"]


def test_never_threshold_or_remove_nonself():
    x = np.array([[1., -1.], [1., -1.]])
    def connected(y):
        return np.stack((y, y, -y, -y), 1), np.tile([1., 0., 0., 1e-24], (len(y), 1))
    op = SimpleNamespace(hamiltonian=SimpleNamespace(max_conn_size=4, get_conn_padded=connected))
    wave = SimpleNamespace(apply=lambda v,y: -30.*y[:,0])
    fn = S.own_local_energy_fn(op, wave, 3, compact=True)
    got = fn({}, x)
    np.testing.assert_allclose(got, 1 + 1e-24*np.exp(60.), atol=1e-13)
    assert fn.compact_work["padding_skipped"] == 2
    assert fn.compact_work["samples"] == 2


def test_identical_chain_and_control():
    inst = I.load("J1J2/square_16_P_0.5")
    op = H.build(inst)
    sampler = S.second_sampler(op, inst, spin_chains=8)
    import netket as nk
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    v = model.init(jax.random.key(31), np.ones((1, 16)))
    def run(mode):
        return S.collect_adaptive(op, model, v, sampler, seed=331, n_burn=11, block=4, min_samples=128,
            sigma_target_total=None, max_seconds=300, chunk_size=64, spin_batch=3,
            kernel=S.own_local_energy_fn(op, model, 64, compact=mode), own=True, stop_invalid=True)
    old, new = run(False), run(True)
    assert old["stop"] == new["stop"] == "target"
    assert old["n_burn"] == new["n_burn"] == 11
    for k in ("e_loc", "zero_mean", "logabs", "acc"):
        np.testing.assert_allclose(new[k], old[k], rtol=1e-11, atol=1e-11)
    assert all(c["pass"] and c["control_check"]["pass"] for c in new["kernel_checks"])
    assert new["repeat_check"]["pass"]


def test_audit_and_cli_rejection(tmp_path):
    import run_pair
    inst = I.load("J1J2/square_16_P_0.5")
    c = card(inst, dict(seed=76, energy_per_site=-.2, sigma_per_site=.001, qualified=True,
                        state_hash="h", status="pass", variant="second"))
    c["research"]["spin_compact"] = True
    assert R.audit_card(inst, c, "test")
    c["compact_work"] = dict(samples=65536, connections=65536*65, padding_skipped=65536*30, model_rows=65536*37)
    for i,k in enumerate(c['kernel_checks']):
        k["n"] = 4 if i else 32
        k["control_check"] = dict(n=k["n"], max_rel=1e-11, **{"pass": True})
    assert R.audit_card(inst, c, "test") == []
    c["kernel_checks"][1]["control_check"]["pass"] = False
    assert R.audit_card(inst, c, "test")
    c["kernel_checks"][1]["control_check"]["pass"] = True
    c["compact_work"]["samples"] -= 1
    assert R.audit_card(inst, c, "test")
    inputs = ["--instance-file", str(tmp_path/"i.json"), "--state", "jax:never.py:build",
              "--dir", str(tmp_path/"out"), "--spin-compact"]
    for model, upstream in [("Hubbard", False), ("J1J2", True)]:
        (tmp_path/"i.json").write_text(json.dumps(dict(model=model)))
        with pytest.raises(SystemExit, match="2"):
            run_pair.main(inputs, upstream=upstream)
