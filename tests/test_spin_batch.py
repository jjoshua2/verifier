"""Small spin checks for bounded parallel-tempering and exchange evaluation."""
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrec_verify import hamiltonians as H, instance as I, score as S

jax.config.update("jax_enable_x64", True)


def test_sampler_description_matches_the_two_spin_moves():
    for second in (False, True):
        assert "single flips" in S.sampler_description({"model": "TFIsing"}, second)
        assert "exchange" in S.sampler_description({"model": "J1J2"}, second)
    assert "distance <= 2" in S.sampler_description({"model": "Heisenberg"}, False)


@pytest.mark.parametrize("second", [False, True])
def test_same_chains_burn_and_energy(second):
    inst = I.load("J1J2/square_16_P_0.5")
    system = H.build(inst)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    variables = model.init(jax.random.key(31), np.ones((1, 16)))
    sampler = (S.second_sampler(system, inst, spin_chains=8) if second
               else S.spin_sampler(system, n_chains=8, n_replicas=4))

    def run(width):
        estimator = S.own_local_energy_fn(system, model, 16) if second else None
        return S.collect_adaptive(system, model, variables, sampler, seed=11,
                                  n_burn=9, block=4, min_samples=128, sigma_target_total=None,
                                  max_seconds=600, chunk_size=16, spin_batch=width,
                                  kernel=estimator, own=second, stop_invalid=True)
    ref, result = run(None), run(3)
    assert result["stop"] == ref["stop"] == "target"
    assert result["n_burn"] == ref["n_burn"] == 9
    assert result["n_blocks"] == 4
    assert result["repeat_check"]["pass"]
    for key in ("e_loc", "logabs", "acc"):
        np.testing.assert_allclose(result[key], ref[key], atol=1e-10, rtol=1e-10)
    if second:
        np.testing.assert_allclose(result["zero_mean"], ref["zero_mean"], atol=1e-10, rtol=1e-10)
    for i, check in enumerate(result["kernel_checks"]):
        test = check["spin_batch"]
        assert check["pass"] and test["pass"] and test["batch"] == 3
        assert test["n"] == (8 if i == 0 else 4)


def test_no_padding_and_exact_order():
    class Track:
        @staticmethod
        def apply(v, x):
            assert x.shape[0] <= 3
            # Including the size in the output detects any padding of the tail.
            return x[:, 0] + x.shape[0] * 1j
    fn = S.spin_apply(Track, 3)
    values = jax.jit(fn)({}, jnp.arange(11)[:, None])
    np.testing.assert_array_equal(values, np.arange(11) + 1j * np.array([3] * 9 + [2, 2]))
    with pytest.raises(ValueError):
        S.spin_apply(Track, 0)


@pytest.mark.parametrize("change", ["wrong_replica", "sampled", "sign", "nan", "infinity", "wrapped"])
def test_spin_check_validates_real_sampler_log_and_phase(change):
    from types import SimpleNamespace
    vs = SimpleNamespace(variables={}, sampler=SimpleNamespace(machine_pow=2),
                         sampler_state=SimpleNamespace(log_prob=np.array([12., 6., 8., 12.]),
                                                       beta_0_index=np.array([1, 0])))
    x = np.array([[[3.]], [[4.]]])
    y = x[:, :, 0].astype(complex)
    if change == "wrong_replica":
        vs.sampler_state.beta_0_index[0] = 0
    elif change == "sampled":
        vs.sampler_state.log_prob[2] += 1e-5
    elif change == "sign":
        y[0, 0] += np.pi * 1j
    elif change == "wrapped":
        y[0, 0] += 2 * np.pi * 1j
    else:
        y[0, 0] = float(change)
    status = S.spin_batch_check(vs, x, y, np.array([1, 0]), lambda v, rows: rows[:, 0], 32)
    assert status["pass"] == (change == "wrapped")


def test_card_requires_complete_spin_batch_checks():
    from qrec_verify import research as R
    from research_cards import card
    inst = I.load("J1J2/square_16_P_0.5")
    c = card(inst, dict(seed=7, energy_per_site=-0.5, sigma_per_site=0.02,
                        qualified=True, state_hash="h", status="pass"))
    c["research"].update(spin_batch=32, framework="jax")
    R.stamp(inst, c, c["research"])
    assert R.audit_card(inst, c, "test")
    for i, check in enumerate(c["kernel_checks"]):
        check["spin_batch"] = {"pass": True, "max_diff": 0., "n": (4 if i else 32), "batch": 32}
    assert R.audit_card(inst, c, "test") == []
    # The same parameters under a different framework need a new state identity.
    swapped = dict(c, research=dict(c["research"], framework="flax"))
    assert any("inconsistent state implementation" in e for e in R.audit_card(inst, swapped, "test"))
    first = c["kernel_checks"][0]["spin_batch"]
    for field, bad in (("pass", False), ("n", 31), ("batch", 64), ("max_diff", 1e-6),
                       ("max_diff", float("nan"))):
        good = first[field]
        first[field] = bad
        assert R.audit_card(inst, c, "test")
        first[field] = good
    del c["research"]["spin_batch"]
    assert R.audit_card(inst, c, "test")


def test_pair_rejects_unsupported_spin_batch(tmp_path):
    import run_pair
    f = tmp_path / "i.json"
    s = tmp_path / "s.py"
    s.write_text("raise RuntimeError('must refuse before loading')\n")
    fixed = ["--instance-file", str(f), "--dir", str(tmp_path / "output")]
    for kind, model, width, upstream in (("jax", "Heisenberg", 32, True),
                                        ("jax", "Heisenberg", 0, False),
                                        ("python", "Heisenberg", 8, False),
                                        ("jax", "Hubbard", 32, False)):
        f.write_text(json.dumps(dict(model=model)))
        with pytest.raises(SystemExit):
            run_pair.main([*fixed, "--state", f"{kind}:{s}:build",
                           "--spin-batch", str(width)], upstream=upstream)
    assert not (tmp_path / "output").exists()


def test_batch_dependent_sampling_aborts_before_second_block():
    # A uniform log offset can cancel from every local-energy ratio. Make the
    # singleton reference disagree while all measured ratios stay equal to one.
    class State:
        @staticmethod
        def apply(variables, x):
            return jnp.full((len(x),), 0. if len(x) == 1 else .25, dtype=jnp.float64)

    inst = I.load("TFIsing/chain_10_O_1")
    system = H.build(inst)
    sampler = S.second_sampler(system, inst, spin_chains=8)
    # Use the real second-sampler estimator, which evaluates both sides of
    # each ratio in fixed-width calls. The existing local check must pass.
    model = State()
    kernel = S.own_local_energy_fn(system, model, 4)
    result = S.collect_adaptive(system, model, {"params": {"dummy": jnp.array(0.)}}, sampler,
                                seed=13, n_burn=2, block=4, min_samples=128, sigma_target_total=None,
                                max_seconds=600, chunk_size=4, spin_batch=4, stop_invalid=True,
                                kernel=kernel, own=True)
    assert result["incomplete"] and result["stop"] == "spin_batch_mismatch"
    assert result["n_samples"] == 32 and result["n_burn"] == 2
    assert result["kernel_checks"][0]["max_abs_diff"] < 1.e-12
    assert not result["kernel_checks"][0]["spin_batch"]["pass"]
