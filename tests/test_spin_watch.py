"""Spin screen, abort and replay controls. No external checkpoints needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import op_verify
import run_pair
from qrec_verify import hamiltonians as H, instance as I, research as R, score as S
from qrec_verify.spin_watch import SpinWatch, burn_forecast, inspect_block
from research_cards import card


def replay(x, labels=None):
    history = []
    labels = labels if labels is not None else ["random"] * len(x)
    for end in range(16, x.shape[1] + 1, 16):
        row, chains, flags = inspect_block(x[:, :end], 16, labels, history)
        history.append(flags)
        yield row, chains


def test_normal_never_stops_and_writes_no_samples():
    rng = np.random.default_rng(2)
    for _ in range(12):
        x = rng.normal(-.5, .01, (32, 256))
        saved = x.copy()
        rows = list(replay(x, ["stored"] * 16 + ["random"] * 16))
        assert not any(row["would_stop"] for row, _ in rows)
        assert rows[-1][0]["pooled"]["hill_sqrt"] > 3
        np.testing.assert_array_equal(x, saved)


def test_pareto_and_hill_definitions():
    x = np.random.default_rng(54).pareto(1.4, size=(16, 4096)) * .000001
    row, chains, _ = inspect_block(x, 16, ["random"] * len(x))
    assert not row["would_stop"]  # A low exponent is never sufficient.
    assert {"sqrt_below_2", "pct1_below_2"}.issubset(row["warnings"])
    for values, found in [(x.ravel(), row["pooled"]), *zip(x, chains)]:
        y = np.sort(abs(values - np.median(values)))[::-1]
        for key, k in [("sqrt", int(np.sqrt(len(y)))), ("pct1", len(y) // 100)]:
            assert found["hill_" + key] == pytest.approx(1 / np.log(y[:k] / y[k]).mean())
        assert found["spikes"] == (y > 12 * 1.4826 * np.median(y)).sum()


@pytest.mark.parametrize("sign", [-1, 1])
def test_tied_spike_with_undefined_hill(sign):
    x = np.random.default_rng(13).normal(-.47, .002, (32, 128))
    x[26] = sign * 7.
    rows = list(replay(x, ["stored"] * 16 + ["random"] * 16))
    assert rows[0][0]["would_stop"] == "extreme_local_energy"
    row, chains = rows[-1]
    assert row["pooled"]["hill_sqrt"] is None and row["pooled"]["hill_pct1"] is None
    assert row["pooled"]["start"] == "random"
    assert row["pooled"]["draw"] == 1 and row["pooled"]["consecutive"] == 128
    assert chains[26]["spikes_vs_pool"] == 128
    assert not row["comparisons"][0]["mean"]["separated"]


def test_discrete_and_constant():
    x = np.ones((32, 16))
    for frac in (0, 8):
        x[:frac] = 2
        row, chains = next(replay(x))
        assert row["pooled"]["max_robust_z"] is None
        assert not row["would_stop"]
        assert chains[0]["hill_pct1"] is None
    x[1, 0] = np.nan
    with pytest.raises(ValueError):
        next(replay(x))


def test_isolated_draw_warns_and_excursion_can_span_blocks():
    x = np.random.default_rng(211).normal(-.47, .002, (32, 32))
    x[0, 0] = -100.  # The largest isolated draw must not mask a smaller trap elsewhere.
    x[1, 3:7] = [3., -3., 3., -3.]
    x[4, 13:17] = [3., 4., 5., 6.]
    first, second = [row for row, _ in replay(x)]
    assert "extreme_draw" in first["warnings"] and first["would_stop"] is None
    assert second["would_stop"] == "extreme_local_energy"
    assert second["pooled"]["excursion"] == dict(chain=4, start="random", first_draw=14, fourth_draw=17)


def test_four_isolated_chains_never_form_one_excursion():
    x = np.random.default_rng(88).normal(-.47, .002, (32, 32))
    x[:4, 1] = 6.
    x[4, -2:] = x[5, :2] = 6.
    for row, _ in replay(x):
        assert "extreme_draw" in row["warnings"] and row["would_stop"] is None


@pytest.mark.parametrize("field", ["mean", "variance"])
def test_separate_blocks_require_persistence_and_direction(field):
    x = np.random.default_rng(54).normal(0, .001, size=(48, 80))
    if field == "mean":
        x[:16] += .1
        x[:16, 16:32] -= .2
    else:
        x[:16] *= 10
        x[:16, 16:32] /= 10
    rows = list(replay(x, ["crowded"] * 16 + ["stored"] * 16 + ["random"] * 16))
    assert all(not row["would_stop"] for row, _ in rows[:4])
    assert rows[-1][0]["would_stop"] == "persistent_start_disagreement"
    assert len(rows[-1][0]["comparisons"]) == 3


def test_initial_forecast_charges_setup_once():
    cold = burn_forecast(4, 4096, 511.294048, [], 90*3600, 256, 65536, first_interval=449.085513)
    assert cold["cold_burn_finish_s"] == pytest.approx(511.294048 + 449.085513 * 1023)
    assert not cold["infeasible"]
    last = burn_forecast(4, 4, 93, [], 42, 256, 65536, first_interval=1)
    assert last == dict(cold_burn_finish_s=93, infeasible=False)
    warm = burn_forecast(68, 4096, 1020, [8.], 90*3600, 256, 65536, first_interval=449.)
    assert warm["burn_finish_s"] == 1020 + 8. * (4096 - 68)


def test_burn_forecast_is_conservative():
    def project(rates, wall=285):
        return burn_forecast(4, 4096, wall, rates, 8*3600, 256, 8192)
    assert not project([])["infeasible"]
    assert not project([71, 71])["infeasible"]
    assert not project([71, 71, 1])["infeasible"]
    assert not project([1, 1, 1], wall=10000)["infeasible"]
    forecast = project([70, 71, 72])
    assert forecast["infeasible"]
    assert forecast["burn_finish_s"] == 285 + 4092 * 70
    assert forecast["suggested_screen"]["spin_burn"] == 205


@pytest.mark.parametrize("key", ["early_abort", "spin_starts_sha256", "spin_warm_start_sha256"])
def test_screen_never_combines_even_with_full_counts(key):
    inst = I.load("J1J2/square_16_P_0.5")
    a, b = [card(inst, dict(seed=i, variant=v, qualified=True, status="pass", state_hash="h",
                            energy_per_site=-.4, sigma_per_site=.01))
            for i, v in enumerate(("first", "second"))]
    assert op_verify.combine(inst, a, b)["verified"]
    for c in (a, b):
        c["research"][key] = True
    result = op_verify.combine(inst, a, b)
    assert not result["verified"] and not result["new_record"]
    assert "energy_per_site" not in result
    R.stamp(inst, a, a["research"])
    assert a["evidence"] == "screen" and not a["full_budget"] and not a["qualified"]


@pytest.mark.parametrize("second", [False, True])
def test_observation_parity_and_screen_checkpoint(tmp_path, second):
    import jax
    import netket as nk
    jax.config.update("jax_enable_x64", True)
    inst = I.load("J1J2/square_16_P_0.5")
    system = H.build(inst)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    variables = model.init(jax.random.key(31), np.ones((1, 16)))
    sampler = (S.second_sampler(system, inst, spin_chains=16) if second
               else S.spin_sampler(system, n_chains=16, n_replicas=4))

    def sample(watch, cap=600):
        return S.collect_adaptive(system, model, variables, sampler, seed=11,
                                  n_burn=9, block=4, min_samples=256, sigma_target_total=None,
                                  max_seconds=cap, chunk_size=16, per_site=64,
                                  stop_invalid=True, spin_watch=watch)
    ref = sample(None)
    path = tmp_path / "observe.json"
    observed = sample(SpinWatch(path, {}))
    for key in ("e_loc", "logabs", "acc"):
        np.testing.assert_array_equal(ref[key], observed[key])
    assert observed["kernel_checks"] == ref["kernel_checks"]
    assert observed["repeat_check"] == ref["repeat_check"]
    data = json.loads(path.read_text())
    assert data["blocks"][-1]["pooled"]["median"] == pytest.approx(np.median(ref["e_loc"].real)/64)
    assert not observed["spin_screen"]
    assert "trace" not in data and not list(tmp_path.glob("*.trace.npz"))
    traced = SpinWatch(tmp_path / "trace.json", {}, trace=True)
    result = sample(traced)
    for key in ("e_loc", "logabs", "acc"):
        np.testing.assert_array_equal(ref[key], result[key])
    with np.load(traced.trace, allow_pickle=False) as t:
        np.testing.assert_array_equal(t["energy"], ref["e_loc"].real / 64)
        np.testing.assert_array_equal(t["logpsi"].real, ref["logabs"][t["chain"], t["step"]])
        assert np.all(t["x"].sum(axis=1) == 0)
        for i in range(t["energy"].shape[1] // 4):
            block = t["energy"][:, 4*i:4*i+4]
            a, b = np.unravel_index(np.abs(block - np.median(block)).argmax(), block.shape)
            assert t["chain"][2*i:2*i+2].tolist() == [a, 0]
            assert t["step"][2*i:2*i+2].tolist() == [4*i+b, 4*i]
    import hashlib
    assert traced.data["trace"]["sha256"] == hashlib.sha256(traced.trace.read_bytes()).hexdigest()
    traced.report.unlink()
    with pytest.raises(FileExistsError):
        sample(SpinWatch(traced.report, {}, trace=True))
    abort = SpinWatch(tmp_path / "abort.json", {}, early=True)
    stopped = sample(abort, cap=1e-12)
    assert stopped["stop"] == "time_cap_in_burn_in" and stopped["aborted"]
    assert "e_loc" not in stopped and stopped["n_samples"] == 0
    with np.load(abort.checkpoint, allow_pickle=False) as z:
        assert z["x"].shape == (16, 16) and (z["x"].sum(axis=1) == 0).all()
    warm = SpinWatch(tmp_path / "warm.json", {}, warm=abort.checkpoint)
    result = sample(warm)
    assert result["spin_screen"] and result["n_burn"] == 9
    assert warm.data["starts"] == ["warm"] * 16
    with pytest.raises(ValueError, match="incompatible"):
        sample(SpinWatch(tmp_path / "bad.json", dict(instance_sha256="wrong"), warm=abort.checkpoint))
    with pytest.raises(FileExistsError):
        sample(SpinWatch(path, {}))


def test_checkpoint_physical_replica_and_start_labels(tmp_path):
    import jax.numpy as jnp
    from collections import namedtuple
    state = namedtuple("State", ["σ", "beta_0_index"])
    state.replace = state._replace
    spins = np.tile([1, -1], (48, 1))
    vs = SimpleNamespace(sampler=SimpleNamespace(n_chains=24, reset_chains=False,
                         hilbert=SimpleNamespace(constrained=True)),
                         sampler_state=state(jnp.array(spins), np.arange(24)%2))
    path = tmp_path / "custom.npz"
    np.savez(path, x=-spins[:8], crowded=-spins[:8])
    watch = SpinWatch(tmp_path / "observe.json", {}, early=True, starts=path)
    watch.begin(vs, 11, 4096, 28800, 65536, print)
    assert watch.data["starts"] == ["stored"]*8 + ["crowded"]*8 + ["random"]*8
    for i in range(1, 5):
        flag = watch.burn(i, 1, 71, 71*i)
        assert bool(flag) == (i == 4)
    watch.finish(vs, flag, incomplete=True)
    with np.load(watch.checkpoint, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["x"][:16], -spins[:16])
        np.testing.assert_array_equal(z["x"][16:], spins[:8])
    np.savez(path, x=np.ones((8, 2)))
    with pytest.raises(ValueError, match="sector"):
        SpinWatch(tmp_path / "bad.json", {}, starts=path).begin(vs, 11, 8, 10, 16, print)


def test_no_early_abort_pair(tmp_path):
    with pytest.raises(SystemExit):
        run_pair.main(["--state", "jax:x.py:f", "--instance-file", "x", "--dir", str(tmp_path),
                       "--early-abort"])


@pytest.mark.parametrize("case", ["spike", "healthy", "mismatch"])
def test_score_path_with_real_loop_and_controlled_values(tmp_path, monkeypatch, case):
    import sys
    inst = I.load("J1J2/square_16_P_0.5")
    n, block = S.SPIN["n_chains"], S.SPIN["block"]
    sampler = SimpleNamespace(n_chains=n)
    sigma = np.tile([1, -1] * 8, (n, 1))
    vs = SimpleNamespace(sampler=sampler, sampler_state=SimpleNamespace(σ=sigma), variables={},
                         sample=lambda chain_length, **kw: np.broadcast_to(
                             sigma[:, None], (n, chain_length, 16)),
                         log_value=lambda x: np.zeros(len(x)))
    nk = SimpleNamespace(vqs=SimpleNamespace(MCState=lambda *a, **kw: vs),
                         hilbert=SimpleNamespace(Spin=SimpleNamespace), __version__="test")
    monkeypatch.setitem(sys.modules, "netket", nk)
    monkeypatch.setattr(S, "default_sampler", lambda *a: sampler)
    monkeypatch.setattr(S, "kernel_check", lambda *a, **kw: {
        "pass": case != "mismatch", "max_abs_diff": float(case == "mismatch")})
    rng = np.random.default_rng(5)

    def kernel(v, x):
        e = rng.normal(-.45, .002, len(x))
        if case != "healthy":
            e[:block] = -7.
        return 64 * e

    watch = SpinWatch(tmp_path / "report.json", {}, early=True)
    c = S.evaluate(inst, None, {}, seed=42, kernel=kernel, spin_watch=watch,
                   system=SimpleNamespace(hamiltonian=None, hilbert=SimpleNamespace()), log=lambda _: None)
    R.stamp(inst, c, {"early_abort": True})
    assert not c["qualified"] and c["__METRIC__"] is None and not c["full_budget"]
    assert c["evidence"] == "screen"
    data = json.loads(watch.report.read_text())
    if case == "healthy":
        assert c["stop"] == "budget" and c["n_samples"] == R.budget(inst)
        assert not c["aborted"] and not watch.checkpoint.exists()
        assert c["energy_per_site"] == pytest.approx(-.45, abs=1e-4)
    else:
        assert c["n_samples"] == n * block and c["energy_per_site"] is None
        if case == "spike":
            assert c["aborted"] and watch.checkpoint.exists()
            assert data["status"] == "aborted" and data["stop"] == "extreme_local_energy"
            assert data["blocks"][0]["pooled"]["consecutive"] == block
        else:
            assert data["stop"] == "kernel_mismatch" and not data["blocks"]
            assert not watch.checkpoint.exists()
