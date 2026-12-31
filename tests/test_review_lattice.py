"""Upstream controls for the lattice, ED fallback, and score dispatch."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import op_verify as OV
from qrec_verify import hamiltonians as H, instance as I, measure, molecule, research as R, score as S, stats, tj
from research_cards import card


def test_nonconstant_without_segment_spread_fails_thermalisation():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.asarray([rng.permutation([25.] * i + [-25.] * j) for _ in range(256)])
                         for i, j in [(17, 8), (52, 51), (64, 64)]])
    d = stats.diagnose(x)
    assert {g.name: g.status for g in d.gates}["thermalisation"] == "fail"
    assert d.values["paired_drift"]["contrasts"]["halves"]["nonzero_without_spread"]
    assert stats.halves_z(np.tile(x[:, :128], (1, 2))) == 0.


def test_balanced_ising_phases():
    z = np.where(np.arange(1024)[:, None] >> np.arange(10) & 1, 1, -1)
    e = -9 - (z * np.roll(z, 1, axis=1)).sum(axis=1) - 1j*z[:, 0]
    x = np.random.default_rng(0).permutation(np.tile(e, 64)).reshape(64, -1)
    d = stats.diagnose(x)
    assert d.mean == -9 and d.values["sampled_squared_residual"] == pytest.approx(11.)
    assert d.variance == pytest.approx(10 * x.size / (x.size-1) + 1)
    assert d.values["imag_mean"] == 0. and d.values["imag_stderr"] > 0.


def test_zero_energy_is_a_valid_measurement():
    inst = I.load("TFIsing/chain_32_P_1")
    c = measure.scorecard(inst, dict(e_loc=np.zeros((64, 64))))
    assert c["energy_total"] == 0 and c["variance_total"] == 0 and c["v_score"] is None
    assert "infinite-temperature" in json.loads(measure.to_json(c))["v_score_reason"]


@pytest.mark.parametrize("delay,failed", [(0., False), (1., True), (2., True)])
def test_timeout_at_budget_block(monkeypatch, delay, failed):
    # Four production blocks, each one second. Charge time spent inside the final progress diagnostic as well.
    inst = I.load("Hubbard/square_16_P_4_8")
    nc, block = S.FERMION["n_chains"], S.FERMION["block"]
    calls, clock = [], SimpleNamespace(now=0.)
    def sample(chain_length, **kw):
        calls.append(chain_length)
        clock.now += 1.
        if len(calls) == 5 and delay == 1.:
            clock.now += delay
        return np.tile(np.arange(chain_length)[None, :, None] % 2, (nc, 1, 2))
    def sigma(x, **kw):
        if delay == 2.:
            clock.now += delay
        return dict(sigma=0.)
    vs = SimpleNamespace(sample=sample, variables={}, log_value=lambda x: np.zeros(len(x)))
    nk = SimpleNamespace(vqs=SimpleNamespace(MCState=lambda *a, **kw: vs), __version__="test")
    monkeypatch.setitem(sys.modules, "netket", nk)
    monkeypatch.setattr(S, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(S, "default_sampler", lambda *a, **kw: SimpleNamespace(n_chains=nc))
    monkeypatch.setattr(S, "kernel_check", lambda *a, **kw: {"pass": True, "max_abs_diff": 0.})
    monkeypatch.setattr(S.S, "sigma_estimates", sigma)
    c = S.evaluate(inst, None, {}, seed=123, kernel=lambda v, x: np.full(len(x), -2.), min_samples=4 * nc * block,
                   max_hours=5.5 / 3600, system=SimpleNamespace(hamiltonian=None), log=lambda *a: None)
    assert c["qualified"] is not failed and c["stop"] == ("time_cap" if failed else "budget")
    assert c["n_samples"] == nc * block * 4 and c["n_burn"] == S.FERMION["n_burn"] and len(calls) == 5
    if failed:
        assert c["incomplete"] and c["energy_total"] is None and c["wall_s"] > 5.5


def state_and_args(tmp_path, monkeypatch):
    model = tmp_path/"state.py"
    model.write_text("# mocked state")
    state = SimpleNamespace(model=None, variables={}, kernel=None, kind="jax", info={}, closed=False)
    state.close = lambda: setattr(state, "closed", True)
    monkeypatch.setattr(OV.EX, "load_state", lambda *a, **kw: state)
    args = ["--state", f"jax:{model}:build", "--seed", "1", "--instance-file", str(tmp_path/"inst.json"),
            "--out", str(tmp_path/"out.json")]
    return state, args


@pytest.mark.parametrize("incomplete", [True, False])
def test_ed_requires_a_qualified_fallback(tmp_path, monkeypatch, incomplete):
    state, args = state_and_args(tmp_path, monkeypatch)
    inst = I.load("TFIsing/chain_10_P_1")
    monkeypatch.setattr(OV, "load_instance", lambda *a: inst)
    monkeypatch.setattr(S, "small_system", lambda *a: (inst, None))
    monkeypatch.setattr(S, "ground_state_energy", lambda *a: -10.)
    def too_large(*a):
        raise S.FullSumUnavailable("too large")
    monkeypatch.setattr(S, "exact_energy_fullsum", too_large)
    receipt = dict(status="fail", qualified=False, incomplete=incomplete, energy_total=None if incomplete else -10.,
                   sigma_total=None if incomplete else .1)
    monkeypatch.setattr(S, "evaluate", lambda *a, **kw: receipt)
    cmd = ["ed-gate", "--small", "mock", *args]
    assert OV.main(cmd) == 1 and state.closed
    out = json.loads((tmp_path/"out.json").read_text())
    assert out["energy_agreement"] is not incomplete and not out["pass"] and not out["qualified"]
    assert out["measurement"] == receipt
    state.closed = False
    def invalid_model(*a):
        raise ValueError("invalid evaluation")
    monkeypatch.setattr(S, "exact_energy_fullsum", invalid_model)
    with pytest.raises(ValueError, match="invalid evaluation"):
        OV.main(cmd)
    assert state.closed


def test_failed_continuum_exit(tmp_path, monkeypatch):
    state, args = state_and_args(tmp_path, monkeypatch)
    monkeypatch.setattr(OV, "load_instance", lambda *a: molecule.small_instance("h1"))
    monkeypatch.setattr(molecule, "evaluate", lambda *a, **kw: dict(status="fail", qualified=False,
                        energy_total=-.5, sigma_total=.1, energy_per_site=-.5, sigma_per_site=.1))
    assert OV.main(["score", "--plain", *args]) == 3 and state.closed
    assert not json.loads((tmp_path/"out.json").read_text())["qualified"]


def test_sampler_reports_only_the_supported_distance_fallback(monkeypatch):
    inst = I.load("Hubbard/square_16_P_4_8")
    system = SimpleNamespace(hilbert=None, meta={})
    monkeypatch.setitem(sys.modules, "netket", SimpleNamespace(hilbert=SimpleNamespace(Spin=str)))
    def make(*a, d_max=1):
        if d_max > 1:
            raise ValueError("no distances")
        return SimpleNamespace(n_chains=17)
    monkeypatch.setattr(S, "fermion_sampler", make)
    selection = {}
    sampler = S.second_sampler(system, inst, selection=selection)
    assert selection == dict(hop_d_max=1, fallback="no distances")
    description = S.sampler_description(inst, True, sampler, selection=selection)
    assert "distance <= 1" in description and "no distances" in description and "17 chains" in description
    def bad(*a, **kw):
        raise ValueError("bad spin sector")
    monkeypatch.setattr(S, "fermion_sampler", bad)
    with pytest.raises(ValueError, match="bad spin sector"):
        S.second_sampler(system, inst)


def test_tj_compact_evidence():
    inst = I.load("tJ/square_32_P_h1_J0.3_tp0.3_tpp-0.2")
    c = card(inst, dict(seed=76, energy_per_site=-.2, sigma_per_site=.001, qualified=True,
                        state_hash="h", status="pass", variant="second"))
    c["research"]["plain"] = False
    assert R.audit_card(inst, c, "test")
    n = c["n_samples"]
    c["compact_work"] = dict(samples=n, connections=n*897, diagonal_reused=n, padding_skipped=n*790, model_rows=n*112)
    for k in c["kernel_checks"]:
        k["control_check"] = {"n": k["n"], "max_rel": 1.e-12, "pass": True}
    assert R.audit_card(inst, c, "test") == []
    del c["kernel_checks"][-1]["control_check"]
    assert R.audit_card(inst, c, "test")


def test_tj_no_doublons():
    import jax.numpy as jnp
    x = jnp.array([[1, 0, 1, 0], [1, 0, 0, 1]], dtype=jnp.int8)
    constraint = tj.no_double_constraint(2)
    for y in (x, x.astype(bool)):
        np.testing.assert_array_equal(constraint(y), [False, True])


@pytest.mark.parametrize("model,chunk", [("tj:ladder-2x5:10:P:4,4:0.5", 7),
                                         ("tJ/square_32_P_h1_J0.3_tp0.3_tpp-0.2", 128)])
def test_tj_compact_moves_and_nodes(model, chunk):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    system = S.small_system(model)[1] if model.startswith("tj:") else H.build(I.load(model))
    n = system.n_sites
    x = np.asarray(tj.random_configurations(jax.random.key(11), n, system.meta["n_up"], system.meta["n_dn"], 24), np.int8)
    x = x[x[:, 0] == 0][:5]
    x = np.concatenate([x, x[:1]])
    def apply(v, rows):
        phase = rows @ jnp.arange(rows.shape[1])
        return jnp.where(rows[:, 0] == 0, (.01 + .025j)*phase, complex(-np.inf, 0.))
    model = SimpleNamespace(apply=apply)
    ordinary, packed = [S.own_local_energy_fn(system, model, chunk, compact=flag) for flag in (False, True)]
    expected, got = ordinary({}, x), packed({}, x)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(got, expected, rtol=1.e-12, atol=1.e-12)
    np.testing.assert_allclose(packed.zero_mean[-1], ordinary.zero_mean[-1], atol=1.e-12, rtol=1.e-12)
    w = packed.compact_work
    assert w["samples"] == w["diagonal_reused"] == len(x)
    assert w["connections"] > w["model_rows"] and w["padding_skipped"] > 0
    assert S.kernel_check(system, model, {}, packed, x, ek=got, control=packed.zero_mean[-1], fast=False)["pass"]


def test_actual_sampler_receipts():
    inst = I.load("TFIsing/chain_10_P_1")
    sampler = S.default_sampler(H.build(inst), inst)
    receipt = S.sampler_description(inst, False, sampler)
    assert type(sampler.rule).__name__ == "LocalRule" and "single flips" in receipt
    assert f"{sampler.n_replicas} replicas" in receipt and f"{sampler.n_chains} chains" in receipt
    inst = I.load("Hubbard/square_16_P_4_8")
    selection = {}
    sampler = S.second_sampler(H.build(inst), inst, selection=selection)
    receipt = S.sampler_description(inst, True, sampler, selection=selection)
    assert "distance <= 2" in receipt and "site exchange 0.5" in receipt and not selection["fallback"]


def test_hydrogen_with_a_phase_gradient():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    class Model:
        def apply(self, v, x):
            return -jnp.linalg.norm(x, axis=1) + 1j*x[:, 0]
    c = molecule.evaluate(molecule.small_instance("h1"), Model(), {}, seed=3, n_chains=32,
                          min_samples=8192, method="revrev")
    assert abs(c["energy_total"]) < 1.e-10 and c["sigma_total"] == 0.
    assert c["variance_total"] == pytest.approx(1/3, abs=.07)
    assert c["values"]["imag_stderr"] > 0 and "eigenstate" not in {g["name"] for g in c["gates"]}
