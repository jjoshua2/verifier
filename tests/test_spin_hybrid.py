"""Research-only hybrid production. The guide can disagree with the signed target."""
from copy import deepcopy
import json

import jax
import netket as nk
import numpy as np
import pytest

import run_pair
from qrec_verify import guided as G, hamiltonians as H, instance as I, research as R, score as S
from research_cards import card, measured_with

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    path = tmp_path_factory.mktemp("hybrid") / "guide.npz"
    f = np.random.default_rng(49171).normal(size=(16, 16))
    np.savez(path, f=f + f.T)
    return path


@pytest.fixture(scope="module")
def engine():
    return G.load_engine()


def setup_state():
    inst = I.load("J1J2/square_16_P_0.5")
    system = H.build(inst)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    var = jax.tree_util.tree_map(lambda a: a * 3., model.init(jax.random.key(3), np.ones((1, 16))))
    return inst, system, model, var


def test_physical_rows_and_rng_across_blocks(guide, engine, monkeypatch):
    monkeypatch.setattr(G, "load_engine", lambda: engine)
    inst, system, model, var = setup_state()
    sampler = S.spin_sampler(system, n_chains=8)

    def begin():
        vs = nk.vqs.MCState(sampler, model=model, variables=var, sampler_seed=841, n_samples=32)
        burn = G.GuidedBurn(vs, guide, 841)
        burn.advance(3)
        vs.sample(chain_length=G.EXTRA, n_discard_per_chain=0)
        assert not np.array_equal(vs.sampler_state.σ, burn.x)
        obj = G.GuidedProduction(burn)
        np.testing.assert_array_equal(obj.x, vs.sampler_state.σ)
        np.testing.assert_array_equal(obj.beta, vs.sampler_state.beta)
        return obj

    a, b = begin(), begin()
    x, logp = a.sample(6)
    first = b.sample(2)
    old = b.vs.sampler_state
    snapshot = [np.array(v) for v in (old.σ, old.beta, old.log_prob)]
    batches = [first, b.sample(4)]
    for saved, actual in zip(snapshot, (old.σ, old.beta, old.log_prob)):
        np.testing.assert_array_equal(saved, actual)
    np.testing.assert_array_equal(x, np.concatenate([y for y, _ in batches], axis=1))
    np.testing.assert_array_equal(logp, np.concatenate([p for _, p in batches], axis=1))
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.beta, b.beta)
    idx = np.arange(8) * 16 + np.asarray(a.vs.sampler_state.beta_0_index)
    np.testing.assert_array_equal(x[:, -1], a.x[idx])
    np.testing.assert_array_equal(logp[:, -1], a.lp[idx])
    np.testing.assert_array_equal(a.vs.samples, x)
    assert (a.beta.ravel()[idx] == 1.).all() and np.any(idx % 16)
    assert a.report["physical_attempts"] == 8 * 16 * 6
    assert a.report["swaps"] == 8 * 8 * 6
    refresh = a.report["physical_refresh"]
    assert refresh == b.report["physical_refresh"]
    assert refresh["sweeps"] == refresh["reference_paths"] == 4*6
    assert refresh["direct_attempts"] == 4*6*8
    assert refresh["inner_attempts"] == 4*6*8*16
    assert refresh["repeat_max"] <= 1e-8
    lp = np.asarray(a.vs.log_value(x.reshape(-1, 16))).reshape(8, 6)
    a.check(logp, lp)
    assert a.report["checked_draws"] == 48
    bad = logp.copy()
    bad[2, 1] += .0001
    with pytest.raises(ValueError, match="probability mismatch"):
        a.check(bad, lp)
    with pytest.raises(ValueError, match="invalid production"):
        a.check(logp, lp * np.nan)
    a.lp[0] += .01
    with pytest.raises(ValueError, match="target repeat"):
        a._sync()


def test_scores_against_exact_sector(guide, engine, monkeypatch):
    monkeypatch.setattr(G, "load_engine", lambda: engine)
    inst, system, model, var = setup_state()
    exact = S.exact_energy_fullsum(system, model, var)
    monkeypatch.setitem(S.SPIN, "n_chains", 64)
    monkeypatch.setitem(S.SECOND, "spin_chains", 64)
    kwargs = dict(system=system, min_samples=8192, spin_burn=32, spin_guide=guide, chunk_size=256)
    first = S.evaluate(inst, model, var, seed=2261, spin_hybrid=True, **kwargs)
    second = S.evaluate(inst, model, var, seed=2821, spin_hybrid=True, second=True, **kwargs)
    plain = S.evaluate(inst, model, var, seed=2821, second=True, **kwargs)
    assert "guided_production" not in second
    for key in ("energy_total", "sigma_total", "guided_burn", "kernel_checks", "repeat_check"):
        assert second[key] == plain[key]
    for c in (first, second):
        assert c["n_samples"] == 8192 and c["n_burn"] == 32 + G.EXTRA
        assert all(k["pass"] for k in c["kernel_checks"]) and c["repeat_check"]["pass"]
        assert c["stop"] == "budget" and c["qualified"]
        assert abs(c["energy_total"] - exact) < 5 * c["sigma_total"]
        print(c["variant"], exact, c["energy_total"], c["sigma_total"])
    w = first["guided_production"]
    assert w["checked_draws"] == 8192 and w["max_draw_error"] < 1e-8
    assert w["sweeps"] == w["reference_paths"] == 128
    assert w["physical_attempts"] == 8192 * 16
    assert w["direct_attempts"] == 8192 * 16
    assert w["inner_attempts"] == 8192 * 16 * 16


def test_reject_wrong_sampler_and_missing_guide(tmp_path):
    path = tmp_path / "inst.json"
    for model, extra, upstream in (("J1J2", [], False), ("J1J2", ["--spin-guide", "g"], True),
                                   ("TFIsing", ["--spin-guide", "g"], False)):
        path.write_text(json.dumps(dict(model=model)))
        with pytest.raises(SystemExit, match="2"):
            run_pair.main(["--instance-file", str(path), "--dir", str(tmp_path / "out"),
                           "--state", "c:missing", "--spin-hybrid", *extra], upstream=upstream)
    with pytest.raises(ValueError, match="guided PT"):
        S.collect_adaptive(None, None, {}, object(), n_burn=1, block=1, seed=11, min_samples=1,
                           sigma_target_total=None, max_seconds=30, spin_guide="g", spin_hybrid=True)


def hybrid_cards(inst):
    def report(c, sweeps, extra):
        replicas = 16 if c["variant"] == "first" else 1
        k = sweeps * c["n_chains"] * replicas
        return dict(guide_sha256="a"*64, sites=16, replicas=replicas, sweeps=sweeps, ordinary_extra=extra,
                    direct_attempts=k, direct_accepted=k//2, inner_attempts=16*k, inner_accepted=k,
                    outer_accepted=k//2, physical_accepted=20000, physical_changed=18000,
                    min_physical_changes=8, min_moves=6, replays=0, max_drift=0., repeat_max=0.,
                    max_final_error=1e-10, reference_paths=sweeps, swaps=k//2 if replicas > 1 else 0,
                    swapped=k//4 if replicas > 1 else 0)

    a, b = [card(inst, dict(seed=seed, variant=v, energy_per_site=-.2, sigma_per_site=.001,
                            qualified=True, state_hash="h", status="pass"))
            for seed, v in enumerate(("first", "second"))]
    for c in (a, b):
        c["research"].update(spin_hybrid=G.HYBRID, spin_guide_sha256="a"*64)
        c["guided_burn"] = report(c, c["n_burn"], G.EXTRA)
        c["n_burn"] += G.EXTRA
    b["guided_burn"]["outer_accepted"] = b["guided_burn"]["physical_accepted"]
    b["production_protocol"] = "netket-exchange"
    a["production_protocol"] = G.HYBRID
    w = a["guided_production"] = report(a, a["n_steps"], 0)
    w.update(physical_attempts=65536*16, physical_exchanges=260000, min_physical_exchanges=122,
             checked_draws=65536, max_draw_error=1e-12, physical_swaps=50)
    refresh = w["physical_refresh"] = report(dict(a, variant="second"), 4*a["n_steps"], 0)
    refresh["outer_accepted"] = refresh["physical_accepted"]
    return a, b


def test_pair_audits_work_movement_and_all_draws():
    inst = I.load("J1J2/square_16_P_0.5")
    a, b = hybrid_cards(inst)
    w = a["guided_production"]
    assert R.audit(inst, a, b) == []
    for k, val in (("physical_attempts", 65536*16-1), ("physical_exchanges", 0),
                   ("min_physical_exchanges", 1200), ("physical_swaps", 65537),
                   ("checked_draws", 65535), ("max_draw_error", np.nan), ("max_draw_error", 1.1e-8),
                   ("reference_paths", 255), ("ordinary_extra", G.EXTRA), ("sweeps", 257),
                   ("max_final_error", 1e-7), ("inner_attempts", 65536), ("guide_sha256", "b"*64)):
        bad = deepcopy(a)
        bad["guided_production"][k] = val
        assert R.audit(inst, bad, b), k
        R.stamp(inst, bad, bad["research"])
        assert not bad["qualified"] and not bad["full_budget"]
    for k, val in (("replicas", 16), ("direct_attempts", 0), ("swaps", 1),
                   ("reference_paths", 0), ("ordinary_extra", 1), ("min_moves", 0),
                   ("guide_sha256", "c"*64), ("repeat_max", np.nan), ("sweeps", 256)):
        bad = deepcopy(a)
        bad["guided_production"]["physical_refresh"][k] = val
        assert R.audit(inst, bad, b), k
    old = deepcopy(a)
    del old["guided_production"]["physical_refresh"]
    assert R.audit(inst, old, b)
    old["research"]["spin_hybrid"] = "pt-full-physical-v1"
    old["production_protocol"] = "pt-full-physical-v1"
    assert R.audit_card(inst, old, "old")
    assert R.audit(inst, a, dict(b, guided_production=w))
    for k in ("production_protocol", "guided_production", "guided_burn"):
        broken = deepcopy(a)
        del broken[k]
        assert R.audit(inst, broken, b)
    for c in (a, b):
        del c["research"]["spin_hybrid"]
        assert R.audit_card(inst, c, "missing opt-in")


def test_pair_records_both_flags_in_plan_and_scores(tmp_path, monkeypatch):
    path = tmp_path / "i.json"
    inst = I.load("J1J2/square_16_P_0.5")
    path.write_text(json.dumps(inst))
    out = tmp_path / "out"
    seen = []

    def stop_on_second(cmd, **kwargs):
        seen.append(cmd)
        if "--second" in cmd:
            return 1
        first, _ = hybrid_cards(inst)
        first["seed"] = 1
        first["research"] = json.loads((out / "plan.json").read_text())["provenance"]
        measured_with(inst, first)
        for key in ("guided_burn", "guided_production"):
            first[key]["guide_sha256"] = R.file_digest(path)
        first["guided_production"]["physical_refresh"]["guide_sha256"] = R.file_digest(path)
        (out / "first.json").write_text(json.dumps(first))
        return 0

    monkeypatch.setattr(run_pair.subprocess, "call", stop_on_second)
    args = ["--instance-file", str(path), "--state", f"c:{path}", "--dir", str(out),
            "--spin-guide", str(path), "--spin-hybrid", "--seeds", "1", "2", "--plain"]
    assert run_pair.main(args) == 1
    plan = json.loads((out / "plan.json").read_text())
    assert plan["spin_hybrid"] is True and plan["provenance"]["spin_hybrid"] == G.HYBRID
    assert plan["provenance"]["spin_guide_sha256"] == R.file_digest(path)
    assert len(seen) == 2 and "--second" in seen[1]
    assert all("--spin-guide" in cmd and "--spin-hybrid" in cmd for cmd in seen)
