"""A repeated C input is redundant only inside a local energy callback."""
from copy import deepcopy
import json

import jax
import numpy as np
import pytest

import run_pair
from qrec_verify import external as E, hamiltonians as H, instance as I, research as R, score as S
from research_cards import card

jax.config.update("jax_enable_x64", True)


def wave(x):
    return x @ np.arange(x.shape[-1]) * (0.002 + 0.02j)


def test_restore_rows_and_no_cache():
    h = E.HostLogPsi(wave, 4, chunk=2, name="c:test")
    runs = E.SpinEnergyHost(h)
    a, b, c = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [-1, -1, 1, 1]], dtype=np.int8)
    x = np.array([a, a, b, b, b, a, c, c]).reshape(2, 4, 4)
    for _ in range(2):
        np.testing.assert_array_equal(runs(x), wave(x))
    assert runs.work == {"calls": 2, "requested": 16, "evaluated": 8}
    assert h.n_configs == 8 and h.n_calls == 4
    with pytest.raises(ValueError):
        runs(x*.5)
    with pytest.raises(ValueError):
        E.SpinEnergyHost(E.HostLogPsi(wave, 4, name="python:test"))


@pytest.mark.parametrize("chunk", [7, 128, None])
def test_identical_netket_chain_and_energy(chunk):
    inst = I.load("J1J2/square_16_P_0.5")
    op = H.build(inst)
    sampler = S.spin_sampler(op, n_chains=4)
    h = E.HostLogPsi(wave, 16, chunk=128, name="c:test")
    model = E._host_module()(host=h)
    runs = E.SpinEnergyHost(h)

    def run(host):
        return S.collect_adaptive(op, model, {"params": {}}, sampler,
                                  seed=7841, n_burn=3, block=4, min_samples=64,
                                  sigma_target_total=None, max_seconds=300, chunk_size=chunk,
                                  energy_host=host, stop_invalid=True)
    old, new = run(None), run(runs)
    assert old["stop"] == new["stop"] == "target"
    for k in ("e_loc", "logabs", "acc"):
        np.testing.assert_array_equal(new[k], old[k])
    for k in ("repeat_check", "kernel_checks"):
        assert old[k] == new[k]
    assert new["repeat_check"]["pass"] and all(g["pass"] for g in new["kernel_checks"])
    assert 0 < runs.work["evaluated"] < runs.work["requested"]


def test_audit_and_cli(tmp_path):
    inst = I.load("J1J2/square_16_P_0.5")
    for variant in ("first", "second"):
        c = card(inst, dict(seed=76, energy_per_site=-.2, sigma_per_site=.001, qualified=True,
                            state_hash="h", status="pass", variant=variant))
        c["research"].update(framework="c", spin_host_dedup=True)
        R.stamp(inst, c, c["research"])
        assert bool(R.audit_card(inst, c, "test")) == (variant == "first")
        c["spin_host_work"] = dict(requested=66000, evaluated=33000, calls=100)
        assert bool(R.audit_card(inst, c, "test")) == (variant == "second")
        for k,v in [("calls", 0), ("requested", 4096), ("evaluated", 66001), ("evaluated", True)]:
            bad = deepcopy(c)
            bad["spin_host_work"][k] = v
            assert R.audit_card(inst, bad, "test")
        del c["research"]["spin_host_dedup"]
        assert R.audit_card(inst, c, "test")
    path = tmp_path / "inst.json"
    for model, state, upstream in [("J1J2", "c:test", True), ("Hubbard", "c:test", False),
                                   ("TFIsing", "jax:test:build", False)]:
        path.write_text(json.dumps(dict(model=model)))
        with pytest.raises(SystemExit, match="2"):
            run_pair.main(["--instance-file", str(path), "--dir", str(tmp_path/"out"),
                           "--state", state, "--spin-host-dedup"], upstream=upstream)


def test_compatible_with_hybrid_and_independent_second(tmp_path, monkeypatch):
    from qrec_verify import guided
    engine = guided.load_engine()
    monkeypatch.setattr(guided, "load_engine", lambda: engine)
    monkeypatch.setitem(S.SPIN, "n_chains", 4)
    monkeypatch.setitem(S.SECOND, "spin_chains", 4)
    inst = I.load("J1J2/square_16_P_0.5")
    op = H.build(inst)
    model = E._host_module()(host=E.HostLogPsi(wave, 16, chunk=128, name="c:test"))
    f = np.random.default_rng(991).normal(size=(16, 16))
    np.savez(tmp_path/"g.npz", f=f+f.T)
    args = dict(system=op, chunk_size=128, min_samples=256, spin_burn=8, spin_compact=True,
                spin_guide=tmp_path/"g.npz", spin_hybrid=True, log=lambda *_: None)
    for second in (False, True):
        old, new = [S.evaluate(inst, model, {"params": {}}, seed=952+second, second=second,
                               spin_host_dedup=mode, **args) for mode in (False, True)]
        for k in ("energy_total", "sigma_total", "repeat_check", "kernel_checks", "guided_burn"):
            assert old[k] == new[k]
        assert "spin_host_work" not in old
        if second:
            assert "spin_host_work" not in new and old["compact_work"] == new["compact_work"]
        else:
            assert old["guided_production"] == new["guided_production"]
            work = new["spin_host_work"]
            assert 0 < work["evaluated"] < work["requested"]


def test_plan_and_score_flags(tmp_path, monkeypatch):
    inst = I.load("J1J2/square_16_P_0.5")
    source = tmp_path/"instance.json"
    source.write_text(json.dumps(inst))
    out = tmp_path/"pair"
    seen = []

    def stop_at_second(cmd, **kw):
        seen.append(cmd)
        if "--second" in cmd:
            return 1
        first = card(inst, dict(seed=1, energy_per_site=-.2, sigma_per_site=.001,
                               qualified=True, state_hash="h", status="pass"))
        first["spin_host_work"] = dict(requested=70000, evaluated=46000, calls=700)
        R.stamp(inst, first, json.loads((out/"plan.json").read_text())["provenance"])
        (out/"first.json").write_text(json.dumps(first))
        return 0

    monkeypatch.setattr(run_pair.subprocess, "call", stop_at_second)
    args = ["--instance-file", str(source), "--state", f"c:{source}", "--dir", str(out),
            "--spin-host-dedup", "--seeds", "1", "2"]
    assert run_pair.main(args) == 1
    plan = json.loads((out/"plan.json").read_text())
    assert plan["spin_host_dedup"] is plan["provenance"]["spin_host_dedup"] is True
    assert len(seen) == 2 and "--second" in seen[1]
    assert all("--spin-host-dedup" in cmd for cmd in seen)


def test_own_local_energy_direct_host_matches_jax_path():
    """Calling model.host directly in own_local_energy_fn gives identical energies without tail padding."""
    from qrec_verify import external as EX, hamiltonians as Hm, instance as I, score as SC
    import jax
    inst = I.load("J1J2/square_16_P_0.2")
    system = Hm.build(inst)
    calls = []
    def raw(x):
        calls.append(len(x))
        w = np.linspace(0.05, 0.2, x.shape[1])
        return (x.astype(np.float64) @ w + 0.1j * (x[:, 0] * x[:, 1])).astype(np.complex128)
    host = EX.HostLogPsi(raw, system.n_sites, chunk=4096, name="python:test")
    model = EX._host_module()(host=host)
    variables = model.init(jax.random.key(0), np.ones((1, system.n_sites), dtype=np.int8))
    x = np.asarray(system.hilbert.random_state(jax.random.key(5), 8), dtype=np.int8)
    for compact in (False, True):
        calls.clear()
        fn = SC.own_local_energy_fn(system, model, chunk=16, compact=compact)
        e_direct = fn(variables, x)
        assert sum(calls) > 0
        # Compare against a non-host wrapper around the same function (takes the padded jax.jit path)
        ref_model = type("Ref", (), {"apply": lambda self, v, z: model.apply(v, z)})()
        e_ref = SC.own_local_energy_fn(system, ref_model, chunk=16, compact=compact)(variables, x)
        np.testing.assert_array_equal(e_direct, e_ref)


def test_own_local_energy_direct_host_keeps_the_batch_limit():
    """--chunk-size and --spin-batch limit the rows of one host call on the direct path too."""
    from qrec_verify import external as EX, hamiltonians as Hm, instance as I, score as SC
    import jax
    system = Hm.build(I.load("J1J2/square_16_P_0.2"))
    calls = []

    def raw(x):
        calls.append(len(x))
        return (x.astype(np.float64) @ np.linspace(0.05, 0.2, x.shape[1])).astype(np.complex128)
    model = EX._host_module()(host=EX.HostLogPsi(raw, system.n_sites, chunk=4096, name="python:test"))
    x = np.asarray(system.hilbert.random_state(jax.random.key(5), 8), dtype=np.int8)
    for compact in (False, True):
        calls.clear()
        fn = SC.own_local_energy_fn(system, model, chunk=16, compact=compact)
        fn({}, x)
        assert max(calls) == 16
        if compact:
            assert fn.compact_work["model_rows"] == sum(calls)
        else:
            assert sum(calls) == len(x) * (1 + system.hamiltonian.max_conn_size)


def test_own_local_energy_ignores_a_foreign_host_field():
    """A state's own module with a field called host is evaluated through its apply, not through that field."""
    from qrec_verify import hamiltonians as Hm, instance as I, score as SC
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from typing import Any
    system = Hm.build(I.load("J1J2/square_16_P_0.2"))

    class Foreign(nn.Module):
        host: Any

        @nn.compact
        def __call__(self, x):
            return (x @ jnp.linspace(0.05, 0.2, x.shape[-1])).astype(jnp.complex128)

    def other(x):
        raise AssertionError("the field called host is not log psi")
    x = np.asarray(system.hilbert.random_state(jax.random.key(5), 4), dtype=np.int8)
    plain = type("Plain", (), {"apply": lambda self, v, z: Foreign(host=None).apply(v, z)})()
    for compact in (False, True):
        got = SC.own_local_energy_fn(system, Foreign(host=other), chunk=16, compact=compact)({}, x)
        np.testing.assert_array_equal(got, SC.own_local_energy_fn(system, plain, chunk=16, compact=compact)({}, x))
