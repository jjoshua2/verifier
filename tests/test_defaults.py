"""What a plain-looking command does by itself on lattices, against --plain: the same numbers, sooner or safer."""
import json

import numpy as np
import pytest

import op_verify
import run_pair
from test_pair import fixture
from test_resume import Clock, TIMED, compile_once, same, series, stopped  # noqa: F401
from qrec_verify.external import SpinEnergyHost
from qrec_verify import external as EX, instance as I, research as R, resume, score as SC


def spin_args(d, *extra):
    d.mkdir(exist_ok=True)
    (d / "i.json").write_text(json.dumps(I.load("J1J2/square_16_P_0.5")))
    (d / "s.py").write_text("import jax.numpy as jnp\n"
                            "def build(instance):\n"
                            "    def apply(p, x):\n"
                            "        return jnp.logaddexp(x @ p['w'], -(x @ p['w'])).sum(-1) + 0.3j * (x[:, 0] * x[:, 5])\n"
                            "    return apply\n")
    np.savez(d / "p.npz", w=np.random.default_rng(1).normal(0, 0.15, (16, 8)))
    return ["score", "--instance-file", str(d / "i.json"), "--state", f"jax:{d / 's.py'}:build", "--params",
            str(d / "p.npz"), "--min-samples", "16384", "--spin-burn", "300", "--seed", "3", "--out",
            str(d / "card.json"), *extra]


def card(d):
    return json.loads((d / "card.json").read_text())


def untimed(o):
    """A spin report without its clock readings."""
    if isinstance(o, dict):
        return {k: untimed(v) for k, v in o.items() if k not in ("burn", "elapsed_s", "provenance", "run_id")}
    return [untimed(v) for v in o] if isinstance(o, list) else o


@pytest.mark.parametrize("second", [False, True])
def test_spin_defaults_against_plain(tmp_path, monkeypatch, second):
    extra = ["--second"] if second else []
    a, b, c = (tmp_path / x for x in "abc")
    codes = [op_verify.main(spin_args(d, *extra, *more)) for d, more in ((a, []), (b, ["--plain"]))]
    assert codes[0] == codes[1]
    auto, plain = card(a), card(b)
    even = auto
    if second:                                                       # its spacing draws other samples, the rest changes nothing
        assert (auto["sweeps_per_sample"], plain["sweeps_per_sample"]) == (SC.SECOND_SWEEPS, 1)
        assert abs(auto["energy_total"] - plain["energy_total"]) < 5 * np.hypot(auto["sigma_total"], plain["sigma_total"])
        with monkeypatch.context() as m:
            m.setattr(SC, "SECOND_SWEEPS", 1)
            op_verify.main(spin_args(tmp_path / "e", *extra))
        even = card(tmp_path / "e")
    np.testing.assert_allclose(even["energy_total"], plain["energy_total"], rtol=1e-12)
    np.testing.assert_allclose(even["sigma_total"], plain["sigma_total"], rtol=1e-9)
    assert all(even[k] == plain[k] for k in ("status", "n_samples", "stop", "seed", "n_burn"))
    assert auto["research"]["spin_compact"] is True and "spin_compact" not in plain["research"]
    assert ("compact_work" in auto) == second and "compact_work" not in plain
    assert (a / "card.json.diagnostics.json").exists() and not list(b.glob("*diagnostics*"))
    assert auto["spin_screen"] is False and "spin_advisories" in auto
    if second:
        assert auto["compact_work"]["padding_skipped"] > 0
    with stopped(monkeypatch, 4):                                    # and the report goes on after a stop as well
        op_verify.main(spin_args(c, *extra))
    assert op_verify.main(spin_args(c, *extra)) == codes[0]
    again = card(c)
    assert len(again.pop("resumed_at")) == 1 and auto.pop("resumed_at") == []
    same(auto, again, skip=TIMED | {"state", "state_id", "state_spec", "abort_report"})
    reports = [untimed(json.loads((d / "card.json.diagnostics.json").read_text())) for d in (a, c)]
    assert reports[0] == reports[1]


@pytest.mark.parametrize("model", ["J1J2/square_16_P_0.5", "Hubbard/square_16_P_4_8"])
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("plain", [False, True])
def test_plain_asks_for_every_sweep_of_the_second_spin_sampler_only(tmp_path, monkeypatch, model, second, plain):
    class Asked(Exception):
        pass

    def evaluate(*a, **k):
        raise Asked(k["spin_sweeps"])
    monkeypatch.setattr(SC, "evaluate", evaluate)
    monkeypatch.setattr(op_verify.EX, "load_state", lambda *a, **k: EX.LoadedState("jax", None, {}))
    monkeypatch.setattr(op_verify.R, "provenance", lambda *a: {})
    args = ["score", "--instance-file", str(I.INSTANCES / f"{model}.json"), "--state", "jax:x.py:build", "--seed", "1", *["--second"] * second, *["--plain"] * plain]
    with pytest.raises(Asked) as asked:
        op_verify.main(args)
    assert asked.value.args == (1 if plain and second and model.startswith("J1J2") else None,)


def test_shortcut_that_differs_is_dropped_with_its_reason(tmp_path, monkeypatch):
    make = SC.own_local_energy_fn

    def broken(*args, **kw):                                         # wrong only while it skips the padding
        good = make(*args, **kw)

        def f(variables, x):
            return good(variables, x) + (1e-3 if good.compact_work is not None else 0.0)
        f.__dict__ = good.__dict__
        return f
    ref, _ = series(tmp_path, "spin", True, fallback=True)
    monkeypatch.setattr(SC, "own_local_energy_fn", broken)
    got, _ = series(tmp_path, "spin-compact", True, fallback=True)
    same(ref, got, skip=TIMED | {"compact_work"})
    cut, _ = series(tmp_path, "spin-compact", True, "f.json", [1, 4], fallback=True)
    same(got, cut)
    strict, _ = series(tmp_path, "spin-compact", True)               # as with --spin-compact --plain
    assert strict["incomplete"] and strict["stop"] == "local_energy_mismatch"


@pytest.mark.parametrize("position", [False, True])
def test_repeated_host_rows_are_reused_only_if_the_first_call_agrees(tmp_path, position):
    def run(name=None, stops=(), check=True, dedup=True):
        def fn(x):                                                   # with `position` a row's place changes its value
            return 0.1 * x[:, 0] * x[:, 5] - 0.2j * (x[:, 1] * x[:, 2]) + position * 1e-13 * np.arange(len(x))
        hosts = []

        def energy_host(host):
            hosts.append(SpinEnergyHost(host, check=check) if dedup else None)
            return hosts[-1]
        return series(tmp_path, "spin-c", False, name, stops, fn=fn, energy_host=energy_host)[0], hosts[-1]
    ref, _ = run(dedup=False)
    got, host = run()
    count = {"host"}                                                 # calls of the state differ, that is the point
    same(ref, got, skip=TIMED | count)
    assert (host.fallback is not None) == position
    assert (host.work["evaluated"] < host.work["requested"]) != position
    cut, again = run("h.json", [1, 4])
    same(got, cut)
    assert (again.fallback, again.work) == (host.fallback, host.work)


def test_audit_accepts_a_named_fallback_only():
    from research_cards import card as full
    inst = I.load("J1J2/square_16_P_0.5")
    c = full(inst, dict(seed=76, energy_per_site=-.2, sigma_per_site=.001, qualified=True, state_hash="h",
                        status="pass", variant="second"))
    c["research"]["spin_compact"] = True
    assert R.audit_card(inst, c, "test")
    assert R.audit_card(inst, dict(c, compact_fallback=""), "test")
    assert R.audit_card(inst, dict(c, compact_fallback="energies differ"), "test") == []


@pytest.fixture
def clock(monkeypatch):
    """Every sweep takes one second, or Clock.rate, and the first call five minutes more, as with a compilation."""
    import netket as nk
    draw, calls = nk.vqs.MCState.sample, [0]

    def timed(self, *args, **kw):
        calls[0] += 1
        Clock.now += kw.get("chain_length", 1) * Clock.rate + 300 * (calls[0] == 1)
        return draw(self, *args, **kw)
    monkeypatch.setattr(Clock, "rate", 1, raising=False)
    monkeypatch.setattr(nk.vqs.MCState, "sample", timed)
    monkeypatch.setattr(SC, "time", Clock())
    monkeypatch.setattr(SC.os, "getloadavg", lambda: (0.0, 0.0, 0.0))


@pytest.mark.parametrize("limit,forecast,reason,blocks", [
    (5000, True, "cannot_finish_in_time", 0),                        # 556 s, then 9 x 256 s of burn-in: over at the third
    (5000, False, "time_cap_in_burn_in", 0),
    (4500 + 20 * 8, True, "cannot_finish_in_time", 5),               # sampling needs 100 blocks, room for about 20
    (4500 + 70 * 8, True, "cannot_finish_in_time", 41),              # goes on while twice the speed would still do
    (4500 + 70 * 8, False, "time_cap", 71),
    (4500 + 120 * 8, True, "target", 100)])
def test_runs_that_cannot_finish_stop_early(tmp_path, clock, limit, forecast, reason, blocks):
    long = limit == 5000
    if long:
        limit = 556 + 2 * 256 + 100
    ser, _ = series(tmp_path, "jax", False, n_burn=2560 if long else 256, min_samples=100 * 8 * 64,
                    max_seconds=limit if long else 556 + (limit - 4500), forecast=forecast)
    assert ser["stop"] == reason
    if not blocks:
        assert ser["incomplete"] and ser["n_samples"] == 0
        assert ser["n_burn"] == (768 if forecast else 1024)
    else:
        assert abs(ser["n_blocks"] - blocks) <= 1


def test_slow_or_busy_machines(tmp_path, clock, monkeypatch):
    monkeypatch.setattr(Clock, "rate", 3)                            # 1068 s for the first chunk is evidence enough
    over = dict(n_burn=2560, min_samples=8 * 64, forecast=True)
    ser, _ = series(tmp_path, "jax", False, max_seconds=5000, **over)
    assert ser["stop"] == "cannot_finish_in_time" and ser["n_burn"] == 256
    # the same speed while other work fills the machine says little about this run
    Clock.now, lines = 0.0, []
    monkeypatch.setattr(SC.os, "getloadavg", lambda: (1e3, 0.0, 0.0))
    ser, _ = series(tmp_path, "jax", False, max_seconds=5000, log=lines.append, **over)
    assert ser["stop"] == "time_cap_in_burn_in" and ser["n_burn"] > 256
    assert sum("keeps this machine busy" in x for x in lines) == 1


def test_pair_plans_what_it_turns_on(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_pair.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or -9)
    base = spin_args(tmp_path / "s")[1:7]
    for name, extra, on in (("auto", [], True), ("plain", ["--plain"], False)):
        d = tmp_path / name
        assert run_pair.main([*base, "--dir", str(d), *extra]) == 1
        plan = json.loads((d / "plan.json").read_text())
        assert (plan.get("spin_diagnostics", False) is on and ("--spin-compact" in calls[-1]) is on
                and ("--abort-report" in calls[-1]) is on and ("--plain" in calls[-1]) is not on)
        assert plan["provenance"].get("spin_compact", False) is on and plan.get("continues", False) is True
    fixture(tmp_path)
    args = ["--instance-file", str(tmp_path / "instance.json"), "--state", f"jax:{tmp_path / 'state.py'}:build"]
    assert run_pair.main([*args, "--dir", str(tmp_path / "hubbard")]) == 1
    assert "--spin-compact" not in calls[-1] and "--abort-report" not in calls[-1]
    assert (tmp_path / "hubbard" / "plan.json").exists() and "Hubbard" in resume.MODELS
