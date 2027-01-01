"""Interrupt small spin controls at each distinct phase. No leaderboard entry is scored."""
import json
from pathlib import Path

import numpy as np
import pytest

from qrec_verify import external as EX, guided, resume, score as SC
from qrec_verify.spin_watch import SpinWatch
from test_resume import Stop, Stopping, compile_once, same  # noqa: F401


@pytest.fixture(scope="module")
def engine():
    return guided.load_engine()


@pytest.fixture
def guide(tmp_path, monkeypatch, engine):
    monkeypatch.setattr(guided, "load_engine", lambda: engine)
    f = np.random.default_rng(9).normal(size=(16, 16))
    path = tmp_path / "guide.npz"
    np.savez(path, f=f+f.T)
    return path


def run(d, guide, *, stop=None, second=False, trace=True, hybrid=True, observe=True):
    inst, system = SC.small_system("j1j2:4x4:0.5")
    sampler = SC.second_sampler(system, inst, spin_chains=4) if second else SC.spin_sampler(system, 4)
    host = EX.HostLogPsi(lambda x: 0.1 * x[:, 0] * x[:, 5] - 0.2j * (x[:, 1] * x[:, 2]), 16, name="c:test")
    model = EX._host_module()(host)
    energy = None if second else EX.SpinEnergyHost(host, check=True)
    kernel = SC.own_local_energy_fn(system, model, 128, compact=True) if second else None
    watch = SpinWatch(d / "report.json", {}, trace=trace) if observe else None
    ck = None
    if stop is not None:
        ck = Stopping(d / "card.json", {"seed": 7})
        ck.left = stop
    out = SC.collect_adaptive(system, model, {"params": {}}, sampler, seed=7, n_burn=8, block=4,
                              min_samples=64, sigma_target_total=None, max_seconds=3600, per_site=16,
                              own=second, kernel=kernel, energy_host=energy, stop_invalid=True, checkpoint=ck, fallback=True,
                              spin_watch=watch, spin_guide=guide, spin_hybrid=bool(guide and hybrid and not second),
                              log=lambda *a: None)
    out["host"] = (host.n_calls, host.n_configs)
    out["work"] = kernel.compact_work if second else energy.work
    return out, ck


@pytest.mark.parametrize("second", [True, False])
def test_guided_spin_series_and_trace(tmp_path, guide, second):
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    plain, _ = run(whole, guide, second=second)
    for i in (1, 1, 1, 1, 2):
        with pytest.raises(Stop):
            run(cut, guide, stop=i, second=second)
    result, ck = run(cut, guide, stop=0, second=second)
    assert ck.resumed_at == [dict(burn=b, blocks=n) for b, n in [(4, 0), (8, 0), (24, 0), (24, 1), (24, 3)]]
    assert result["stop"] == "target"
    same(plain, result, skip={"wall_s", "abort_report"})
    a, b = (json.loads((d / "report.json").read_text()) for d in (whole, cut))
    assert a["trace"]["sha256"] == b["trace"]["sha256"]
    for key in ("tail_stability", "chains_latest", "guided_burn", "status"):
        assert a[key] == b[key]
    for data in (a, b):
        for row in data["blocks"]:
            row.pop("elapsed_s")
    assert a["blocks"] == b["blocks"]
    # Lost the process after the final trace but before the scorecard.
    replay, _ = run(cut, guide, stop=0, second=second)
    same(result, replay)
    # A foreign or damaged trace must fail before recording another restart.
    trace = cut / "report.json.trace.npz"
    trace.write_bytes(b"changed")
    before = ck.path.read_bytes()
    with pytest.raises(resume.CannotContinue, match="damaged spin trace"):
        run(cut, guide, stop=0, second=second)
    assert trace.read_bytes() == b"changed" and ck.path.read_bytes() == before


def test_refuse_incompatible_state_before_writing(tmp_path, guide, monkeypatch):
    d = tmp_path / "cut"
    with pytest.raises(Stop):
        run(d, guide, stop=1)
    path = resume.beside(d / "card.json")
    saved = path.read_bytes()
    # A stop between the first checkpoint and publishing the report leaves no stray report.
    report = d / "report.json"
    assert not report.exists()
    report.write_text('{"run_id":"another"}')
    with pytest.raises(resume.CannotContinue, match="another run"):
        run(d, guide, stop=0)
    assert report.read_text() == '{"run_id":"another"}'
    report.unlink()
    with pytest.raises(resume.CannotContinue, match="diagnostics"):
        run(d, guide, stop=0, trace=False)
    other = tmp_path / "other.npz"
    np.savez(other, f=np.eye(16))
    with pytest.raises(resume.CannotContinue, match="guide or compiled"):
        run(d, other, stop=0)
    monkeypatch.setattr(guided.load_engine(), "sha256", "changed")
    with pytest.raises(resume.CannotContinue, match="guide or compiled"):
        run(d, guide, stop=0)
    assert path.read_bytes() == saved and not report.exists()
    with np.load(path, allow_pickle=False) as z:
        members = dict(z)
    del members["a.burn_moves"]
    np.savez(path, **members)
    with pytest.raises(resume.CannotContinue, match="checksum"):
        run(d, guide, stop=0)


@pytest.mark.parametrize("with_guide", [False, True])
def test_ordinary_production(tmp_path, guide, with_guide):
    kwargs = dict(guide=guide if with_guide else None, hybrid=False, observe=not with_guide, trace=False)
    ref, _ = run(tmp_path / "ref", **kwargs)
    cut = tmp_path / "cut"
    cut.mkdir()
    with pytest.raises(Stop):
        run(cut, stop=4 if with_guide else 2, **kwargs)
    result, _ = run(cut, stop=0, **kwargs)
    same(ref, result, skip={"wall_s", "abort_report"})


def test_pair_reuses_only_its_own_plan(tmp_path, guide, monkeypatch):
    import run_pair
    from qrec_verify import instance as I
    path = tmp_path / "instance.json"
    path.write_text(json.dumps(I.load("J1J2/square_16_P_0.5")))
    d = tmp_path / "pair"
    args = ["--instance-file", str(path), "--state", f"c:{path}", "--dir", str(d),
            "--spin-guide", str(guide), "--spin-hybrid", "--spin-host-dedup", "--spin-compact", "--spin-trace"]
    calls = []
    monkeypatch.setattr(run_pair.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or -9)
    assert run_pair.main(args) == 1
    plan = json.loads((d / "plan.json").read_text())
    assert plan["continues"] and plan["spin_trace"]
    with pytest.raises(SystemExit):
        run_pair.main(args[:-1])
    assert run_pair.main(args) == 1
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "--abort-report" in calls[0] and "--spin-trace" in calls[0]


def test_fresh_process_after_loss_of_hybrid_sampler(tmp_path):
    """A real process exit skips all cleanup. Recompile the guide in each new interpreter."""
    import subprocess
    import sys

    from qrec_verify import instance as I
    path = tmp_path / "instance.json"
    path.write_text(json.dumps(I.load("J1J2/square_16_P_0.5")))
    f = np.random.default_rng(32).normal(size=(16, 16))
    params = tmp_path / "weights.npz"
    np.savez(params, f=f + f.T, u=np.float64(0.13))
    state = tmp_path / "state.py"
    state.write_text("def build(instance):\n"
                     "    def apply(p, x):\n"
                     "        return p['u'] * x[:, 0] * x[:, 5]\n"
                     "    return apply\n")
    code = """
import os, sys
import op_verify
from qrec_verify import resume, score as SC
SC.SPIN.update(n_chains=4, block=4)
if sys.argv.pop(1) == 'stop':
    save = resume.Checkpoint.save
    def interrupt(self, vs, s, *args):
        save(self, vs, s, *args)
        if s['b'] == 1:
            os._exit(77)
    resume.Checkpoint.save = interrupt
sys.exit(op_verify.main(sys.argv[1:]))
"""

    def invoke(out, action, *extra):
        args = [sys.executable, "-u", "-c", code, action, "score", "--instance-file", str(path),
                "--state", f"jax:{state}:build", "--params", str(params), "--spin-guide", str(params),
                "--spin-hybrid", "--spin-trace", "--spin-compact", "--spin-burn", "8", "--min-samples", "64",
                "--out", str(out), "--seed", "7", *extra]
        return subprocess.run(args, cwd=Path(__file__).resolve().parents[1], timeout=240).returncode

    a, b = tmp_path / "plain.json", tmp_path / "cut.json"
    assert invoke(b, "stop") == 77
    saved = resume.beside(b).read_bytes()
    assert invoke(b, "changed", "--seed", "42") == resume.CANNOT_CONTINUE
    assert invoke(b, "plain", "--plain") == resume.CANNOT_CONTINUE
    assert not b.exists() and resume.beside(b).read_bytes() == saved
    assert invoke(b, "continue") in (0, 3)
    assert invoke(a, "control", "--plain") in (0, 3)
    ref, card = [json.loads(p.read_text()) for p in (a, b)]
    assert ref.pop("resumed_at") == [] and card.pop("resumed_at") == [dict(burn=24, blocks=1)]
    assert card["stop"] == "budget" and not resume.beside(b).exists()
    assert not card["full_budget"]
    assert ref["research"].pop("plain") is True and card["research"].pop("plain") is False
    assert ref.pop("speedups") == "off" and card.pop("speedups")["energy_check"]["used"]
    same(ref, card, skip={"wall_s", "abort_report"})
    assert Path(str(a) + ".abort.json.trace.npz").read_bytes() == Path(str(b) + ".abort.json.trace.npz").read_bytes()


@pytest.mark.parametrize("model", ["Hubbard", "tJ", "TFIsing", "J1J2", "Heisenberg"])
def test_history_cannot_skip_the_burn_or_reopen_a_finished_score(model):
    from qrec_verify import research as R
    inst = {"model": model}
    block = (SC.SPIN if SC.is_spin(inst) else SC.FERMION)["block"]
    def valid(*points):
        card = dict(n_burn=4112, n_steps=4 * block,
                    resumed_at=[dict(burn=i, blocks=j) for i, j in points])
        return R.valid_stops(inst, card)
    assert valid((4, 0), (4096, 0), (4112, 0), (4112, 2), (4112, 2))
    for bad in [(-1, 0), (4113, 0), (4096, 1), (4112, -1), (4112, 4), (True, 0)]:
        assert not valid(bad)
    assert not valid((4112, 2), (4112, 1))


@pytest.mark.parametrize("kind", ["jax", "tj"])
@pytest.mark.parametrize("second", [False, True])
def test_shared_lattice_archive(tmp_path, monkeypatch, kind, second):
    """Exercise the shared format and validation on both independent fermion samplers."""
    from test_resume import series
    monkeypatch.setitem(SC.FERMION, "n_chains", 4)
    monkeypatch.setitem(SC.SECOND, "fermion_chains", 4)
    monkeypatch.setattr(SC, "BURN_CHUNK", 4)
    opts = dict(n_burn=8, block=4, min_samples=64)
    plain, _ = series(tmp_path, kind, second, **opts)
    cut, starts = series(tmp_path, kind, second, "cut.json", [1, 2], **opts)
    assert starts[-1].resumed_at == [dict(burn=4, blocks=0), dict(burn=8, blocks=1)]
    assert plain["stop"] == "target"
    same(plain, cut)
