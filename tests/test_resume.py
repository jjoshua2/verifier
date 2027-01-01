"""A stopped and continued lattice score is the unbroken one, bit for bit (qrec_verify/resume.py, on by default).

    python -m pytest tests/test_resume.py                        # small runs, a few minutes
    QMBL_FULL_PAIR=1 python -m pytest tests/test_resume.py       # and two full pairs, one of them killed twice
"""
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import op_verify
import run_pair
from test_pair import fixture
from qrec_verify import external as EX, hamiltonians as Hm, score as SC
from qrec_verify import resume
from qrec_verify.resume import Checkpoint

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def compile_once(tmp_path_factory):
    """Every start compiles the same programs, most of the time here: keep them on disk. Drop them from memory after
    each test, because XLA on a CPU runs out of memory maps after some hundred programs in one process."""
    import jax
    jax.config.update("jax_compilation_cache_dir", str(tmp_path_factory.getbasetemp() / "jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    yield
    jax.config.update("jax_compilation_cache_dir", None)
    jax.clear_caches()


TIMED = {"wall_s"}
PATHS = {"state", "state_id", "state_spec"}                          # the runs compared lie in different folders


class Stop(Exception):
    pass


class Stopping(Checkpoint):
    """Dies right after its n-th save, as a killed process would."""
    left = 0

    def save(self, *args):
        super().save(*args)
        self.left -= 1
        if self.left == 0:
            raise Stop


class Clock:
    """Seconds that pass only with the sweeps drawn, so a time limit can be tested exactly."""
    now = 0.0

    def perf_counter(self):
        return Clock.now


def make(tmp_path, kind, second, shift=0.0, fn=None):
    fixture(tmp_path)
    if kind.startswith("spin"):
        import jax
        import netket as nk
        inst, system = SC.small_system("j1j2:4x4:0.5")
        model = nk.models.RBM(alpha=1, param_dtype=complex)
        variables = model.init(jax.random.key(3), np.ones((1, 16)))
        sampler = SC.second_sampler(system, inst, spin_chains=8) if second else SC.spin_sampler(system, 8, 4)
        if kind in ("spin-dedup", "spin-c"):
            c = EX.HostLogPsi(fn or (lambda x: 0.1 * x[:, 0] * x[:, 5] - 0.2j * (x[:, 1] * x[:, 2])), 16, name="c:test")
            return (system, EX._host_module()(c), {"params": {}}, sampler,
                    dict(energy_host=None if second else EX.SpinEnergyHost(c)))
        return system, model, variables, sampler, dict(spin_batch=5)
    if kind == "tj":
        import jax
        import netket as nk
        inst, system = SC.small_system("tj:ladder-2x5:10:P:4,4:0.5")
        model = nk.models.RBM(alpha=1, param_dtype=complex)
        variables = model.init(jax.random.key(3), np.ones((1, 20)))
        return (system, model, variables, SC.second_sampler(system, inst) if second else SC.default_sampler(system, inst),
                {})
    if kind in ("phonons", "bosons"):
        from qrec_verify import bosons
        inst = bosons.small_instance("HubbardHolstein/chain_4_A_e4_U2_w2_g1" if kind == "phonons" else "BoseHubbard/square_9_P_b9_U8")
        system, d = Hm.build(inst), bosons.n_dof(inst)
        host = EX.HostLogPsi(lambda x: -0.4 * np.abs(x[:, :4] * x[:, -4:] - 0.6).sum(-1) - 0.2 * x[:, -4:].sum(-1) + 0j, d)
        return (system, EX._host_module()(host), {"params": {}},
                SC.second_sampler(system, inst) if second else SC.default_sampler(system, inst), {})
    inst = json.loads((tmp_path / "instance.json").read_text())
    system = Hm.build(inst)
    if kind == "host":
        fn = EX.HostLogPsi(lambda x: shift - 0.21 * (x[:, :9] * x[:, 9:]).sum(-1).astype(complex), 18)
        model, variables = EX._host_module()(fn), {"params": {}}
    else:
        st = EX.load_state(f"jax:{tmp_path / 'state.py'}:build", str(tmp_path / "params.npz"), inst)
        model, variables = st.model, st.variables
    return system, model, variables, SC.second_sampler(system, inst) if second else SC.default_sampler(system, inst), {}


def series(tmp_path, kind, second, name=None, stops=(), finish=True, shift=0.0, identity=None, kernel=None, fn=None,
           energy_host=None, **over):
    """The raw series of one small score. With a name it is saved there, and killed after each number of saves."""
    checkpoints = []

    def once(n):
        system, model, variables, sampler, extra = make(tmp_path, kind, second, shift, fn)
        if energy_host is not None:
            extra["energy_host"] = energy_host(model.host)
        k = SC.own_local_energy_fn(system, model, 512, compact=kind == "spin-compact") if second else (
            kernel(system, model) if kernel else None)
        ck = Stopping(tmp_path / name, identity or {"seed": 7}) if name else None
        if ck is not None:
            ck.left = n
            checkpoints.append(ck)
        args = dict(n_burn=600, block=8, min_samples=8 * 8 * sampler.n_chains, sigma_target_total=None,
                    max_seconds=3600)
        out = SC.collect_adaptive(system, model, variables, sampler, seed=7, kernel=k, own=second, stop_invalid=True,
                                  checkpoint=ck, **{"log": lambda *a: None, **args, **extra, **over})
        if getattr(model, "host", None) is not None:
            out["host"] = (model.host.n_calls, model.host.n_configs)
        if energy_host is None and extra.get("energy_host") is not None:
            out["energy_work"] = extra["energy_host"].work
        if hasattr(k, "compact_work"):
            out["compact_work"] = k.compact_work
        return out
    for n in stops:
        with pytest.raises(Stop):
            once(n)
    return once(0) if finish else None, checkpoints


def same(a, b, skip=TIMED):
    assert a.keys() == b.keys()
    for key in a.keys() - skip:
        np.testing.assert_equal(a[key], b[key], err_msg=key)         # exact, also for arrays and nested reports


def same_file(a, b):
    """The last saves agree too: sampler and its random key, the scorer's generators, all series and checks."""
    (ha, da), (hb, db) = (Checkpoint(p, {"seed": 7})._read() for p in (a, b))
    assert da.keys() == db.keys() and all(np.array_equal(da[k], db[k], equal_nan=da[k].dtype.kind in "fc") for k in da)
    for h in (ha, hb):
        h["scalars"].pop("wall"), h["scalars"].pop("pace")
        h.pop("resumed_at")
    assert ha == hb


# 600 sweeps are three burn-in chunks. Stop in the burn-in, at its end, after one block and after three more.
STOPS = [2, 1, 1, 3]
WHERE = [dict(burn=512, blocks=0), dict(burn=600, blocks=0), dict(burn=600, blocks=1), dict(burn=600, blocks=4)]


@pytest.mark.parametrize("kind,second", [("jax", False), ("jax", True), ("host", False), ("host", True),
                                         ("tj", False), ("tj", True), ("spin", False), ("spin", True), ("spin-compact", True),
                                         ("spin-dedup", False), ("phonons", False), ("phonons", True), ("bosons", False),
                                         ("bosons", True)])
def test_continued_run_is_the_unbroken_run(tmp_path, kind, second):
    plain, _ = series(tmp_path, kind, second)
    whole, _ = series(tmp_path, kind, second, "whole.json")
    cut, starts = series(tmp_path, kind, second, "cut.json", STOPS)
    same(plain, whole)                                               # saving changes nothing
    same(plain, cut)
    same_file(tmp_path / "whole.json", tmp_path / "cut.json")
    assert starts[-1].resumed_at == WHERE and whole["stop"] == "target" and whole["n_blocks"] == 8
    again, _ = series(tmp_path, kind, second, "whole.json")           # died after the last block, before the scorecard
    same(plain, again)


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("reason", ["target", "max_samples", "time_cap", "time_cap_in_burn_in"])
def test_stopping_decisions(tmp_path, monkeypatch, second, reason):
    per_block = 8 * (128 if second else 64)
    skip = TIMED
    if reason == "target":                                           # a precision target, not met at the first look
        full, _ = series(tmp_path, "jax", second, min_samples=24 * per_block)
        sig = [SC.S.sigma_estimates(full["e_loc"][:, :8 * b])["sigma"] for b in range(4, 25, 4)]
        over = dict(min_samples=1, sigma_target_total=(min(sig[1:]) + sig[0]) / 2)
    elif reason == "max_samples":
        over = dict(min_samples=99 * per_block, max_samples=6 * per_block)
    else:
        import netket as nk
        draw = nk.vqs.MCState.sample

        def timed(self, *args, **kw):
            Clock.now += kw.get("chain_length", 1)
            return draw(self, *args, **kw)
        monkeypatch.setattr(nk.vqs.MCState, "sample", timed)
        monkeypatch.setattr(SC, "time", Clock())
        over = dict(min_samples=99 * per_block, max_seconds=300 if reason.endswith("burn_in") else 650)
        skip = set()                                                 # here the seconds must agree as well
    a, _ = series(tmp_path, "jax", second, **over)
    Clock.now += 12345                                               # the time between two starts costs nothing
    b, starts = series(tmp_path, "jax", second, "s.json", [1] if reason.endswith("burn_in") else [1, 4], **over)
    same(a, b, skip=skip)
    assert a["stop"] == reason and len(starts[-1].resumed_at) == len(starts) - 1
    if not reason.endswith("burn_in"):
        assert 4 < a["n_blocks"] < 25


def test_failed_check_stops_at_the_same_block(tmp_path):
    def kernel(system, model):
        good = SC.own_local_energy_fn(system, model, 512)

        def bad(variables, x):                                       # wrong on a few configurations only
            x = np.asarray(x)
            return good(variables, x) + 1e-3 * (x[:, 0] * x[:, 13] == 1)
        return bad
    over = dict(kernel=kernel, min_samples=200 * 8 * 64)
    a, _ = series(tmp_path, "jax", False, **over)
    blocks = a["n_steps"] // 8
    assert a["incomplete"] and a["stop"] == "kernel_mismatch"
    if blocks < 3:
        pytest.fail(f"the wrong kernel was caught in block {blocks}, too early for this test")
    b, _ = series(tmp_path, "jax", False, "k.json", [2, 2, blocks - 2], **over)
    same(a, b)


def test_changed_state_is_refused(tmp_path):
    for name, stops in (("burn.json", [1]), ("block.json", [4])):
        series(tmp_path, "host", False, name, stops, finish=False)
        before = resume.beside(tmp_path / name).read_bytes()
        with pytest.raises(ValueError, match="other amplitudes"):
            series(tmp_path, "host", False, name, shift=1e-6)
        assert resume.beside(tmp_path / name).read_bytes() == before


def test_same_state_drifting_later_still_fails_the_repeat_check(tmp_path, monkeypatch):
    series(tmp_path, "host", False, "c.json", [4], finish=False)
    monkeypatch.setattr(Checkpoint, "_same_amplitudes", lambda self, vs: None)
    ser, _ = series(tmp_path, "host", False, "c.json", shift=1e-6)
    assert ser["incomplete"] and ser["stop"] == "state_not_repeatable" and not ser["repeat_check"]["pass"]


def test_foreign_and_damaged_files_are_refused(tmp_path):
    series(tmp_path, "jax", False, "c.json", [2], finish=False)
    path = resume.beside(tmp_path / "c.json")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="different: seed"):
        series(tmp_path, "jax", False, "c.json", identity={"seed": 8})
    with pytest.raises(ValueError, match="layout"):                  # the other sampler, were its name forged
        series(tmp_path, "jax", True, "c.json")
    assert path.read_bytes() == before
    path.write_bytes(before[:len(before) // 2])
    with pytest.raises(ValueError, match="damaged"):
        Checkpoint(tmp_path / "c.json", {"seed": 7}).check()
    np.savez(path, head=np.array([{}], dtype=object))                # never unpickled
    with pytest.raises(ValueError, match="damaged"):
        Checkpoint(tmp_path / "c.json", {"seed": 7}).check()


def score_args(d, *extra):
    return ["score", *fixture(d)[:6], "--min-samples", "4096", "--seed", "3", "--out", str(d / "card.json"), *extra]


@contextlib.contextmanager
def stopped(monkeypatch, saves):
    """The command inside dies after some saves."""
    save, left = Checkpoint.save, [saves]

    def dying(self, *args):
        save(self, *args)
        left[0] -= 1
        if left[0] == 0:
            self._lock.close()                                       # as the end of the process does
            raise Stop
    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(Checkpoint, "save", dying)
        yield


def stopped_score(d, monkeypatch, saves=3, *extra):
    """Run the plain command and die after some saves. Returns the file it leaves."""
    with stopped(monkeypatch, saves):
        op_verify.main(score_args(d, *extra))
    assert not (d / "card.json").exists()
    return resume.beside(d / "card.json")


@pytest.mark.parametrize("second", [False, True])
def test_same_command_continues_by_default(tmp_path, monkeypatch, capfd, second):
    extra = ["--second"] if second else []
    whole, cut, plain = (tmp_path / x for x in ("whole", "cut", "plain"))
    for d in (whole, cut, plain):
        d.mkdir()
    assert op_verify.main(score_args(whole, *extra)) == 0
    assert op_verify.main(score_args(plain, "--plain", *extra)) == 0
    assert "progress is not saved: --plain" in capfd.readouterr().out
    path = stopped_score(cut, monkeypatch, 3, *extra)
    assert path.exists()
    assert op_verify.main(score_args(cut, *extra)) == 0
    a, b, c = (json.loads((d / "card.json").read_text()) for d in (whole, cut, plain))
    assert a.pop("resumed_at") == [] and len(b.pop("resumed_at")) == 1 and "resumed_at" not in c
    same(a, b, skip=TIMED | PATHS)
    assert a.pop("speedups")["energy_check"]["used"] and c.pop("speedups") == "off"    # --plain is on the card
    assert a["research"].pop("plain") is False and c["research"].pop("plain") is True   # and changes nothing else
    same(a, c, skip=TIMED | PATHS)
    for d in (whole, cut, plain):                                    # nothing left behind, and the card can be made again
        assert not [p.name for p in d.iterdir() if "progress" in p.name or p.name.endswith((".tmp", ".lock"))]


def test_command_line_refuses_every_other_measurement(tmp_path, monkeypatch, capfd):
    path = stopped_score(tmp_path, monkeypatch, 3)
    before = path.read_bytes()

    def refused(word, args):
        capfd.readouterr()
        assert op_verify.main(args) == resume.CANNOT_CONTINUE
        err = capfd.readouterr().err
        assert "cannot continue" in err and word in err, err
        assert path.read_bytes() == before and not (tmp_path / "card.json").exists()
    base = score_args(tmp_path)
    for word, extra in (("seed", ["--seed", "4"]), ("second", ["--second"]), ("min_samples", ["--min-samples", "8192"]),
                        ("max_hours", ["--max-hours", "9"]), ("sigma_target", ["--sigma-target", "0.1"]),
                        ("chunk_size", ["--chunk-size", "64"]), ("host_chunk", ["--host-chunk", "64"])):
        refused(word, base + extra)
    for name, word, change in (
            ("params.npz", "checkpoint_sha256", lambda p: np.savez(p, u=np.float64(-0.22))),
            ("state.py", "state_file_sha256", lambda p: p.write_text(p.read_text() + "# another file\n")),
            ("instance.json", "instance_sha256", lambda p: p.write_text(p.read_text().replace("4.0", "5.0")))):
        p = tmp_path / name
        old = p.read_bytes()
        change(p)
        refused(word, base)
        p.write_bytes(old)
    with monkeypatch.context() as m:
        m.setattr(op_verify.R, "source_digest", lambda: "0" * 64)
        refused("verifier_sha256", base)
    with monkeypatch.context() as m:
        m.setattr(op_verify.R, "versions", lambda: {"netket": "3.22.4"})
        refused("dependencies.netket", base)
    with monkeypatch.context() as m:
        m.setenv("JAX_ENABLE_X64", "0")
        refused("runtime.env.JAX_ENABLE_X64", base)
    held = resume.lock(Path(f"{path}.lock"))                         # another process still writes this card
    refused("in use", base)
    held.close()
    path.write_bytes(before[:len(before) // 2])
    assert op_verify.main(base) == resume.CANNOT_CONTINUE and "damaged" in capfd.readouterr().err
    path.write_bytes(before)
    assert op_verify.main(base) == 0


def test_a_full_disk_does_not_end_the_run(tmp_path, monkeypatch, capfd):
    def full(self, head, data):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Checkpoint, "_write", full)
    assert op_verify.main(score_args(tmp_path)) == 0
    out = capfd.readouterr().out
    assert out.count("can no longer be saved") == 1 and "No space left" in out


def test_no_progress_for_other_models_and_diagnostics(tmp_path):
    for model in ("HEG2D", "HEG3D", "QDot2D", "Hchain", "Hsheet", "Impurity"):
        assert model not in resume.MODELS
    # Gas progress uses a separate checkpoint format. An uninterrupted run has
    # an empty history, while a claimed stop off the burn boundary is invalid.
    from research_cards import card
    inst = dict(instance_id="test/gas", model="HEG3D", lattice="sc", n_sites=14, boundary="P",
                params={"N_up": 7, "N_dn": 7, "rs": 30}, rows=[])
    c = card(inst, dict(seed=2, variant="first", energy_per_site=-.1, sigma_per_site=.001,
                        qualified=True, state_hash="fixture", status="pass", resumed_at=[]))
    assert not op_verify.R.audit_card(inst, c, "A")
    c["resumed_at"] = [dict(burn=1, blocks=0)]
    assert any("record of stops" in e for e in op_verify.R.audit_card(inst, c, "A"))


def test_integer_configurations_need_no_rounding():
    seen = []
    f = EX.HostLogPsi(lambda x: seen.append(x.copy()) or np.zeros(len(x), complex), 16)
    x = np.random.default_rng(0).integers(0, 2, (50, 16))
    for dtype in (np.int8, np.int64, np.uint8, bool, np.float32, np.float64):
        f(x.astype(dtype))
    f(x + 1e-9)
    f(np.asfortranarray(x.astype(np.int8)))
    assert all(y.dtype == np.int8 and y.flags["C_CONTIGUOUS"] and (y == x).all() for y in seen)
    y = np.arange(-128, 128).reshape(16, 16)
    f(y.astype(np.int8))
    assert (seen[-1] == np.rint(y).astype(np.int8)).all()


def pair_args(d, *extra):
    return [*fixture(d)[:-4], "--dir", str(d / "pair"), *extra]


def test_pair_continues_by_the_same_command_only(tmp_path, monkeypatch, capfd):
    codes = iter([-9, resume.CANNOT_CONTINUE, 1])
    calls = []
    monkeypatch.setattr(run_pair.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or next(codes))
    assert run_pair.main(pair_args(tmp_path)) == 1                   # the scorer was killed
    d = tmp_path / "pair"

    def refused(word, *extra):
        files = {p.name: p.read_bytes() for p in d.iterdir()}
        capfd.readouterr()
        with pytest.raises(SystemExit):
            run_pair.main(pair_args(tmp_path, *extra))
        assert word in capfd.readouterr().err
        assert files == {p.name: p.read_bytes() for p in d.iterdir()}
    refused("max_hours", "--max-hours", "1")
    refused("seeds", "--seeds", "7", "8")
    refused("already exists", "--plain")
    with monkeypatch.context() as m:
        m.setattr(resume, "runtime", lambda devices=True: {"cpu": "another"})
        refused("runtime.cpu")
    held = resume.lock(d / ".lock")
    refused("in use")
    held.close()
    assert run_pair.main(pair_args(tmp_path)) == 1                   # the scorer refuses, for a reason only it can see
    assert "pair is unchanged" in capfd.readouterr().err and not (d / "summary.json").exists()
    assert run_pair.main(pair_args(tmp_path)) == 1                   # now the scorer itself fails
    seeds = [c[c.index("--seed") + 1] for c in calls]
    assert len(set(seeds)) == 1 and (d / "summary-interrupted-1.json").exists()
    refused("already has its result")                                # a failure is a result, not an interruption


@pytest.mark.skipif(os.environ.get("QMBL_FULL_PAIR") != "1", reason="set QMBL_FULL_PAIR=1 for two full-budget pairs")
def test_killed_pair_equals_unbroken_pair(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    seeds = ["--seeds", "5", "6"]
    assert run_pair.main(pair_args(tmp_path / "a", *seeds)) == 0
    d = tmp_path / "b" / "pair"
    command = [sys.executable, str(ROOT / "run_pair.py"), *pair_args(tmp_path / "b", *seeds)]
    for label in ("first", "second"):                                # kill the whole pair once in each run
        proc = subprocess.Popen(command, start_new_session=True)
        progress = d / f"{label}.progress"
        while proc.poll() is None and not (progress.exists() and int(progress.read_text().split()[0]) >= 30000):
            time.sleep(0.05)
        assert proc.poll() is None, "finished before it could be stopped"
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert subprocess.call(command) == 0
    for label in ("first", "second"):
        one, two = (json.loads((x / f"{label}.json").read_text()) for x in (tmp_path / "a" / "pair", d))
        assert one.pop("resumed_at") == [] and len(two.pop("resumed_at")) == 1
        same(one, two, skip=TIMED | PATHS)
    one, two = (json.loads((x / "summary.json").read_text()) for x in (tmp_path / "a" / "pair", d))
    same(one, two)
    assert not list(d.glob("*.npz*"))


@pytest.mark.parametrize("kind", ["spin", "spin-compact"])
def test_spaced_samples_continue_exactly(tmp_path, kind):
    """The second spin sampler keeps one draw in four. A stopped and continued run gives the same series."""
    want, _ = series(tmp_path, kind, True, sweeps=4)
    got, _ = series(tmp_path, kind, True, "spaced", stops=(2, 3), sweeps=4)
    same(want, got)
    assert want["e_loc"].shape == (8, 64)
