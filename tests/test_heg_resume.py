"""A stopped and continued electron-gas score is the unbroken one, bit for bit (qrec_verify/heg_resume.py).

    python -m pytest -q tests/test_heg_resume.py
"""
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import op_verify
import run_pair
import test_heg_kernels as T
from test_heg_kernels import DATA, FORMS, instance
from qrec_verify import heg_resume, resume
from qrec_verify.heg_resume import GasCheckpoint

ROOT = Path(__file__).resolve().parent.parent
TIMED = {"wall_s", "share_of_run", "state", "state_id", "state_spec"}   # clocks, and paths of the folders compared


@pytest.fixture(autouse=True)
def small_saves(tmp_path_factory, monkeypatch):
    import jax
    jax.config.update("jax_compilation_cache_dir", str(tmp_path_factory.getbasetemp() / "jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    monkeypatch.setattr(heg_resume, "SAVE_EVERY_S", 0.0)       # save at every opportunity, not once an hour
    yield
    jax.config.update("jax_compilation_cache_dir", None)
    jax.clear_caches()


def fixture(d: Path, form="pair2d-one-stage"):
    d.mkdir(parents=True, exist_ok=True)
    model, nu, nd, make = FORMS[form]
    (d / "instance.json").write_text(json.dumps(instance(model, nu, nd, 10)))
    np.savez(d / "params.npz", **make(nu, nd))
    shutil.copy(DATA / (form.split("-")[0] + "_state.py"), d / "state.py")
    return ["--instance-file", str(d / "instance.json"), "--state", f"jax:{d / 'state.py'}:build",
            "--params", str(d / "params.npz")]


def score_args(d, *extra, samples=4096):
    return ["score", *fixture(d), "--min-samples", str(samples), "--seed", "3", "--out", str(d / "card.json"), *extra]


class Stop(Exception):
    pass


@contextlib.contextmanager
def stopped(monkeypatch, saves):
    """The command inside dies right after its n-th save, as a killed process would."""
    save, left = GasCheckpoint.save, [saves]

    def dying(self, *args, **kw):
        before = self.saves
        save(self, *args, **kw)
        if self.saves != before:
            left[0] -= 1
            if left[0] == 0:
                if self.checkpoint._lock is not None:
                    self.checkpoint._lock.close()
                raise Stop
    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(GasCheckpoint, "save", dying)
        yield


def card(d):
    return json.loads((d / "card.json").read_text())


def untimed(v):
    """The card without any wall-clock timing, also nested ones (crowded starts)."""
    if isinstance(v, dict):
        return {k: untimed(x) for k, x in v.items() if k not in TIMED}
    if isinstance(v, list):
        return [untimed(x) for x in v]
    return v


def same(a, b):
    assert json.dumps(untimed(a), sort_keys=True) == json.dumps(untimed(b), sort_keys=True)


def progress(d):
    return [p.name for p in d.iterdir() if "progress" in p.name]


@pytest.mark.parametrize("second,plain", [(False, False), (True, False), (False, True), (True, True)])
def test_continued_score_is_the_unbroken_score(tmp_path, monkeypatch, second, plain):
    extra = (["--second"] if second else []) + (["--plain"] if plain else [])
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    assert op_verify.main(score_args(whole, *extra)) == 3          # 4096 of 65536 samples: a screen
    base = card(whole)
    assert ("resumed_at" in base) == (not plain)
    if plain:
        assert op_verify.main(score_args(cut, *extra)) == 3
        assert "resumed_at" not in card(cut) and not progress(cut)
        same(base, card(cut))
        return
    assert base["resumed_at"] == []
    with stopped(monkeypatch, 3):
        op_verify.main(score_args(cut, *extra))
    assert not (cut / "card.json").exists() and resume.beside(cut / "card.json").exists()
    assert op_verify.main(score_args(cut, *extra)) == 3
    again = card(cut)
    assert len(again.pop("resumed_at")) == 1
    base.pop("resumed_at")
    same(base, again)
    assert not progress(cut)


def test_continued_in_burn_in_and_after_the_last_block(tmp_path, monkeypatch):
    whole = tmp_path / "whole"
    assert op_verify.main(score_args(whole)) == 3
    base = card(whole)
    base.pop("resumed_at")
    for n in (1, "last"):
        cut = tmp_path / f"cut{n}"
        if n == "last":
            # die after the save that follows the last block, as a kill in the closing checks would
            save = GasCheckpoint.save

            def dying(self, *args, **kw):
                save(self, *args, **kw)
                force = kw.get("force", args[7] if len(args) > 7 else False)
                if force and args[3]["b"] and args[3]["completed"] >= 4096:
                    if self.checkpoint._lock is not None:
                        self.checkpoint._lock.close()
                    raise Stop
            with monkeypatch.context() as m, pytest.raises(Stop):
                m.setattr(GasCheckpoint, "save", dying)
                op_verify.main(score_args(cut))
        else:
            with stopped(monkeypatch, n):
                op_verify.main(score_args(cut))
        assert resume.beside(cut / "card.json").exists()
        assert op_verify.main(score_args(cut)) == 3
        again = card(cut)
        assert len(again.pop("resumed_at")) == 1
        same(base, again)


def test_another_state_or_seed_is_refused(tmp_path, monkeypatch, capfd):
    cut = tmp_path / "cut"
    args = score_args(cut)
    with stopped(monkeypatch, 2):
        op_verify.main(args)
    path = resume.beside(cut / "card.json")
    before = path.read_bytes()
    original = (cut / "params.npz").read_bytes()
    p = dict(np.load(cut / "params.npz"))
    p["u"] = p["u"] * 1.5
    np.savez(cut / "params.npz", **p)
    assert op_verify.main(args) == resume.CANNOT_CONTINUE
    assert "checkpoint_sha256" in capfd.readouterr().err
    (cut / "params.npz").write_bytes(original)                  # the same bytes again, so the same hash
    other = list(args)
    other[other.index("--seed") + 1] = "4"
    assert op_verify.main(other) == resume.CANNOT_CONTINUE
    assert "seed" in capfd.readouterr().err
    assert path.read_bytes() == before and not (cut / "card.json").exists()
    assert op_verify.main(args) == 3                               # the original command still continues


@pytest.mark.skipif(__import__("qrec_verify.heg_kernels", fromlist=["x"]).available() is not None, reason="no compiled kernel")
def test_compiled_kernel_continues_exactly(tmp_path, monkeypatch):
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    for d in (whole, cut):
        d.mkdir()
        # 16 electrons: from here on the compiled kernel is chosen
        (d / "instance.json").write_text(json.dumps(instance("HEG3D", 9, 7, 10)))
        np.savez(d / "params.npz", **T.capped3d(9, 7))
        shutil.copy(DATA / "capped3d_state.py", d / "state.py")
    def args(d):
        return ["score", "--instance-file", str(d / "instance.json"), "--state", f"jax:{d / 'state.py'}:build",
                "--params", str(d / "params.npz"), "--min-samples", "4096", "--seed", "3", "--out", str(d / "card.json")]
    assert op_verify.main(args(whole)) == 3
    base = card(whole)
    assert base["speedups"]["heg_kernel"]["used"], base["speedups"]
    with stopped(monkeypatch, 3):
        op_verify.main(args(cut))
    assert op_verify.main(args(cut)) == 3
    again = card(cut)
    assert len(again.pop("resumed_at")) == 1
    base.pop("resumed_at")
    same(base, again)


def test_killed_score_continues(tmp_path):
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    args = score_args(whole)
    env = dict(os.environ, QMBL_HEG_SAVE_EVERY_S="0")
    assert subprocess.call([sys.executable, str(ROOT / "op_verify.py"), *args], env=env) == 3
    args = score_args(cut)
    command = [sys.executable, str(ROOT / "op_verify.py"), *args]
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    path = resume.beside(cut / "card.json")
    while proc.poll() is None and not path.exists():
        time.sleep(0.05)
    time.sleep(1.0)
    assert proc.poll() is None, "finished before it could be stopped"
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    assert path.exists() and not (cut / "card.json").exists()
    assert subprocess.call(command, env=env) == 3
    a, b = card(whole), card(cut)
    assert a.pop("resumed_at") == [] and len(b.pop("resumed_at")) == 1
    same(a, b)
    assert not progress(cut)


def test_killed_pair_keeps_its_finished_half(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    env = dict(os.environ, QMBL_HEG_SAVE_EVERY_S="0")
    def pair_args(d):
        return [*fixture(d), "--dir", str(d / "pair"), "--seeds", "5", "6"]
    assert subprocess.call([sys.executable, str(ROOT / "run_pair.py"), *pair_args(a)], env=env) in (0, 1)
    d = b / "pair"
    command = [sys.executable, str(ROOT / "run_pair.py"), *pair_args(b)]
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    second = resume.beside(d / "second.json")
    while proc.poll() is None and not second.exists():
        time.sleep(0.05)
    time.sleep(1.0)
    assert proc.poll() is None and (d / "first.json").exists(), "not in the second half"
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    first_before = (d / "first.json").read_bytes()
    log_before = (d / "first.log").read_text()
    assert subprocess.call(command, env=env) in (0, 1)
    assert (d / "first.json").read_bytes() == first_before
    assert (d / "first.log").read_text() == log_before            # the finished half was not run again
    for label in ("first", "second"):
        one, two = (json.loads((x / "pair" / f"{label}.json").read_text()) for x in (a, b))
        assert one.pop("resumed_at") == []
        assert (len(two.pop("resumed_at")) == 1) == (label == "second")
        for k in TIMED | {"state_id", "state_spec"}:
            one.pop(k, None), two.pop(k, None)
        same(one, two)
    assert not list(d.glob("*.npz*"))
