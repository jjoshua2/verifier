"""Atoms, molecules, hydrogen and quantum dots in open space: a stopped and continued score is the unbroken one.

    python -m pytest tests/test_open_space_resume.py
"""
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
jax.config.update("jax_enable_x64", True)
import op_verify  # noqa: E402
from qrec_verify import atoms, external as EX, instance as I, molecule as MOL, resume  # noqa: E402
from qrec_verify.resume import CannotContinue, Checkpoint  # noqa: E402

STATE = """
import jax.numpy as jnp


def build(inst):
    q, dim = inst["params"], 2 if inst["model"] == "QDot2D" else 3
    if dim == 2:
        nuclei = jnp.zeros((1, 2))
    elif inst["model"] == "Atom":
        nuclei = jnp.zeros((1, 3))
    elif "geometry" in q:
        nuclei = jnp.array([a["r"] for a in q["geometry"]], float)
    else:
        nuclei = jnp.array([[0.0, 0.0, k * q["R"]] for k in range(inst["n_sites"])])

    def apply(p, x):                                 # a bosonic pair of electrons, or the first two of a pair of each spin
        r = x.reshape(-1, x.shape[1] // dim, dim)
        s = jnp.sqrt(jnp.sum((r[:, :, None] - nuclei) ** 2, -1) + (0.01 if dim == 2 else 0.0))
        return jnp.sum(jnp.log(jnp.sum(jnp.exp(-p["a"] * s ** (2 if dim == 2 else 1)), -1)), -1) + 0j
    return apply
"""
CASES = {"atom": "Atom/He_q0_s0_none", "core": "Atom/Be_q0_s0_none_ecepp", "molecule": "Molecule/HLi-R3.01392_q0_s0_none_ecepp"}


class Stop(Exception):
    pass


class Stopping(Checkpoint):
    left = 0

    def save(self, *args):
        super().save(*args)
        self.left -= 1
        if self.left == 0:
            raise Stop


def instance(kind):
    if kind in CASES:
        return I.load(CASES[kind])
    model = {"dot": "QDot2D", "hydrogen": "Hchain"}[kind]
    for path in sorted((I.INSTANCES / model).glob("*.json")):
        d = json.loads(path.read_text())
        if EX.continuous(d) and I.expected_dof(d) == 2:
            return d
    d = json.loads(next(p for p in sorted((I.INSTANCES / model).glob("*.json")) if EX.continuous(json.loads(p.read_text()))).read_text())
    d.update(n_sites=2, rows=[], instance_id="test/H2")
    d["params"].update(N_up=1, N_dn=1)
    return d


@pytest.fixture(autouse=True)
def every_save(monkeypatch):
    monkeypatch.setattr(resume, "SAVE_SHARE", 0)
    monkeypatch.setenv("QMBL_ISOLATE", "0")


def evaluator(inst):
    from qrec_verify import quantum_dot
    return quantum_dot.evaluate if inst["model"] == "QDot2D" else atoms.evaluate if I.in_space(inst) else MOL.evaluate


def once(tmp_path, monkeypatch, kind, second, checkpoint=None, shift=0.0, **settings):
    """The series of one small score, before any check of it."""
    inst, got, collect = instance(kind), {}, MOL.collect
    (tmp_path / "state.py").write_text(STATE)
    np.savez(tmp_path / "p.npz", a=0.9 + shift)
    st = EX.load_state(f"jax:{tmp_path / 'state.py'}:build", str(tmp_path / "p.npz"), inst)

    class Collected(Exception):
        pass

    def keep(*a, **k):
        got.update(collect(*a, **dict(k, n_burn=600)))
        raise Collected
    with monkeypatch.context() as m, pytest.raises(Collected):
        m.setattr(MOL, "collect", keep)
        evaluator(inst)(inst, st.model, st.variables, seed=7, second=second, min_samples=2 ** 16, log=lambda *_: None, checkpoint=checkpoint, **settings)
    return got


def stopping(path, saves):
    ck = Stopping(path, {"seed": 7})
    ck.left = saves
    return ck


def same(a, b):
    assert a.keys() == b.keys()
    for k in a.keys() - {"wall_s", "logpsi"}:
        np.testing.assert_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("kind", ["atom", "core", "molecule", "dot", "hydrogen"])
def test_continued_run_is_the_unbroken_run(tmp_path, monkeypatch, kind, second):
    args = tmp_path, monkeypatch, kind, second
    plain = once(*args)
    whole = once(*args, stopping(tmp_path / "whole.json", 0))
    for saves in (2, 4, 1, 3):                                       # 600 moves are six chunks of burn-in
        with pytest.raises(Stop):
            once(*args, stopping(tmp_path / "cut.json", saves))
    last = stopping(tmp_path / "cut.json", 0)
    cut = once(*args, last)
    same(plain, whole)                                               # saving changes nothing
    same(plain, cut)
    assert last.resumed_at == [dict(burn=200, blocks=0), dict(burn=600, blocks=0), dict(burn=600, blocks=1), dict(burn=600, blocks=4)]
    assert plain["stop"] == "budget" and plain["e_loc"].size >= 2 ** 16 and np.ptp(plain["e_loc"]) > 0


def test_the_check_of_a_continued_run_keeps_the_chunk_size(tmp_path, monkeypatch):
    """A run whose batches just fit in memory must also continue in it."""
    sizes, first = [], MOL.local_energy_fn

    def watched(*a, **k):
        f = first(*a, **k)

        def g(x):
            sizes.append(x.shape[0])
            return f(x)
        return g
    path = tmp_path / "s.json"
    monkeypatch.setattr(atoms, "local_energy_fn", watched)
    for saves in (8, 0):
        sizes.clear()
        with pytest.raises(Stop) if saves else contextlib.nullcontext():
            once(tmp_path, monkeypatch, "atom", False, stopping(path, saves), chunk=8)
        assert sizes and max(sizes) <= 8


@pytest.mark.parametrize("saves", [1, 8])
def test_another_state_is_refused(tmp_path, monkeypatch, saves):
    path = tmp_path / "s.json"
    with pytest.raises(Stop):
        once(tmp_path, monkeypatch, "atom", False, stopping(path, saves))
    before = resume.beside(path).read_bytes()
    with pytest.raises(CannotContinue, match="other amplitudes"):
        once(tmp_path, monkeypatch, "atom", False, stopping(path, 0), shift=1e-6)
    assert resume.beside(path).read_bytes() == before


def test_a_state_whose_phase_changed_is_refused(tmp_path, monkeypatch):
    """The state reads a second file that the command line does not name. A new phase leaves every |psi| as it was."""
    monkeypatch.setattr(sys.modules[__name__], "STATE", STATE.replace(
        "def build(inst):", f"import numpy as np\n\n\ndef build(inst):\n    turn = float(np.load({str(tmp_path / 'phase.npy')!r}))").replace(
        "-1)), -1) + 0j", "-1)), -1) + 1j * turn * x[:, 0]"))
    np.save(tmp_path / "phase.npy", 0.0)
    path = tmp_path / "s.json"
    with pytest.raises(Stop):
        once(tmp_path, monkeypatch, "atom", False, stopping(path, 8))
    before = resume.beside(path).read_bytes()
    np.save(tmp_path / "phase.npy", 0.3)
    with pytest.raises(CannotContinue, match="other local energies"):
        once(tmp_path, monkeypatch, "atom", False, stopping(path, 0))
    assert resume.beside(path).read_bytes() == before
    np.save(tmp_path / "phase.npy", 0.0)
    assert once(tmp_path, monkeypatch, "atom", False, stopping(path, 0))["stop"] == "budget"


@pytest.mark.parametrize("name,change", [
    ("prev", lambda a: a[:, :-1]), ("prev", lambda a: a[:-1]), ("prev", lambda a: a + 1.0), ("positions", lambda a: a[:-1]),
    ("positions", lambda a: a[:, :1]), ("positions", lambda a: np.concatenate([a, a[:, :1]], 1)), ("positions", lambda a: None),
    ("comp", lambda a: [np.zeros((256, 4, 6))] * 2),
    ("positions", lambda a: np.where(np.arange(a.size).reshape(a.shape) == 0, np.nan, a)), ("e_b", lambda a: [np.full_like(b, np.nan) for b in a]),
    ("l_b", lambda a: a[:-1])])
def test_saved_arrays_that_do_not_fit_are_refused(tmp_path, monkeypatch, name, change):
    """Files with a valid checksum but contents that no run writes: refused, and left as they were."""
    path, real = tmp_path / "s.json", Checkpoint.save
    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(Checkpoint, "save", lambda self, vs, s, arrays, r: real(self, vs, s, dict(arrays, **{name: change(arrays[name])}) if s["b"] == 2
                                                                         else arrays, r))
        once(tmp_path, monkeypatch, "atom", False, stopping(path, 8))
    before = resume.beside(path).read_bytes()
    with pytest.raises(CannotContinue):
        once(tmp_path, monkeypatch, "atom", False, stopping(path, 0))
    assert resume.beside(path).read_bytes() == before


def test_the_slices_of_hydrogen_are_checked(tmp_path, monkeypatch):
    """Hydrogen keeps slices of every block in place of single configurations: another number of them, or a missing block, is refused."""
    for change in (lambda a: [b[:, :1] for b in a], lambda a: a[:-1], lambda a: [b[:, :, :-1] for b in a]):
        path, real = tmp_path / "s.json", Checkpoint.save
        with monkeypatch.context() as m, pytest.raises(Stop):
            m.setattr(Checkpoint, "save", lambda self, vs, s, arrays, r: real(self, vs, s, dict(arrays, comp=change(arrays["comp"])), r))
            once(tmp_path, monkeypatch, "hydrogen", False, stopping(path, 8))
        with pytest.raises(CannotContinue):
            once(tmp_path, monkeypatch, "hydrogen", False, stopping(path, 0))
        resume.clear(path)


def test_saves_take_a_small_share_of_the_time(tmp_path, monkeypatch):
    """With a slow disk, a save waits until the run has gone on 20 times as long as the last one took."""
    monkeypatch.undo()
    clock, saves = [0.0], []
    monkeypatch.setattr(resume, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: clock[0])}))

    class Slow:
        failed = None

        def save(self, *_):
            saves.append(clock[0])
            clock[0] += 3
    w = resume.Walkers(Slow(), None, 4, 16, 100, 4)
    while clock[0] < 1000:
        clock[0] += 1
        w.save(None, None, None, {}, {}, None, "atoms")
    assert min(np.diff(saves)) >= 63 and len(saves) >= 15


def test_the_command_continues_a_killed_score(tmp_path, monkeypatch, capfd):
    """op_verify.py score: killed in the sampling, given again, the same card as without a stop. Another seed is refused."""
    inst = instance("core")
    (tmp_path / "state.py").write_text(STATE)
    np.savez(tmp_path / "p.npz", a=0.9)
    (tmp_path / "inst.json").write_text(json.dumps(inst))

    def args(out, seed=3):
        return ["score", "--instance-file", str(tmp_path / "inst.json"), "--state", f"jax:{tmp_path / 'state.py'}:build", "--params",
                str(tmp_path / "p.npz"), "--seed", str(seed), "--min-samples", "65536", "--out", str(tmp_path / out)]
    op_verify.main(args("whole.json"))
    save, left = Checkpoint.save, [45]                               # 40 chunks of burn-in, then blocks

    def dying(self, *a):
        save(self, *a)
        left[0] -= 1
        if left[0] == 0:
            self._lock.close()
            raise Stop
    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(Checkpoint, "save", dying)
        op_verify.main(args("cut.json"))
    assert not (tmp_path / "cut.json").exists() and resume.beside(tmp_path / "cut.json").exists()
    assert op_verify.main(args("cut.json", seed=4)) == resume.CANNOT_CONTINUE
    op_verify.main(args("cut.json"))
    a, b = (json.loads((tmp_path / f).read_text()) for f in ("whole.json", "cut.json"))
    assert a.pop("resumed_at") == [] and b.pop("resumed_at") == [dict(burn=4000, blocks=5)]
    assert a["energy_total"] is not None and a.keys() == b.keys()
    for k in a.keys() - {"wall_s"}:
        assert a[k] == b[k], k
    assert not [p for p in tmp_path.iterdir() if "progress" in p.name or p.name.endswith((".tmp", ".lock"))]
    card = dict(b, resumed_at=[dict(burn=4000, blocks=5)])
    assert op_verify.R.valid_stops(inst, card)
    assert not op_verify.R.valid_stops(inst, dict(card, resumed_at=[dict(burn=300, blocks=5)]))


@pytest.mark.skipif(os.environ.get("QMBL_FULL_PAIR") != "1", reason="set QMBL_FULL_PAIR=1 for two full-budget pairs")
def test_a_killed_pair_is_the_unbroken_pair(tmp_path):
    """run_pair.py on helium, killed once in each of its two scores and given again."""
    (tmp_path / "state.py").write_text(STATE)
    np.savez(tmp_path / "p.npz", a=0.9)

    def command(folder):
        return [sys.executable, str(ROOT / "run_pair.py"), "--instance-file", str(I.INSTANCES / "Atom/He_q0_s0_none.json"), "--state",
                f"jax:{tmp_path / 'state.py'}:build", "--params", str(tmp_path / "p.npz"), "--seeds", "5", "6", "--dir", str(tmp_path / folder)]
    whole = subprocess.call(command("whole"))
    for label in ("first", "second"):
        proc, card = subprocess.Popen(command("cut"), start_new_session=True), tmp_path / "cut" / f"{label}.json"
        while proc.poll() is None and not (resume.beside(card).exists() and Path(tmp_path / "cut" / f"{label}.progress").exists()):
            time.sleep(0.05)
        time.sleep(1.0)
        assert proc.poll() is None and not card.exists(), "finished before it could be stopped"
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert subprocess.call(command("cut")) == whole
    for label in ("first", "second"):
        one, two = (json.loads((tmp_path / f / f"{label}.json").read_text()) for f in ("whole", "cut"))
        assert one.pop("resumed_at") == [] and len(two.pop("resumed_at")) == 1
        assert one["energy_total"] is not None and one.keys() == two.keys()
        assert [k for k in one if one[k] != two[k] and "wall" not in k and k != "research"] == []
