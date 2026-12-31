"""A rejected kernel must never replace progress from its ordinary fallback."""
import numpy as np
import pytest

import test_heg_kernels as T
from qrec_verify import continuum as C, heg_kernels as HK, heg_resume, research, resume


@pytest.mark.parametrize("model", ["HEG2D", "J1J2"])
@pytest.mark.parametrize("blocks", [None, "1", 0.5, True, [], -1, 3])
def test_bad_stop_counts_are_refused(model, blocks):
    inst = T.instance(model, 7, 7, 10) if model == "HEG2D" else dict(model=model, n_sites=16)
    assert not research.valid_stops(inst, dict(n_burn=2000, n_steps=1,
                                               resumed_at=[dict(burn=2000, blocks=blocks)]))


class Stop(Exception):
    pass


@T.needs_kernel
def test_kill_after_kernel_rejection(tmp_path, monkeypatch):
    inst, state = T.state("pair2d-one-stage", tmp_path)
    out = tmp_path / "score.json"
    opts = dict(T.SHORT, n_chains=16, min_samples=256, crowding=False, seed=1, log=lambda *_: None)
    calls = []

    def automatic(*args):
        calls.append("kernel")
        return T.Wrong(HK.select(inst, state.variables), "late"), None

    monkeypatch.setattr(HK, "automatic", automatic)
    save = heg_resume.GasCheckpoint.save
    checkpoint = resume.Checkpoint(out, {"seed": 1})
    rejected_times = []

    def interrupt(self, x, la, key, scalars, *args):
        save(self, x, la, key, scalars, *args)
        if self.route == "ordinary" and scalars["b"] == 1:
            raise Stop
        if self.route != "ordinary":
            rejected_times.append(scalars["wall"])

    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(heg_resume, "SAVE_EVERY_S", 0.)
        m.setattr(heg_resume.GasCheckpoint, "save", interrupt)
        C.evaluate(inst, state.model, state.variables, kernel="auto", checkpoint=checkpoint, **opts)
    head, _ = checkpoint._read()
    saved = head["scalars"]
    assert (saved["route"], saved["b"]) == ("ordinary", 1)
    again = resume.Checkpoint(out, {"seed": 1})
    card = C.evaluate(inst, state.model, state.variables, kernel="auto", checkpoint=again, **opts)
    assert calls == ["kernel"]
    assert again.resumed_at == [dict(burn=saved["done"], blocks=1)]
    assert rejected_times and saved["wall"] >= max(rejected_times)
    assert "seen after" in card["speedups"]["heg_kernel"]["why_not"]
    assert not card["speedups"]["heg_kernel"]["used"]
    assert card["wall_s"] >= saved["wall"]
    T.same_run(card, C.evaluate(inst, state.model, state.variables, **opts))


def snapshot(tmp_path):
    # A physically consistent minimal block. Mutations below use a fresh checksum so they
    # exercise the protocol checks as well as the outer file checksum.
    import jax
    checkpoint = resume.Checkpoint(tmp_path / "card.json", {"seed": 1})
    keep = heg_resume.GasCheckpoint(checkpoint, lambda x: x[:, 0], "ordinary", 2, 2, 2, 1, 3, 4, lambda _: 100)
    x = np.arange(6, dtype=float).reshape(2, 3)
    args = x, x[:, 0], jax.random.PRNGKey(1)
    arr = {key: [np.zeros((2, 2))] for key in ("e_b", "tl_b", "tg_b", "l_b")}
    arr["l_b"][0][:, -1] = x[:, 0]
    arr.update(m_b=[np.ones(2), np.ones(2)], comp=x[:, None], prev=x,
               rep_x=np.tile(x, (2, 1)), rep_l=np.tile(x[:, 0], 2))
    keep.save(*args, dict(step=.1, done=100, b=1, burned=True, completed=4, wall=8., rep_n=4,
                          rep_worst=0., refresh_attempted=0, refresh_accepted=0),
              arr, np.random.default_rng(1), print)
    return keep, args


@pytest.mark.parametrize("field,bad", [("done", 50), ("done", 101), ("done", 150), ("route", "kernel other"),
                                       ("derivatives", ["forward over reverse"]), ("a.l_b.0", np.zeros((2, 2))),
                                       ("rep_n", 2), ("completed", 3), ("rep_worst", 1.),
                                       ("a.rep_x", np.zeros((2, 3))), ("a.prev", np.ones((2, 3))),
                                       ("a.e_b.0", np.full((2, 2), np.nan))])
def test_invalid_save_is_unchanged(tmp_path, field, bad):
    keep, args = snapshot(tmp_path)
    ck = keep.checkpoint
    head, data = ck._read()
    (data if field.startswith("a.") else head["scalars"])[field] = bad
    ck._write(head, data)
    before = ck.path.read_bytes()
    with pytest.raises(resume.CannotContinue):
        keep.load(*args)
    assert ck.path.read_bytes() == before and not ck.resumed_at


def test_stop_at_last_block_is_valid_only_for_gas(tmp_path):
    keep, args = snapshot(tmp_path)
    assert keep.load(*args)[1]["b"] == 1
    inst = T.instance("HEG2D", 7, 7, 10)
    card = dict(n_steps=C.HEG["block"], n_burn=100, resumed_at=keep.checkpoint.resumed_at)
    assert research.valid_stops(inst, card)
    spin = dict(model="J1J2", n_sites=16)
    assert not research.valid_stops(spin, dict(card, n_steps=research.SC.settings(spin)["block"]))


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("initial", [False, True])
def test_residual_option_is_bound_before_loading(tmp_path, monkeypatch, capsys, plain, initial):
    import op_verify
    from test_heg_resume import score_args
    args = score_args(tmp_path, *(["--plain"] if plain else []))
    options = [[], ["--heg-residuals"]]
    # Save a checksummed identity from the CLI. Stop before state loading in both directions.
    path = resume.beside(tmp_path / "card.json")
    original = resume.Checkpoint.check

    def checked(self):
        if not path.exists():
            self._write(dict(format=resume.FORMAT, identity=self.identity), {})
            raise Stop
        original(self)
        pytest.fail("the command accepted a change to the residual probe")

    monkeypatch.setattr(resume.Checkpoint, "check", checked)
    with pytest.raises(Stop):
        op_verify.main(args + options[initial])
    before = path.read_bytes()
    assert op_verify.main(args + options[not initial]) == resume.CANNOT_CONTINUE
    assert "heg_residuals" in capsys.readouterr().err
    assert path.read_bytes() == before
