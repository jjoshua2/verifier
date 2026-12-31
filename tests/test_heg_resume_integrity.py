"""HEG saves must be consistent before a resume receipt is written."""
from types import SimpleNamespace

import numpy as np
import pytest

from qrec_verify import continuum as C, resume
from test_heg_kernels import instance
from test_heg_restart_route import snapshot


@pytest.mark.parametrize("field,bad", [
    ("refresh_attempted", None), ("refresh_attempted", -1), ("refresh_attempted", float("nan")),
    ("refresh_attempted", 1), ("refresh_accepted", True), ("refresh_accepted", 1),
    ("refresh_accepted", -1), ("completed", 4.0), ("rep_n", 4.0),
    ("done", 0), ("a.m_b.0", np.array([1.2, 0.])), ("a.e_b.0", np.ones((2, 2))),
    ("a.tl_b.0", np.ones((2, 2))), ("a.tg_b.0", np.ones((2, 2))),
    ("resumed_at", "oops"), ("resumed_at", [{"burn": 150, "blocks": 0}]),
    ("resumed_at", [{"burn": 50, "blocks": 1}]),
    ("resumed_at", [{"burn": 100, "blocks": 1}, {"burn": 100, "blocks": 0}]),
])
def test_unchanged_on_bad_restore(tmp_path, field, bad):
    keep, args = snapshot(tmp_path)
    keep.energies = lambda x: (np.zeros(len(x)),) * 3
    ck = keep.checkpoint
    head, data = ck._read()
    if field == "resumed_at":
        head[field] = bad
    elif field.startswith("a."):
        data[field] = bad
    elif bad is None:
        del head["scalars"][field]
    else:
        head["scalars"][field] = bad
    ck._write(head, data)
    before = ck.path.read_bytes()
    with pytest.raises(resume.CannotContinue):
        keep.load(*args)
    assert ck.path.read_bytes() == before and not ck.resumed_at


def test_burn_endpoint_and_phase(tmp_path):
    # A pure phase changes kinetic energy while the acceptance probabilities stay fixed.
    class Wave:
        def apply(self, phase, x):
            return 1j * phase * x[:, 0]

    def run(phase, out=None):
        cell = C.cell_from_instance(instance("HEG2D", 2, 1, 10))
        return C.collect(Wave(), phase, cell, seed=15, n_chains=4, n_burn=50, thin=0,
                         block=32, min_samples=128, max_seconds=300, chunk=4, method="revrev",
                         checkpoint=out, log=lambda *args: None)

    out = tmp_path / "score.json"
    ck = resume.Checkpoint(out, {"seed": 15})
    direct = run(0., ck)
    # No proposals after burn, so the first quarter cannot report a move.
    np.testing.assert_array_equal(direct["acc"], 0.)
    before = ck.path.read_bytes()
    with pytest.raises(resume.CannotContinue, match="energ"):
        run(1., resume.Checkpoint(out, {"seed": 15}))
    assert ck.path.read_bytes() == before
    again = run(0., resume.Checkpoint(out, {"seed": 15}))
    for key in ("acc", "e_loc", "t_lap", "t_grad", "gate_samples"):
        np.testing.assert_array_equal(again[key], direct[key])


@pytest.mark.parametrize("bad", ["missing_check", "missing_probe", "wrong_count", "bad_total",
                                 "bad_check", "zero_rows", "nan_worst", "refresh_count", "missing_share", "bad_share", None])
def test_optional_accumulators_before_receipt(tmp_path, bad):
    keep, args = snapshot(tmp_path)
    keep.probe = SimpleNamespace(names=["band"])
    base = dict(log_abs=2, phase=2, energy=2, t_lap=2, t_grad=2)
    keep.check = SimpleNamespace(rows=base)
    counts = dict.fromkeys(base, 6) | {"scored_log_abs": 4}
    keep.refresh = True
    ck = keep.checkpoint
    head, data = ck._read()
    scalars = head["scalars"]
    scalars.update(band_count=2, band_reason=None, band_origin=1., refresh_attempted=2,
                   check_rows=counts, check_worst=dict.fromkeys(counts, 0.), check_share=dict.fromkeys(counts, 0.),
                   check_spared={}, check_problem=None)
    data["a.band_total"] = np.ones((2, 4))
    if bad == "missing_check":
        del scalars["check_worst"]
    elif bad == "missing_probe":
        del scalars["band_origin"]
    elif bad == "wrong_count":
        scalars["band_count"] = 4
    elif bad == "bad_total":
        data["a.band_total"][0, 0] = np.inf
    elif bad == "bad_check":
        scalars["check_problem"] = "failed"
    elif bad == "zero_rows":
        scalars["check_rows"]["energy"] = 0
    elif bad == "nan_worst":
        scalars["check_worst"]["energy"] = np.nan
    elif bad == "missing_share":
        del scalars["check_share"]["scored_log_abs"]
    elif bad == "bad_share":
        scalars["check_share"]["energy"] = 1.01
    elif bad == "refresh_count":
        scalars["refresh_attempted"] = 4
    ck._write(head, data)
    if bad is None:
        keep.load(*args)
        assert ck.resumed_at == [dict(burn=100, blocks=1)]
        return
    before = ck.path.read_bytes()
    with pytest.raises(resume.CannotContinue):
        keep.load(*args)
    assert ck.path.read_bytes() == before and not ck.resumed_at


def test_early_disabled_probe_restarts(tmp_path, monkeypatch):
    from qrec_verify.heg_bands import BandProbe

    class Wave:
        def apply(self, phase, x):
            return 1j * phase * x[:, 0]

    def broken(rows):
        raise ValueError("feature failure")

    cell = C.cell_from_instance(instance("HEG2D", 2, 1, 10))
    out = tmp_path / "score.json"

    def run(probe):
        return C.collect(Wave(), 0., cell, seed=15, n_chains=4, n_burn=50, thin=0,
                         block=32, min_samples=128, max_seconds=300, chunk=4, method="revrev",
                         checkpoint=resume.Checkpoint(out, {"seed": 15}), band_probe=probe,
                         log=lambda *args: None)

    first = BandProbe(cell)
    monkeypatch.setattr(first, "features", broken)
    direct = run(first)
    assert first.report() == {"unavailable": "ValueError"}
    assert first.total is first.energy_origin is None and first.count == 0
    restarted = BandProbe(cell)
    again = run(restarted)
    assert restarted.report() == first.report()
    for key in ("acc", "e_loc", "t_lap", "t_grad", "gate_samples"):
        np.testing.assert_array_equal(again[key], direct[key])


@pytest.mark.parametrize("bad", [None, "nan", "shape", "missing_origin", "active", "empty"])
def test_initialized_disabled_probe(tmp_path, bad):
    # A previous writer could initialize the origin and totals, fail inside
    # features and disable the diagnostic before counting a single draw.
    keep, args = snapshot(tmp_path)
    keep.probe = SimpleNamespace(names=["band"])
    ck = keep.checkpoint
    head, data = ck._read()
    reason = {"active": None, "empty": ""}.get(bad, "ValueError")
    head["scalars"].update(band_reason=reason, band_count=0,
                           band_origin=None if bad == "missing_origin" else 1.)
    data["a.band_total"] = np.zeros((2, 3 if bad == "shape" else 4))
    if bad == "nan":
        data["a.band_total"][0, 0] = np.nan
    ck._write(head, data)
    if bad is None:
        assert keep.load(*args)[1]["band_reason"] == "ValueError"
        return
    before = ck.path.read_bytes()
    with pytest.raises(resume.CannotContinue):
        keep.load(*args)
    assert ck.path.read_bytes() == before and not ck.resumed_at
