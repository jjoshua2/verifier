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
    ("a.m_b.0", np.array([1.2, 0.])), ("a.e_b.0", np.ones((2, 2))),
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
                                 "bad_check", "zero_rows", "nan_worst", "refresh_count", None])
def test_optional_accumulators_before_receipt(tmp_path, bad):
    keep, args = snapshot(tmp_path)
    keep.probe = SimpleNamespace(names=["band"])
    keep.check = SimpleNamespace(rows={"energy": 1})
    keep.refresh = True
    ck = keep.checkpoint
    head, data = ck._read()
    scalars = head["scalars"]
    scalars.update(band_count=2, band_reason=None, band_origin=1., refresh_attempted=2,
                   check_rows={"energy": 2}, check_worst={"energy": 0.}, check_spared={}, check_problem=None)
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
