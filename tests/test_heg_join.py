"""Interactions between the accelerated HEG scorer, crowded starts and the pair audit."""
from types import SimpleNamespace

import pytest

from op_verify import combine
from qrec_verify import continuum as CT, heg_crowding as HC
from test_heg_kernels import accelerated_cards


def test_compiled_crowding_failure_retries_the_state(monkeypatch):
    calls = []
    kernel = SimpleNamespace(logpsi=lambda x: (None, x + 1))

    def check(cell, ser, *, seed, log, fast=None):
        calls.append((seed, fast is not None))
        if fast is not None:
            assert fast(12) == 13
            return HC.unavailable("differs", log)
        return dict(verdict=HC.HIDDEN, detail="high density")

    monkeypatch.setattr(HC, "after_score", check)
    result = CT._crowded_starts(SimpleNamespace(n=12), {}, 7, print, kernel)
    assert calls == [(7, True), (7, False)]
    assert result["kernel_fallback"] == "differs"
    assert not HC.gate(result)["pass"]


@pytest.mark.parametrize("enabled,verdict", [(True, HC.CLEAR), (True, HC.BORDERLINE),
                                              (True, HC.NOT_RUN), (False, HC.NOT_RUN)])
def test_crowding_pair_audit(enabled, verdict):
    inst, (a, b) = accelerated_cards()
    for c in (a, b):
        c["research"]["heg_crowding"] = enabled
        c["heg_crowding"] = dict(verdict=verdict, detail="test")
        c["physics_gates"].append(HC.gate(c["heg_crowding"]))
    result = combine(inst, a, b)
    assert result["accelerated_pair"] and not result["verified"], result["problems"]
    old = b.pop("heg_crowding")
    assert not combine(inst, a, b)["accelerated_pair"]
    b["heg_crowding"] = dict(old, verdict=HC.HIDDEN)
    assert not combine(inst, a, b)["accelerated_pair"]
    b["heg_crowding"] = old
    b["physics_gates"].pop()
    assert not combine(inst, a, b)["accelerated_pair"]
