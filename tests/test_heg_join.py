"""Interactions between the accelerated HEG scorer, crowded starts and the pair audit."""
from types import SimpleNamespace

import pytest

from op_verify import combine
from qrec_verify import continuum as CT, heg_crowding as HC
from research_cards import evidence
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
        evidence(inst, c, "heg_crowding", verdict)
    result = combine(inst, a, b)
    assert result["accelerated_pair"] and not result["verified"], result["problems"]
    old = b.pop("heg_crowding")
    assert not combine(inst, a, b)["accelerated_pair"]
    b["heg_crowding"] = dict(old, verdict=HC.HIDDEN)
    assert not combine(inst, a, b)["accelerated_pair"]
    b["heg_crowding"] = old
    assert b["physics_gates"].pop()["name"] == "crowded_starts"
    assert not combine(inst, a, b)["accelerated_pair"]


def test_no_heg_crowding_disqualifies_non_accelerated_pair():
    """Skipping crowded starts on request must not produce a verified or claim_ready pair."""
    from research_cards import card
    inst = {"instance_id": "HEG3D/sc_14_0_14_rs1", "model": "HEG3D", "lattice": "sc",
            "boundary": "P", "n_sites": 14, "params": {"N_up": 14, "N_dn": 0, "rs": 1.0}, "rows": []}
    base = dict(energy_per_site=-0.5, sigma_per_site=1e-4, status="pass", qualified=True, state_hash="s")
    a = card(inst, dict(base, seed=1, variant="first"))
    b = card(inst, dict(base, seed=2, variant="second"))
    ok = combine(inst, a, b)
    assert ok["verified"] and ok["claim_ready"], ok["problems"]
    for c in (a, b):
        c["research"]["heg_crowding"] = False
        evidence(inst, c, "heg_crowding", HC.NOT_RUN)
    skipped = combine(inst, a, b)
    assert not skipped["verified"] and not skipped["claim_ready"] and not skipped["new_record"]
    assert any("crowded-start check was skipped" in p for p in skipped["problems"]), skipped["problems"]
