"""A successful gas card must describe work the two samplers could have done."""
import copy
import pytest

from op_verify import combine
from qrec_verify import continuum as C, research as R, score as SC
from research_cards import card, describe_gas


def pair(n=21, refresh=False):
    inst = dict(instance_id="gas-fixture", model="HEG2D", lattice="square", boundary="P", n_sites=n,
                params={"N_up": n, "N_dn": 0, "rs": 5}, rows=[])
    cards = [card(inst, dict(seed=i, variant=v, energy_per_site=-.1, sigma_per_site=.001,
                             qualified=True, state_hash="fixture", status="pass"))
             for i, v in enumerate(("first", "second"))]
    for c in cards:
        if refresh:
            c["research"]["refresh"] = True
            attempts = c["n_chains"] * (c["n_burn"] // 50 - 1)
            c["burnin_refresh"] = dict(attempted=attempts, accepted=attempts // 3)
            describe_gas(c)
    assert combine(inst, *cards)["verified"]
    return inst, cards


@pytest.mark.parametrize("which", [0, 1])
def test_protocol_evidence(which):
    inst, cards = pair()
    a, b = cards[which], cards[1 - which]
    for edit in (dict(thin=1), dict(thin=float(a["thin"])), dict(sampler="other"),
                 dict(burn_cap_reached=True), dict(minimum_burn=0), dict(step_bohr=1e18),
                 dict(stop="target"), dict(n_burn=a["n_burn"] + 1), dict(burnin_refresh={}),
                 dict(resumed_at=[dict(burn=1, blocks=0)]),
                 dict(n_burn=10*a["minimum_burn"] + 50, burn_cap_reached=True),
                 dict(n_steps=513, n_samples=513*128),
                 dict(n_steps=544, n_samples=544*128, repeat_check=dict(a["repeat_check"], n=SC.repeat_rows(17)))):
        assert not combine(inst, dict(a, **edit), b)["verified"], edit
    for key in ("thin", "minimum_burn", "burn_cap_reached", "repeat_check", "sampler"):
        assert not combine(inst, {k: v for k, v in a.items() if k != key}, b)["verified"], key
    for edit in (dict(n=0), dict(tol=1.), dict(max_diff=None), dict(max_diff=1e-9), dict(max_diff=1.)):
        assert not combine(inst, dict(a, repeat_check=dict(a["repeat_check"], **edit)), b)["verified"]
    bad = copy.deepcopy(a)
    bad["physics_gates"].append(next(g for g in bad["physics_gates"] if g["name"] == "repeat"))
    assert not combine(inst, bad, b)["verified"]


def test_rounding_and_refresh():
    inst, (a, b) = pair(114, refresh=True)
    assert a["n_burn"] == 2300 and a["minimum_burn"] == 2280
    assert combine(inst, dict(a, resumed_at=[dict(burn=50, blocks=0), dict(burn=2300, blocks=16)]), b)["verified"]
    record = b["burnin_refresh"]
    for edit in (dict(accepted=True), dict(accepted=-1), dict(accepted=record["attempted"]+1),
                 dict(attempted=record["attempted"]-1)):
        assert not combine(inst, a, dict(b, burnin_refresh=dict(record, **edit)))["verified"]
    assert not combine(inst, a, {k: v for k, v in b.items() if k != "burnin_refresh"})["verified"]
    # A non-multiple budget finishes the last whole block. Larger budgets are still allowed.
    steps = a["n_steps"] + C.HEG["block"]
    for c in (a, b):
        c.update(n_steps=steps, n_samples=steps*c["n_chains"], budget_samples=c["budget_samples"]+1)
        c["repeat_check"]["n"] = SC.repeat_rows(steps // C.HEG["block"])
    assert combine(inst, a, b)["verified"]


def test_repeat_count_matches_collector(monkeypatch):
    for new, keep in ((8, 64), (7, 32), (9, 4)):
        monkeypatch.setattr(SC, "REPEAT_CHECK", dict(n_block=new, keep=keep))
        for count in range(100):
            assert SC.repeat_rows(count) == sum(new + min(i * new, keep) for i in range(count))


@pytest.mark.parametrize("upstream", [True, False])
def test_plain_research_gates_do_not_leak_into_upstream_plan(tmp_path, monkeypatch, upstream):
    import json
    import run_pair

    inst, _ = pair()
    f, state, out = tmp_path / "i.json", tmp_path / "state.py", tmp_path / "pair"
    f.write_text(json.dumps(inst))
    state.write_text("# planning only")
    (tmp_path / "requirements.txt").write_text("")
    monkeypatch.setattr(run_pair.subprocess, "check_output", lambda *a, **kw: "b" * 40)

    def stop_at_score(cmd, **kwargs):
        assert ("--plain" in cmd) == (not upstream)
        return 1

    monkeypatch.setattr(run_pair.subprocess, "call", stop_at_score)
    args = ["--plain", "--instance-file", str(f), "--state", f"jax:{state}:build",
            "--seeds", "13", "24", "--dir", str(out)]
    assert run_pair.main(args, scorer=tmp_path, upstream=upstream) == 1
    meta = json.loads((out / "plan.json").read_text())["provenance"]
    if upstream:
        assert meta["verifier_commit"] == "b" * 40
        assert not {"heg_crowding", "heg_spin_order", "heg_spin_swaps"}.intersection(meta)
    else:
        assert meta["heg_crowding"] is meta["heg_spin_order"] is True and meta["heg_spin_swaps"] is False
