"""Run with python -m pytest tests/test_research.py."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

import op_verify as OV
from qrec_verify import compare, research as R, stats
from research_cards import card

HUB = dict(instance_id="test/hub", model="Hubbard", n_sites=9, lattice="square",
           boundary="P", params={"Nf": 1, "U": 4}, rows=[])


def pair():
    return [card(HUB, dict(seed=i, variant=variant, energy_per_site=-0.75, sigma_per_site=0.01,
                           qualified=True, state_hash="h", status="pass"))
            for i, variant in enumerate(("first", "second"))]


def strict(text):
    return json.loads(text, parse_constant=lambda token: pytest.fail(f"invalid JSON number {token}"))


def test_undefined_diagnostics_are_preserved():
    a, b = pair()
    a["values"] = stats.tails(np.arange(512, dtype=float).reshape(4, -1))
    a["nested"] = ({"a/b~": np.array([np.inf, 1., -np.inf])}, np.bool_(False))
    saved = strict(R.SC.to_json(a))
    assert saved["values"]["alpha_0p1pct"] is None
    assert saved["nested"] == [{"a/b~": [None, 1., None]}, False]
    assert saved["nonfinite_fields"] == {"/values/alpha_0p1pct": "nan",
                                          "/nested/0/a~1b~0/0": "inf",
                                          "/nested/0/a~1b~0/2": "-inf"}
    assert np.isnan(a["values"]["alpha_0p1pct"])
    assert strict(R.SC.to_json(b)) == b
    assert OV.combine(HUB, saved, b)["verified"]


@pytest.mark.parametrize("field", ["energy_total", "sigma_total", "energy_per_site", "sigma_per_site"])
def test_nonfinite_estimates_fail_before_and_after_serializing(field):
    a, b = pair()
    b[field] = np.inf
    assert not OV.combine(HUB, a, b)["verified"]
    assert not OV.combine(HUB, a, strict(R.SC.to_json(b)))["verified"]
    R.stamp(HUB, b, b["research"])
    assert b["status"] == "fail" and not b["qualified"]
    assert not b["beats_project_bar"] and not b["beats_qmbl_bar"]


def test_combined_overflow_refused():
    a, b = pair()
    for c in (a, b):
        c["energy_per_site"] = 1e308
    result = strict(R.SC.to_json(OV.combine(HUB, a, b)))
    assert not result["verified"] and result["problems"]
    assert result["energy_per_site"] is None


def test_zero_error_disagreement_is_strict_json():
    a, b = pair()
    a["sigma_per_site"] = b["sigma_per_site"] = 0.
    b["energy_per_site"] += .01
    result = strict(R.SC.to_json(OV.combine(HUB, a, b)))
    assert not result["verified"] and result["agreement_sigmas"] is None
    assert result["nonfinite_fields"]["/agreement_sigmas"] == "inf"


def test_report_heavy_tails_without_overriding_the_gate():
    a, b = pair()
    a.update(values={"alpha": 1.99}, status="warn")
    b.update(values={"alpha": 2.0})
    out = OV.combine(HUB, a, b)
    assert out["verified"] and out["unreliable_sigma_seeds"] == [a["seed"]]
    b["gates"].append({"name": "tails", "status": "warn", "detail": "sigma unreliable"})
    assert R.unreliable_sigma(b)


@pytest.mark.parametrize("patch", [
    {"n_burn": 1}, {"n_chains": 4}, {"n_steps": 9}, {"full_budget": False}, {"evidence": "screen"},
    {"state_hash": None}, {"state_hash": ""}, {"state_hash": "other"}, {"seed": 0},
    {"seed": 2**32}, {"seed": None}, {"seed": -1}, {"instance_id": "other"},
    {"verifier": "old"}, {"n_samples": 8192}, {"budget_samples": 8192},
    {"n_samples": 8192, "budget_samples": 8192}, {"stop": "time"}, {"status": "fail"},
    {"qualified": "false"}, {"status": None}, {"sigma_per_site": -0.1}, {"sigma_per_site": 0},
    {"energy_per_site": np.nan}, {"sigma_per_site": float("inf")}, {"energy_per_site": None},
    {"physics_gates": [{"pass": False}]}, {"kernel_checks": [{"pass": False}]},
    {"gates": [{"status": "fail"}]}, {"repeat_check": {"pass": False}},
    {"research": None}, {"kind": "mps", "deterministic": True},
])
def test_invalid_pairs_never_verify(patch):
    a, b = pair()
    assert OV.combine(HUB, a, b)["verified"]
    b.update(patch)
    c = OV.combine(HUB, a, b)
    assert c["problems"] and not any(c.get(k) for k in
            ("verified", "new_record", "claim_ready", "first_state_candidate"))


@pytest.mark.parametrize("variant", ["first", "second"])
def test_repeated_sampler_cannot_make_a_research_claim(variant):
    a, b = pair()
    assert OV.combine(HUB, b, a)["verified"]
    # Preserve legitimate chain counts, budgets and distinct seeds.
    a = deepcopy(a if variant == "first" else b)
    b = dict(a, seed=41)
    out = OV.combine(HUB, a, b)
    assert any("one first and one second" in msg for msg in out["problems"])
    assert not out["verified"] and not out["claim_ready"] and not out["first_state_candidate"]


@pytest.mark.parametrize("marker", [{"evaluator": "C++ kernel for log|psi|"},
                                   {"compression_kernel": {}}, {"kernel_check": {"samples": 32}}])
def test_accelerated_heg_metadata_is_not_a_standard_pair(marker):
    inst = dict(HUB, model="HEG2D", n_sites=21, lattice="square", params={"N_up": 21, "N_dn": 0, "rs": 40})
    a, b = [card(inst, dict(seed=i, variant=v, energy_per_site=-.0245, sigma_per_site=1e-6,
                           qualified=True, state_hash="h", status="pass"))
            for i, v in enumerate(("first", "second"))]
    assert OV.combine(inst, a, b)["verified"]
    a.update(marker)
    out = OV.combine(inst, a, b)
    assert not out["verified"] and any("accelerated HEG" in msg for msg in out["problems"])


def test_instance_content_and_matching_short_cards():
    a, b = pair()
    altered = dict(HUB, params=dict(HUB["params"], U=8))
    assert not OV.combine(altered, a, b)["verified"]
    for c in a, b:
        c.update(n_samples=8192, budget_samples=8192)
    assert not OV.combine(HUB, a, b)["verified"]


@pytest.mark.parametrize("key", ["verifier_commit", "verifier_sha256", "dependencies", "state_file_sha256",
                                 "checkpoint_sha256", "refresh"])
def test_mixed_provenance(key):
    a, b = pair()
    b["research"][key] = "other"
    assert not OV.combine(HUB, a, b)["verified"]


def test_budget_by_model():
    for model, n in (("Hubbard", 131072), ("tJ", 131072), ("J1J2", 65536), ("TFIsing", 65536),
                     ("HEG3D", 65536), ("HEG2D", 65536), ("Hchain", 2**20)):
        assert R.budget(dict(HUB, model=model)) == n


def test_short_spin_burn_is_only_a_screen():
    inst = dict(HUB, model="J1J2", n_sites=16, params={"J2": 0.5})
    cards = [card(inst, dict(seed=i, variant=variant, energy_per_site=-0.5, sigma_per_site=0.01,
                             qualified=True, state_hash="h", status="pass"))
             for i, variant in enumerate(("first", "second"))]
    assert OV.combine(inst, *cards)["verified"]
    for c in cards:
        c.update(n_burn=256)
        R.stamp(inst, c, c["research"])
        assert c["evidence"] == "screen"
    assert not OV.combine(inst, *cards)["verified"]


def test_cli_writes_refusal_for_incomplete_pair(tmp_path):
    a, b = pair()
    del a["energy_per_site"]
    paths = [tmp_path / f"{i}.json" for i in range(4)]
    for item, path in zip((HUB, a, b), paths):
        path.write_text(json.dumps(item))
    i, x, y, out = map(str, paths)
    assert OV.main(["combine", "--instance-file", i, x, y, "--out", out]) == 1
    assert json.loads(paths[-1].read_text())["verified"] is False


def test_zero_mean_even_at_constant_energy():
    x = np.ones((32, 16))
    for c, expected in ((x, "warn"), (x*0, "pass")):
        d = stats.diagnose(x, zero_mean=c)
        assert next(g.status for g in d.gates if g.name == "zero_mean") == expected
    with pytest.raises(ValueError):
        stats.diagnose(x, zero_mean=x[:16])


def test_wrapped_phase_and_bad_fast_evaluator():
    ref = dict(logpsi=np.array([-1+1j*np.pi, 1+0j]), kinetic=np.array([2., 4.]))
    alt = deepcopy(ref)
    alt["logpsi"][0] -= 2j*np.pi
    check = lambda: compare.compare(ref, alt, atol=1e-8, rtol=1e-8)
    assert check()["pass"]
    alt["kinetic"][1] += 1e-3
    assert not check()["pass"] and check()["checks"]["kinetic"]["index"] == 1
    alt["kinetic"][1] = np.nan
    with pytest.raises(ValueError):
        check()
    alt["kinetic"] = np.ones((2, 1))
    with pytest.raises(ValueError):
        check()


def test_fp32_replayed_in_double_precision(tmp_path):
    import jax
    import jax.numpy as jnp
    x = np.array([[1, -1, 1, -1], [1, 1, -1, -1]])
    path = tmp_path / "fp32.npz"
    np.savez(path, x=x, logpsi=(x[:, 1] / 7).astype("float32"))
    state = SimpleNamespace(model=SimpleNamespace(apply=lambda v, y: y[:, 1].astype(jnp.float64)/7),
                            variables={})
    with jax.enable_x64():
        inst = dict(HUB, model="J1J2", n_sites=4)
        r = compare.replay(inst, state, path, atol=1e-7, rtol=0)
        assert r["pass"] and r["reference_dtypes"]["logpsi"] == "float64"
        assert not compare.replay(inst, state, path, atol=1e-10, rtol=0)["pass"]


def test_mps_complex_local_energy(tmp_path):
    # |up,down> + i |down,up> on a dimer has two imaginary local energies of opposite sign.
    from test_mps import MPS, write_mps, fake_inst
    inst = fake_inst("J1J2", 2, 2, "O", J1=1.0, J2=0.0)
    a = np.eye(2, dtype=complex).reshape(1, 2, 2)
    b = np.array([[0, 1], [1j, 0]], complex).reshape(2, 2, 1)
    path = str(tmp_path / "dimer.h5")
    write_mps(path, [a, b, a, b], list(range(4)), "spin-half")
    c = MPS.evaluate(inst, path, seed=7, n_samples=2048, log=lambda *args: None)
    assert c["sampling"]["imag_max"] > 1
    assert c["qualified"], c["gates"]
    assert c["cost"]["charges"] == ["Sz"]


@pytest.mark.parametrize("ulps,ok", [(0, True), (5, True), (16, True), (17, False), (10000, False)])
def test_exact_diagonalization_roundoff(ulps, ok):
    import math
    # Actual reference row from PR 67. Both samplers returned 5 ulps less.
    ref = -17.018164470280535
    inst = dict(instance_id="TFIsing/chain_8_P_2", model="TFIsing", lattice="chain", n_sites=8,
                params={"h": 2.0}, boundary="P", rows=[dict(energy=ref, method="ED", bound_type="exact")])
    e = (ref - ulps * math.ulp(ref)) / 8
    def measure(i, sigma=0.0):
        return card(inst, dict(seed=i, variant="second" if i else "first", state_hash="h",
                               qualified=True, status="pass", energy_per_site=e, sigma_per_site=sigma))
    result = OV.combine(inst, measure(0), measure(1))
    assert result["verified"] is ok and not result["new_record"]
    assert result["energy_per_site"] == e and result["exact_check"]["rule"] == "16 ulp"
    if ulps:
        assert not OV.combine(inst, measure(0, 1e-18), measure(1, 1e-18))["verified"]


def test_reject_shorter_ensemble_at_full_draw_count():
    inst = dict(HUB, model="J1J2", n_sites=16, params={"J2": 0.5})
    a, b = [card(inst, dict(seed=i, variant=variant, energy_per_site=-0.6, sigma_per_site=0.01,
                            qualified=True, state_hash="h", status="pass"))
            for i, variant in enumerate(("first", "second"))]
    b.update(n_chains=16, n_steps=4096)
    assert not OV.combine(inst, a, b)["verified"]
    R.stamp(inst, b, b["research"])
    assert b["evidence"] == "screen"
    b.update(n_chains=1024, n_steps=64)
    b["research"]["spin_chains"] = 1024
    R.stamp(inst, b, b["research"])
    assert b["evidence"] == "screen"


def test_spacing_of_second_spin_samples():
    inst = dict(HUB, model="J1J2", n_sites=16, params={"J2": 0.5})
    a, b = [card(inst, dict(seed=i, variant=variant, energy_per_site=-0.6, sigma_per_site=0.01,
                            qualified=True, state_hash="h", status="pass"))
            for i, variant in enumerate(("first", "second"))]
    assert OV.combine(inst, a, b)["verified"]
    old = {k: v for k, v in b.items() if k != "sweeps_per_sample"}
    assert any("spacing" in p for p in OV.combine(inst, a, old)["problems"])
    assert not OV.combine(inst, dict(a, sweeps_per_sample=4), b)["verified"]
    for plain, sweeps, ok in ((False, 4, True), (True, 1, True), (False, 1, False), (True, 4, False), (False, 2, False)):
        b["sweeps_per_sample"] = sweeps
        a["research"]["plain"] = b["research"]["plain"] = plain
        assert OV.combine(inst, a, b)["verified"] is ok, (plain, sweeps)


def test_tilted_hubbard_geometry_and_rejections():
    from qrec_verify.hamiltonians import square_cluster
    n, nn, nnn = square_cluster(dict(HUB, lattice="square", n_sites=288, boundary="P"))
    for bonds in (nn, nnn):
        assert len({tuple(sorted((i, j))) for i, j, s in bonds if i != j and s == 1}) == 2 * n
        assert np.all(np.bincount([k for i, j, _ in bonds for k in (i, j)], minlength=n) == 4)
    for n, b in ((288, "O"), (288, "A"), (65, "P"), (11, "P")):
        with pytest.raises(ValueError):
            square_cluster(dict(HUB, lattice="square", n_sites=n, boundary=b))


@pytest.mark.parametrize("ulps,below", [(5, False), (16, False), (17, True), (10000, True)])
def test_single_card_never_beats_exact(ulps, below):
    import math
    from qrec_verify import measure, score
    ref = -17.018164470280535
    inst = dict(instance_id="TFIsing/chain_8_P_2", model="TFIsing", lattice="chain",
                n_sites=8, boundary="P", params={"h": 2.0},
                rows=[dict(energy=ref, method="ED", bound_type="exact")])
    x = np.full((256, 256), ref - ulps * math.ulp(ref))
    a = measure.scorecard(inst, dict(e_loc=x))
    assert not a["beats_qmbl_bar"] and not a["beats_project_bar"]
    assert a["exact_check"]["below"] is below
    assert ("plausibility" in a) is below
    result = score.claim_rule(inst, dict(a, qualified=True))
    assert not result["claim"] and result["audit"] is below
    assert result["exact_check"] == a["exact_check"]
    assert a["z_vs_record"] is None and result["z_info"] is None
    json.dumps([a["exact_check"], result], allow_nan=False)


def test_cannot_drop_or_contradict_full_run_evidence():
    a, b = pair()
    for field in ("gates", "repeat_check", "kernel_checks", "energy_total", "sigma_total"):
        damaged = deepcopy(a)
        del damaged[field]
        assert not OV.combine(HUB, damaged, b)["verified"], field
    for kw in (dict(gates=None), dict(kernel_checks=[None]), dict(repeat_check=[]),
               dict(energy_total=10.), dict(sigma_total=.3)):
        assert not OV.combine(HUB, dict(a, **kw), b)["verified"]


def test_heg_adaptive_burn_and_move_evidence():
    inst = dict(HUB, model="HEG2D", n_sites=21, params={"N_up": 21, "N_dn": 0, "rs": 40})
    a, b = [card(inst, dict(seed=i, variant=v, energy_per_site=-.0245, sigma_per_site=1e-6,
                           qualified=True, state_hash="h", status="pass"))
            for i, v in enumerate(("first", "second"))]
    assert OV.combine(inst, a, b)["verified"]
    for kw in (dict(moves="all"), dict(step_bohr=0), dict(step_bohr=.0001), dict(physics_gates=[])):
        assert not OV.combine(inst, a, dict(b, **kw))["verified"]
    # A sufficiently long run reaching the cap still qualifies, with a warning in the pair summary.
    b.update(step_bohr=.0001, n_burn=10*b["n_burn"], burn_cap_reached=True)
    assert OV.combine(inst, a, b)["verified"]


def test_influential_draw_is_located_without_trimming():
    x = np.random.default_rng(3).standard_normal((32, 512))
    x[9, 17] = 300.
    d = stats.diagnose(x)
    assert d.mean == x.mean() and d.values["largest_draw_total"] == 300.
    assert (d.values["largest_draw_chain"], d.values["largest_draw_step"]) == (9, 17)
    assert .8 < d.values["largest_draw_variance_share"] < .9


def test_only_an_exact_state_in_space_is_free_of_its_error_bar():
    """Every local energy of an exact eigenstate is the same, and two scores differ by the error of finite differences while the error
    bar goes to zero. A state with any spread is held to its error bar, and so is every lattice."""
    space = R.I.load("Atom/Li_q0_s1_none_ecepp")

    def differs(inst, gap, spread=1e-9, energy=-0.2, sigma=1e-12):
        a, b = (dict(instance_id=inst["instance_id"], hamiltonian_sha256=R.hamiltonian_digest(inst),
                     seed=i, variant=v, state_hash="fixture", status="pass", qualified=True, energy_per_site=energy + i * gap,
                     energy_total=energy + i * gap, sigma_per_site=sigma, sigma_total=sigma, variance_total=spread ** 2)
                for i, v in enumerate(("first", "second")))
        r = OV.combine(inst, a, b)
        return any("differ by" in p for p in r["problems"]), r
    refused, r = differs(space, 2e-9)
    assert not refused and r["agreement_sigmas"] > 10 and r["constant_local_energy_tolerance"] == 1e-8
    assert r["sigma_per_site"] == pytest.approx(2e-9) and r["energy_per_site"] == pytest.approx(-0.2 + 1e-9, abs=1e-15)   # not 7e-13
    assert differs(space, 2e-7)[0]                                       # too far apart
    assert differs(space, 5e-9, spread=1e-6)[0]                          # 3,500 error bars, and the local energy does vary
    assert differs(space, 5e-9, energy=-1.0, spread=1e-4)[0]
    assert differs(space, 2e-6, energy=-5000.0)[0] and not differs(space, 5e-7, energy=-5000.0)[0]      # never more than 1e-6 hartree
    assert differs(HUB, 2e-9)[0]
    a = dict(energy_total=-1.0, variance_total=None)
    assert OV.constant_tolerance(space, a, a) == 0.0 and OV.constant_tolerance(space, {}, {}) == 0.0
