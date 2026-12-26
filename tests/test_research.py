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
