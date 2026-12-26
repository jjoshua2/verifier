"""End-to-end calibration with QMBL_FULL_PAIR=1 python -m pytest tests/test_pair.py."""
import json
import os

import numpy as np
import pytest

import run_pair


def test_upstream_warning_is_specific_to_sampled_lattices():
    f = run_pair.upstream_caveat
    assert "burn-in" in f(dict(model="Hubbard"), None, "3.22.4")
    assert f(dict(model="TFIsing"), None, "3.23.0") is None
    assert f(dict(model="Hchain", params=dict(basis="none")), None, "3.22.4") is None
    assert f(dict(model="HEG2D"), None, "3.22.4") is None
    assert f(dict(model="Heisenberg"), "state.h5", "3.22.4") is None


def fixture(d):
    (d / "instance.json").write_text(json.dumps(dict(
        instance_id="Hubbard/square_9_P_1_4", model="Hubbard", lattice="square", n_sites=9,
        boundary="P", params={"Nf": 1, "U": 4.}, rows=[])))
    (d / "state.py").write_text(
        "import jax.numpy as jnp\n"
        "def build(instance):\n"
        "    def apply(p, x):\n"
        "        return p['u'] * jnp.sum(x[:,:9]*x[:,9:], axis=-1, dtype=jnp.float64)\n"
        "    return apply\n")
    x = np.array([np.r_[s, t] for s in np.eye(9) for t in np.eye(9)], np.int8)
    np.savez(d / "params.npz", u=np.float64(-0.21))
    np.savez(d / "ref.npz", x=x, logpsi=-0.21 * (x[:, :9] * x[:, 9:]).sum(-1))
    return ["--instance-file", str(d / "instance.json"), "--state", f"jax:{d / 'state.py'}:build",
            "--params", str(d / "params.npz"), "--configs", str(d / "ref.npz"), "--dir", str(d / "pair")]


def test_no_seed_reuse_or_overwrite(tmp_path):
    args = fixture(tmp_path)
    with pytest.raises(SystemExit):
        run_pair.main(args + ["--seeds", "1", "1"])
    assert not (tmp_path / "pair").exists()
    (tmp_path / "pair").mkdir()
    with pytest.raises(SystemExit):
        run_pair.main(args)


def test_no_retry_after_reference_failure(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run_pair.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 1)
    assert run_pair.main(fixture(tmp_path)) == 1
    assert len(calls) == 1 and "logpsi-check" in calls[0]
    plan = json.loads((tmp_path / "pair" / "plan.json").read_text())
    assert len(set(plan["seeds"])) == 2
    summary = json.loads((tmp_path / "pair" / "summary.json").read_text())
    assert summary["failed_stage"] == "logpsi" and not summary["passed"]


def test_interrupted_sampler_preserves_progress(tmp_path, monkeypatch):
    calls = []
    def run(cmd, **kw):
        calls.append(cmd)
        if "logpsi-check" in cmd:
            return 0
        (tmp_path / "pair" / "first.progress").write_text("6144 131072 400.7\n")
        return -9
    monkeypatch.setattr(run_pair.subprocess, "call", run)
    assert run_pair.main(fixture(tmp_path)) == 1
    assert len(calls) == 2 and "score" in calls[-1]
    summary = json.loads((tmp_path / "pair" / "summary.json").read_text())
    assert summary["failed_stage"] == "first" and summary["returncode"] == -9
    assert not summary["passed"] and "energy_per_site" not in summary
    assert summary["last_progress"] == "6144 131072 400.7"


@pytest.mark.skipif(not os.environ.get("QMBL_FULL_PAIR"), reason="two full Hubbard measurements")
def test_hubbard_pair(tmp_path):
    args = fixture(tmp_path)
    assert run_pair.main(args + ["--seeds", "1213", "2213"]) == 0
    d = tmp_path / "pair"
    summary = json.loads((d / "summary.json").read_text())
    entry = json.loads((d / "entry.json").read_text())
    assert entry["verified"] and entry["claim_ready"] and entry["second_sampler"]
    assert all(m["n_samples"] == 131072 for m in entry["measurements"])
    assert "zero_mean_z" in json.loads((d / "second.json").read_text())["values"]
    # Relative separation has nine values. Eight carry amplitude 1, one carries w.
    # From the coincident pair all eight hops leave it, with an equal number in reverse.
    w = np.exp(-0.21)
    exact = (4*w*w - 16*w - 56) / (8 + w*w) / 9
    assert abs(summary["energy_per_site"] - exact) < 4 * summary["sigma_per_site"]
