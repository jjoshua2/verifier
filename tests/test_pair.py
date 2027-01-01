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
    args += ["--seeds", "1213", "2213"]
    d = tmp_path / "pair"
    if os.environ.get("QMBL_TEST_SPLIT"):
        import shutil
        assert run_pair.main([*args, "--pause-after-first"]) == 75
        assert not (d / "summary.json").exists()
        saved = tmp_path / "saved"
        d.rename(saved)
        d.mkdir()
        for name in ("plan.json", "first.json"):
            shutil.copyfile(saved / name, d / name)
    assert run_pair.main(args) == 0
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


@pytest.mark.parametrize("issue", ["failed", "short", "wrong_seed", "wrong_variant", "missing_gate", "wrong_total",
                                  "truncated", "nonfinite", "wrong_source", "warning", "poor_energy", "clean"])
def test_first_result_controls_work_only_on_invalidity(tmp_path, monkeypatch, issue):
    from research_cards import card
    args = fixture(tmp_path)
    d = tmp_path / "pair"
    inst = json.loads((tmp_path / "instance.json").read_text())
    calls = []

    def run(cmd, **kw):
        if "logpsi-check" in cmd:
            return 0
        label = "second" if "--second" in cmd else "first"
        calls.append(label)
        if label == "second":
            return -9  # reached the second run
        c = card(inst, dict(seed=35, energy_per_site=1. if issue == "poor_energy" else -1.,
                            sigma_per_site=.01, state_hash="x", status="pass", qualified=True))
        c["research"] = json.loads((d / "plan.json").read_text())["provenance"]
        from qrec_verify import research as R
        R.stamp(inst, c, c["research"])
        if issue == "failed":
            c.update(qualified=False, status="fail", stop="time_cap")
            c["gates"][1]["status"] = "fail"
        elif issue == "short":
            c["n_burn"] = 1
        elif issue == "wrong_seed":
            c["seed"] += 1
        elif issue == "wrong_variant":
            c["variant"] = "second"
        elif issue == "missing_gate":
            c["kernel_checks"].pop()
        elif issue == "wrong_total":
            c["energy_total"] *= 2
        elif issue == "nonfinite":
            c["sigma_per_site"] = None
        elif issue == "wrong_source":
            c["research"]["state_file_sha256"] = "changed"
        elif issue == "warning":
            c.update(status="warn")
            c["gates"][1]["status"] = "warn"
        (d / "first.json").write_text("{" if issue == "truncated" else json.dumps(c))
        return 3 if issue == "failed" else 0

    monkeypatch.setattr(run_pair.subprocess, "call", run)
    assert run_pair.main([*args, "--seeds", "35", "36"]) == 1
    summary = json.loads((d / "summary.json").read_text())
    assert not summary["passed"] and (d / "first.json").exists()
    if issue in ("warning", "poor_energy", "clean"):
        assert calls == ["first", "second"] and summary["failed_stage"] == "second"
    else:
        assert calls == ["first"] and summary["second_skipped"] and summary["failed_stage"] == "first"
    if issue == "failed":
        assert summary["failed_checks"] == ["acceptance"] and summary["stop"] == "time_cap"


@pytest.mark.parametrize("change", ["clean", "seed", "runtime", "card", "failed"])
def test_split_after_complete_first(tmp_path, monkeypatch, change):
    from research_cards import card
    from qrec_verify import research as R
    args = fixture(tmp_path) + ["--seeds", "35", "36", "--chunk-size", "8", "--max-hours", "5.25"]
    d = tmp_path / "pair"
    inst = json.loads((tmp_path / "instance.json").read_text())
    calls = []

    def run(cmd, **kw):
        if "logpsi-check" in cmd:
            return 0
        if "--second" in cmd:
            calls.append("second")
            return -9
        calls.append("first")
        c = card(inst, dict(seed=35, energy_per_site=-1., sigma_per_site=.01, state_hash="x",
                            status="warn", qualified=True))
        c["research"] = json.loads((d / "plan.json").read_text())["provenance"]
        R.stamp(inst, c, c["research"])
        c["gates"][1]["status"] = "warn"
        if change == "failed":
            c.update(qualified=False, status="fail")
        (d / "first.json").write_text(json.dumps(c))
        return 0

    monkeypatch.setattr(run_pair.subprocess, "call", run)
    result = run_pair.main([*args, "--pause-after-first"])
    assert calls == ["first"]
    if change == "failed":
        assert result == 1 and json.loads((d / "summary.json").read_text())["second_skipped"]
        with pytest.raises(SystemExit):
            run_pair.main(args)
        return
    assert result == 75 and not (d / "summary.json").exists()
    if change in ("seed", "runtime"):
        if change == "seed":
            args[args.index("36")] = "37"
        else:
            monkeypatch.setenv("OMP_NUM_THREADS", "987")
        with pytest.raises(SystemExit):
            run_pair.main(args)
        assert calls == ["first"]
        return
    if change == "card":
        c = json.loads((d / "first.json").read_text())
        c["seed"] += 1
        (d / "first.json").write_text(json.dumps(c))
    assert run_pair.main(args) == 1
    assert calls == (["first", "second"] if change == "clean" else ["first"])
