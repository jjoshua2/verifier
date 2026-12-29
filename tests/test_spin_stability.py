"""Uncertainty stress tests never influence the score or stopping."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from qrec_verify.spin_stability import _fits, assess, read_trace
from qrec_verify.spin_watch import SpinWatch
from qrec_verify.stats import hill_alpha


def test_split_membership_and_tails():
    x = np.random.default_rng(819).normal(size=(33, 4096))
    saved = x.copy()
    result = assess(x)
    assert result == assess(x) and result["warnings"] == []
    np.testing.assert_array_equal(x, saved)
    assert result["half_sizes"] == [16*4096, 17*4096]
    assert result["pools"] == 32
    for name, k in (("sqrt", int(np.sqrt(x.size))), ("pct0p1", x.size//1000)):
        assert _fits(x)[name] == pytest.approx(hill_alpha(x, k))
        assert result["hill"][name]["valid"] == 32
    assert "pct0p1" not in assess(x[:, :3000])["hill"]


def test_concentration_and_moving_threshold():
    x = np.random.default_rng(23).normal(-.4, .004, (64, 1024))
    x[19, 5] -= 2
    result = assess(x)
    raw = (x - x.mean())**2
    w = result["concentration"]
    assert w["chain"] == w["max_variance_chain"] == 19 and w["draw"] == 6
    assert w["draw_share"] == pytest.approx(raw.max() / raw.sum())
    assert w["chain_share"] == pytest.approx(raw.sum(axis=1).max() / raw.sum())
    assert {"draw_dominates_variance", "chain_dominates_variance"} <= set(result["warnings"])
    t = np.random.default_rng(101).standard_t(1.5, size=(64, 4096))
    assert {"sqrt_split_below_2", "pct0p1_split_below_2"} <= set(assess(t)["warnings"])


def test_insufficient_and_tied():
    assert assess(np.ones((8, 4096)))["partitions"] == 0
    ties = assess(np.ones((64, 1024)))
    assert ties["concentration"]["draw_share"] is None
    assert ties["hill"]["sqrt"]["unresolved"] == 32
    assert ties["warnings"] == ["sqrt_split_unresolved"]
    assert assess(np.ones((16, 511)))["partitions"] == 0
    with pytest.raises(ValueError):
        assess([[0., np.nan]])
    with pytest.raises(ValueError):
        assess(np.ones((0, 10)))


def test_read_trace_checks_identity_and_indices(tmp_path):
    p = tmp_path / "trace.json"
    v = SimpleNamespace(sampler=SimpleNamespace(n_chains=16), sampler_state=None)
    w = SpinWatch(p, {"checkpoint_sha256": "test"}, trace=True)
    w.begin(v, 89, 123, 3600, 8192, lambda _: None)
    x = np.ones((16, 512, 4))
    x[:, :, :2] = -1
    e = np.random.default_rng(20).normal(size=(16, 512))
    assert w.block([e], 1., 10., samples=x, logpsi=e) is None
    w.finish(v, "target")
    np.testing.assert_array_equal(read_trace(p)["energy"], e)
    assert json.loads(p.read_text())["tail_stability"] == assess(e)
    meta = json.loads(p.read_text())
    meta["seed"] += 1
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="seed"):
        read_trace(p)
    meta["seed"] -= 1
    with np.load(w.trace, allow_pickle=False) as y:
        a = dict(y)
    a["step"][1] = 3
    np.savez(w.trace, **a)
    with pytest.raises(ValueError, match="digest"):
        read_trace(p)
    meta["trace"]["sha256"] = hashlib.sha256(w.trace.read_bytes()).hexdigest()
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="indices"):
        read_trace(p)


@pytest.mark.parametrize("flat", [False, True])
def test_verify_trace_uses_original_units(tmp_path, flat):
    from qrec_verify.spin_stability import verify_trace
    from qrec_verify.stats import diagnose

    p = tmp_path / "trace.json"
    v = SimpleNamespace(sampler=SimpleNamespace(n_chains=16), sampler_state=None)
    w = SpinWatch(p, {}, trace=True)
    w.data.update(instance_id="fixture", variant="second")
    w.begin(v, 12, 4, 300, 8192, lambda _: None)
    x = np.ones((16, 512, 4))
    e = np.random.default_rng(54).normal(-169., 1.e-10 if flat else 1., (16, 512))
    w.block([e], 384, 3., samples=x, logpsi=e)
    w.finish(v, "target")
    diag = diagnose(e)
    card = dict(n_chains=16, n_steps=512, n_samples=8192, instance_id="fixture", seed=12,
                variant="second", research={}, energy_per_site=diag.mean/384, sigma_per_site=diag.sigma/384)
    np.testing.assert_array_equal(verify_trace(p, card)["total"], e)
    with pytest.raises(ValueError, match="mean or standard error"):
        verify_trace(p, dict(card, sigma_per_site=card["sigma_per_site"] + .0001))


@pytest.mark.parametrize("model,upstream", [("Hubbard", False), ("Heisenberg", True)])
def test_pair_rejects_unavailable_trace(tmp_path, model, upstream):
    import run_pair
    inst = tmp_path / "instance.json"
    inst.write_text(json.dumps(dict(model=model)))
    args = ["--instance-file", str(inst), "--state", "jax:never.py:build",
            "--dir", str(tmp_path / "out"), "--spin-trace"]
    with pytest.raises(SystemExit, match="2"):
        run_pair.main(args, upstream=upstream)
    assert not (tmp_path / "out").exists()
