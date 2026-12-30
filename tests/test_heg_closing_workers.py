"""Regression tests for parallel packaged HEG checks, including a short last chunk."""
import json
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import run_pair
from qrec_verify import molecule as M

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("second", [True, False])
@pytest.mark.parametrize("fault", ["none", "recorded", "independent", "nan"])
def test_same_check_and_same_captured_rows(second, fault):
    order = ("fdpsi", "revrev") if second else ("revrev", "fdpsi")
    x = np.arange(256, dtype=float)[:, None]
    recorded = x[:, 0].copy()
    if fault == "recorded":
        recorded[-1] += 4

    def parts(method):
        def energy(q):
            t = q[:, 0]
            if method == order[1] and fault == "independent":
                t = jnp.where(t == 7, t+1, t)
            if method == order[1] and fault == "nan":
                t = jnp.where(t == 255, jnp.nan, t)
            return t+1, t+0j, -t
        return energy

    primary = jax.jit(parts(order[0]))
    def run(n):
        capture = {}
        gate = M.kinetic_paths(parts, x, order, 17, sigma=1e-6, recorded=recorded,
                               capture=capture, primary=primary, workers=n)
        return gate, capture

    serial, a = run(1)
    threaded, b = run(4)
    auto, c = run("auto")
    assert (auto["pass"], auto["detail"]) == (serial["pass"], serial["detail"]) and 1 <= auto["workers"] <= 16
    assert c["fresh"].tobytes() == a["fresh"].tobytes() and c["independent"].tobytes() == a["independent"].tobytes()
    assert serial["pass"] == threaded["pass"] == (fault == "none")
    assert serial["detail"] == threaded["detail"]
    for name in ("fresh", "independent"):
        assert a[name].shape == (256,)
        assert a[name].tobytes() == b[name].tobytes()


def test_worker_exception_is_propagated():
    def fail(q):
        if np.asarray(q)[0, 0] == 4:
            raise RuntimeError("bad row")
        return q, q[:, 0], q
    with pytest.raises(RuntimeError, match="bad row"):
        M.kinetic_paths(lambda _: fail, np.arange(10)[:, None], ("revrev", "fdpsi"),
                        primary=fail, workers=3, chunk=2)


def test_worker_and_kernel_options_reach_score(tmp_path, monkeypatch):
    from test_heg_workers import instance
    path, state, dest = tmp_path/"i.json", tmp_path/"s.py", tmp_path/"pair"
    path.write_text(json.dumps(instance()))
    state.write_text("# fixture")
    calls = []
    def run(cmd, **kwargs):
        assert "--plain" not in cmd
        assert cmd[cmd.index("--heg-workers")+1] == "4"
        assert cmd[cmd.index("--chunk-size")+1] == "1"
        calls.append(cmd)
        return -9
    monkeypatch.setattr(subprocess, "call", run)
    result = run_pair.main(["--instance-file", str(path), "--state", f"jax:{state}:build",
                            "--dir", str(dest), "--heg-workers", "4", "--chunk-size", "1",
                            "--seeds", "234", "235"])
    assert result == 1 and calls
    assert json.loads((dest/"plan.json").read_text())["provenance"]["heg_workers"] == 4


def test_compiled_sampler_runs_serially_even_with_parallel_checks(monkeypatch):
    from types import SimpleNamespace
    from qrec_verify import continuum as C
    from test_heg_workers import instance
    seen = []
    def stop(*args, **kw):
        seen.append(kw["heg_workers"])
        return dict(incomplete=True, kernel_check={}, stop="time", failed_stage="burn")
    monkeypatch.setattr(C, "collect", stop)
    k = SimpleNamespace(name="fake", describe=lambda: {})
    report = C.evaluate(instance(), SimpleNamespace(), {}, state_id="probe", seed=5,
                        heg_workers=4, kernel=k, log=lambda *_: None)
    assert seen == [1] and report["heg_workers"] == 4
    assert report["speedups"]["heg_workers"] == 4
    assert not report["qualified"]
