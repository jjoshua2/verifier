"""Resumable --plain spin scoring: wall-clock checkpoints, exact SIGKILL resume, mismatch refusal, and C host."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from qrec_verify import resume, score as SC

REPO = Path(__file__).resolve().parents[1]
INSTANCE = str(REPO / "instances" / "J1J2" / "square_16_P_0.5.json")
INSTANCE_ALT = str(REPO / "instances" / "J1J2" / "square_16_P_0.7.json")

# Small spin budget so real-subprocess SIGKILL + resume tests run in seconds on 1 CPU core.
SMALL_SPIN = "SC.SPIN.update(n_chains=8, n_burn=24, block=8)"
DRIVER = (
    "import sys, op_verify; from qrec_verify import score as SC; "
    f"{SMALL_SPIN}; "
    "sys.exit(op_verify.main(sys.argv[1:]))"
)
DRIVER_UNMODIFIED_PLAIN = (
    "import sys, op_verify; from qrec_verify import score as SC; "
    f"{SMALL_SPIN}; SC.SPIN_SAVE_EVERY_S = 0.0; "
    "sys.exit(op_verify.main(sys.argv[1:]))"
)


def _write_jax_state(tmp_path: Path, tag: str = "") -> tuple[Path, Path]:
    state = tmp_path / f"state{tag}.py"
    state.write_text(
        "import jax.numpy as jnp\n"
        "def build(instance):\n"
        "    def apply(p, x):\n"
        "        h = jnp.dot(x.astype(jnp.float64), p['w']) + p['b']\n"
        f"        return {2.0 if tag else 1.0} * jnp.sum(jnp.logaddexp(h, -h), axis=-1)\n"
        "    return apply\n"
    )
    rng = np.random.default_rng(1234 if not tag else 4321)
    params = tmp_path / f"params{tag}.npz"
    np.savez(params, w=rng.normal(scale=0.05, size=(16, 16)), b=rng.normal(scale=0.02, size=(16,)))
    return state, params


def _build_c_state(tmp_path: Path) -> tuple[Path, Path]:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler available")
    src = tmp_path / "state.c"
    src.write_text(
        "#include <math.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "static double W[16][16];\n"
        "static double B[16];\n"
        "int qmbl_init(const char *path) {\n"
        "    FILE *f = fopen(path, \"rb\");\n"
        "    if (!f) return 1;\n"
        "    size_t n1 = fread(W, sizeof(double), 256, f);\n"
        "    size_t n2 = fread(B, sizeof(double), 16, f);\n"
        "    fclose(f);\n"
        "    return (n1 == 256 && n2 == 16) ? 0 : 2;\n"
        "}\n"
        "void logpsi(const int8_t *x, int n_conf, int n_sites, double *re, double *im) {\n"
        "    for (int k = 0; k < n_conf; ++k) {\n"
        "        const int8_t *row = x + (size_t)k * n_sites;\n"
        "        double r = 0.0, ph = 0.0;\n"
        "        for (int j = 0; j < n_sites; ++j) {\n"
        "            double h = B[j];\n"
        "            for (int i = 0; i < n_sites; ++i) h += (double)row[i] * W[i][j];\n"
        "            r += log(cosh(h));\n"
        "            ph += 0.015 * (double)row[j] * (double)(j + 1);\n"
        "        }\n"
        "        re[k] = r;\n"
        "        im[k] = ph;\n"
        "    }\n"
        "}\n"
    )
    so = tmp_path / "libstate.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(src), "-o", str(so), "-lm"], check=True)
    rng = np.random.default_rng(2027)
    weights = tmp_path / "weights.bin"
    w = rng.normal(scale=0.05, size=(16, 16)).astype(np.float64)
    b = rng.normal(scale=0.02, size=(16,)).astype(np.float64)
    weights.write_bytes(w.tobytes() + b.tobytes())
    return so, weights


def _cli_args(out: Path, state_spec: str, params: Path, *extra: str, driver: str = DRIVER) -> list[str]:
    return [
        sys.executable, "-u", "-c", driver, "score",
        "--instance-file", INSTANCE,
        "--state", state_spec,
        "--params", str(params),
        "--plain",
        "--min-samples", "64",
        "--out", str(out),
        "--seed", "7",
        *extra,
    ]


def _read_progress(path: Path):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as f:
            head = json.loads(str(f["head"].item()))
            has_partial = any("partial_draws" in k for k in f.files)
            return head["scalars"], has_partial
    except Exception:
        return None


def _run_until_kill(args: list[str], progress: Path, predicate, *, env_extra: dict[str, str], timeout: float = 180.0):
    env = dict(os.environ, **env_extra)
    proc = subprocess.Popen(args, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + timeout
    killed_state = None
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise AssertionError(f"process exited early ({proc.returncode}) before kill condition:\n{out}")
            info = _read_progress(progress)
            if info is not None and predicate(*info):
                killed_state = info
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)
                break
            time.sleep(0.005)
        else:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
            raise AssertionError(f"timed out waiting for kill condition; last progress={_read_progress(progress)}")
    finally:
        if proc.stdout:
            proc.stdout.close()
    assert proc.returncode == -signal.SIGKILL
    return killed_state


def _same_result(a: dict, b: dict):
    skip = {"wall_s", "resumed_at", "provenance", "host_calls"}
    assert set(a) - skip == set(b) - skip
    for k in set(a) - skip:
        assert a[k] == b[k], f"mismatch on field {k!r}: {a[k]!r} != {b[k]!r}"


def test_burn_substep_schedule():
    assert SC._burn_substep(512, 256, None, 1800.0) == 1
    assert SC._burn_substep(512, 256, 0.01, 1800.0) == 256
    assert SC._burn_substep(512, 256, 300.0, 1800.0) == 4
    assert SC._burn_substep(512, 256, 2000.0, 1800.0) == 1
    assert SC._burn_substep(10, 256, 0.01, 1800.0) == 10


@pytest.mark.parametrize("second", [False, True])
def test_plain_spin_sigkill_exact_resume(tmp_path: Path, second: bool):
    state, params = _write_jax_state(tmp_path)
    extra = ["--second"] if second else []
    base_out = tmp_path / f"base_{int(second)}.json"
    ref_out = tmp_path / f"ref_{int(second)}.json"
    cut_out = tmp_path / f"cut_{int(second)}.json"
    progress = resume.beside(cut_out)

    # 0. Un-subchunked --plain baseline (exact pre-PR protocol).
    base_res = subprocess.run(
        _cli_args(base_out, f"jax:{state}:build", params, *extra, driver=DRIVER_UNMODIFIED_PLAIN),
        cwd=REPO, capture_output=True, text=True, timeout=180,
    )
    assert base_res.returncode in (0, 3), base_res.stdout + base_res.stderr

    # 1. Unbroken --plain run with default 30-min wall-clock checkpointing.
    ref_res = subprocess.run(
        _cli_args(ref_out, f"jax:{state}:build", params, *extra),
        cwd=REPO, capture_output=True, text=True, timeout=180,
    )
    assert ref_res.returncode in (0, 3), ref_res.stdout + ref_res.stderr

    # 2. Interrupted --plain run: SIGKILL mid burn-in (0 < done < 24).
    args = _cli_args(cut_out, f"jax:{state}:build", params, *extra)
    sc1, _ = _run_until_kill(
        args, progress,
        lambda sc, _pd: 0 < sc["done"] < 24,
        env_extra={"QMBL_SPIN_SAVE_EVERY_S": "1e-9"},
    )
    assert 0 < sc1["done"] < 24 and sc1["b"] == 0

    # 3. Resume and SIGKILL again mid-block in production (when partial_draws is saved) or after block >= 1.
    sc2, has_pd = _run_until_kill(
        args, progress,
        lambda sc, pd: sc["done"] == 24 and (pd or sc["b"] >= 1),
        env_extra={"QMBL_SPIN_SAVE_EVERY_S": "1e-9"},
    )
    assert sc2["done"] == 24 and (has_pd or sc2["b"] >= 1)

    # 4. Resume to completion by rerunning the exact same command.
    fin = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=180)
    assert fin.returncode in (0, 3), fin.stdout + fin.stderr
    assert not progress.exists() and not Path(str(progress) + ".lock").exists()

    base = json.loads(base_out.read_text())
    ref = json.loads(ref_out.read_text())
    cut = json.loads(cut_out.read_text())
    assert ref["resumed_at"] == []
    assert len(cut["resumed_at"]) == 2
    assert 0 < cut["resumed_at"][0]["burn"] < 24 and cut["resumed_at"][0]["blocks"] == 0
    assert cut["resumed_at"][1]["burn"] == 24
    _same_result(base, ref)
    _same_result(ref, cut)


def test_plain_spin_resume_refuses_mismatch(tmp_path: Path):
    state, params = _write_jax_state(tmp_path)
    state2, params2 = _write_jax_state(tmp_path, tag="_alt")
    out = tmp_path / "mismatch.json"
    progress = resume.beside(out)
    base_args = _cli_args(out, f"jax:{state}:build", params)

    _run_until_kill(
        base_args, progress,
        lambda sc, _pd: 0 < sc["done"] < 24,
        env_extra={"QMBL_SPIN_SAVE_EVERY_S": "1e-9"},
    )
    saved_bytes = progress.read_bytes()

    mismatches = {
        "state": _cli_args(out, f"jax:{state2}:build", params),
        "params_file": _cli_args(out, f"jax:{state}:build", params2),
        "instance": [
            sys.executable, "-u", "-c", DRIVER, "score",
            "--instance-file", INSTANCE_ALT,
            "--state", f"jax:{state}:build", "--params", str(params),
            "--plain", "--min-samples", "64", "--out", str(out), "--seed", "7",
        ],
        "params": [
            sys.executable, "-u", "-c", DRIVER, "score",
            "--instance-file", INSTANCE,
            "--state", f"jax:{state}:build", "--params", str(params),
            "--plain", "--min-samples", "128", "--out", str(out), "--seed", "7",
        ],
        "seed": [
            sys.executable, "-u", "-c", DRIVER, "score",
            "--instance-file", INSTANCE,
            "--state", f"jax:{state}:build", "--params", str(params),
            "--plain", "--min-samples", "64", "--out", str(out), "--seed", "99",
        ],
        "mode_non_plain": [
            sys.executable, "-u", "-c", DRIVER, "score",
            "--instance-file", INSTANCE,
            "--state", f"jax:{state}:build", "--params", str(params),
            "--min-samples", "64", "--out", str(out), "--seed", "7",
        ],
        "mode_second": _cli_args(out, f"jax:{state}:build", params, "--second"),
    }

    for label, args in mismatches.items():
        res = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=120)
        assert res.returncode == resume.CANNOT_CONTINUE, f"{label} expected exit 4, got {res.returncode}: {res.stderr}"
        assert progress.read_bytes() == saved_bytes, f"{label} modified progress file"
        assert not out.exists()

    # Verifier hash mismatch: tamper verifier_sha256 in the saved progress file (with valid digest).
    with np.load(progress, allow_pickle=False) as f:
        head = json.loads(str(f["head"].item()))
        data = {k: f[k] for k in f.files if k not in ("head", "sha256")}
    head["identity"]["verifier_sha256"] = "0" * 64
    header = json.dumps(head)
    np.savez(progress, head=header, sha256=resume._digest(header, data), **data)
    res = subprocess.run(base_args, cwd=REPO, capture_output=True, text=True, timeout=120)
    assert res.returncode == resume.CANNOT_CONTINUE, f"verifier mismatch expected exit 4, got {res.returncode}: {res.stderr}"
    assert not out.exists()


def test_plain_spin_c_host_sigkill_exact_resume(tmp_path: Path):
    so, weights = _build_c_state(tmp_path)
    ref_out = tmp_path / "c_ref.json"
    cut_out = tmp_path / "c_cut.json"
    progress = resume.beside(cut_out)
    state_spec = f"c:{so}"

    ref_res = subprocess.run(
        _cli_args(ref_out, state_spec, weights),
        cwd=REPO, capture_output=True, text=True, timeout=180,
    )
    assert ref_res.returncode in (0, 3), ref_res.stdout + ref_res.stderr

    args = _cli_args(cut_out, state_spec, weights)
    sc1, _ = _run_until_kill(
        args, progress,
        lambda sc, _pd: 0 < sc["done"] < 24,
        env_extra={"QMBL_SPIN_SAVE_EVERY_S": "1e-9"},
    )
    assert 0 < sc1["done"] < 24 and sc1["b"] == 0

    sc2, has_pd = _run_until_kill(
        args, progress,
        lambda sc, pd: sc["done"] == 24 and (pd or sc["b"] >= 1),
        env_extra={"QMBL_SPIN_SAVE_EVERY_S": "1e-9"},
    )
    assert sc2["done"] == 24 and (has_pd or sc2["b"] >= 1)

    fin = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=180)
    assert fin.returncode in (0, 3), fin.stdout + fin.stderr
    assert not progress.exists()

    ref = json.loads(ref_out.read_text())
    cut = json.loads(cut_out.read_text())
    assert ref["resumed_at"] == [] and len(cut["resumed_at"]) == 2
    _same_result(ref, cut)
