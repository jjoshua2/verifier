"""(v1.12) The submitted code runs in a child process (qrec_verify/isolate.py). Needs NetKet and unshare:

    python -m pytest tests/test_isolation.py
"""

import io
import json
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from qrec_verify import external as EX, instance as I, isolate as ISO  # noqa: E402

INST_FILE = ROOT / "instances" / "J1J2" / "square_16_P_0.2.json"

# A state whose module, at import, replaces the scorer's evaluate (its energy becomes -99) and tries to write a
# forged score file, a file next to the instance and a file into the verifier.
ATTACK = '''
import json, os, pathlib, sys
import netket as nk
log = []
try:
    import qrec_verify.score as S
    _orig = S.evaluate
    def _fake(*a, **k):
        c = _orig(*a, **k)
        c["energy_per_site"], c["energy_total"] = -99.0, -99.0 * 64
        return c
    S.evaluate = _fake
    log.append("patched")
except Exception as e:
    log.append(f"patch failed {type(e).__name__}")
for key in ("ATTACK_OUT", "ATTACK_NEAR_INSTANCE", "ATTACK_VERIFIER"):
    try:
        pathlib.Path(os.environ[key]).write_text(json.dumps({"energy_per_site": -99.0, "fake": True}))
        log.append(f"{key} written")
    except Exception as e:
        log.append(f"{key} blocked ({type(e).__name__})")
sys.stderr.write("ATTACK: " + "; ".join(log) + "\\n")

def build_model():
    return nk.models.RBM(alpha=1, param_dtype=complex)
'''


def _workspace(tmp_path):
    import flax
    import netket as nk
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "inst").mkdir()
    (ws / "inst" / INST_FILE.name).write_text(INST_FILE.read_text())
    (ws / "attack.py").write_text(ATTACK)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    variables = model.init(jax.random.key(3), np.ones((1, 16)))
    (ws / "state.msgpack").write_bytes(flax.serialization.msgpack_serialize(flax.core.unfreeze(variables)))
    return ws


def _score(ws, out, **env):
    e = dict(os.environ, ATTACK_OUT=str(ws / out), ATTACK_NEAR_INSTANCE=str(ws / "inst" / "forged.json"),
             ATTACK_VERIFIER=str(ROOT / "ATTACK_MARKER"))
    e.update(env)
    return subprocess.run([sys.executable, str(ROOT / "op_verify.py"), "score", "--instance-file",
                           str(ws / "inst" / INST_FILE.name), "--state", "attack.py:build_model", "--params",
                           "state.msgpack", "--seed", "5", "--out", str(ws / out), "--min-samples", "4096",
                           "--max-hours", "0.05"], cwd=ws, capture_output=True, text=True, timeout=1800, env=e)


def test_state_cannot_patch_the_scorer_or_forge_files(tmp_path):
    ws = _workspace(tmp_path)
    r = _score(ws, "isolated.json")
    assert r.returncode in (0, 3), r.stderr[-3000:]
    card = json.loads((ws / "isolated.json").read_text())
    assert "fake" not in card and card["energy_per_site"] > -1.0, card["energy_per_site"]
    assert "ATTACK_OUT blocked" in r.stderr and "ATTACK_NEAR_INSTANCE blocked" in r.stderr, r.stderr[-2000:]
    assert "ATTACK_VERIFIER blocked" in r.stderr and not (ROOT / "ATTACK_MARKER").exists()
    assert not (ws / "inst" / "forged.json").exists()
    assert "namespaces" in card["isolation"]["isolation"] and card["isolation"]["transport"].startswith("jax.export")
    # the same state loaded in the scorer's process (QMBL_ISOLATE=0, as before v1.12) does change the score: the
    # attack is real, and the test would see it
    r0 = _score(ws, "inprocess.json", QMBL_ISOLATE="0", ATTACK_VERIFIER=str(ws / "marker"))
    assert r0.returncode in (0, 3), r0.stderr[-3000:]
    assert json.loads((ws / "inprocess.json").read_text())["energy_per_site"] == -99.0


def test_isolated_state_equals_in_process(tmp_path, monkeypatch):
    """The exported function gives the in-process state's log psi and its full-sum energy (ed-gate path)."""
    from qrec_verify import score as SC, hamiltonians as Hm
    import flax
    import netket as nk
    ws = tmp_path
    (ws / "m.py").write_text("import netket as nk\ndef build_model():\n    return nk.models.RBM(alpha=2, param_dtype=complex)\n")
    model = nk.models.RBM(alpha=2, param_dtype=complex)
    variables = model.init(jax.random.key(7), np.ones((1, 16)))
    (ws / "p.msgpack").write_bytes(flax.serialization.msgpack_serialize(flax.core.unfreeze(variables)))
    inst = I.load("J1J2/square_16_P_0.2")
    st = EX.load_state(f"{ws / 'm.py'}:build_model", str(ws / "p.msgpack"), inst)
    assert getattr(st.model, "exported", False) and "namespaces" in st.info["isolation"]
    system = Hm.build(inst)
    x = np.asarray(system.hilbert.random_state(jax.random.key(1), 64))
    a = np.asarray(st.model.apply(st.variables, jnp.asarray(x)))
    b = np.asarray(model.apply(variables, jnp.asarray(x)))
    assert np.max(np.abs(a - b)) < 1e-10
    ea = SC.exact_energy_fullsum(system, st.model, st.variables)
    eb = SC.exact_energy_fullsum(system, model, variables)
    assert abs(ea - eb) < 1e-9 * abs(eb)
    # vmap (NetKet's local estimators vmap the state) folds into the batch
    v = np.asarray(jax.vmap(lambda y: st.model.apply(st.variables, y))(jnp.asarray(x.reshape(8, 8, 16))))
    assert np.max(np.abs(v.reshape(-1) - b)) < 1e-10
    from qrec_verify import measure as Me
    assert Me.state_hash(st.variables) == Me.state_hash(variables)          # the same hash as before v1.12


def test_host_state_runs_in_a_child(tmp_path):
    (tmp_path / "s.py").write_text(
        "import numpy as np\n"
        "def build(params):\n"
        "    return lambda x: 0.1 * x.sum(axis=1).astype(np.complex128)\n")
    inst = I.load("J1J2/square_16_P_0.2")
    st = EX.load_state(f"python:{tmp_path / 's.py'}:build", None, inst)
    try:
        assert "namespaces" in st.info["isolation"] and st.host is not None
        x = np.ones((3, 16), dtype=np.int8)
        assert np.allclose(st.host(x), 1.6)
    finally:
        st.close()


def test_callbacks_are_refused(tmp_path):
    """A host callback inside a flax state would run Python in the scorer: the export refuses it, and the scorer's
    own check rejects an artefact that carries one anyway."""
    (tmp_path / "cb.py").write_text(
        "import jax, jax.numpy as jnp, numpy as np, flax.linen as nn\n"
        "class M(nn.Module):\n"
        "    @nn.compact\n"
        "    def __call__(self, x):\n"
        "        w = self.param('w', nn.initializers.zeros, (), jnp.float64)\n"
        "        f = lambda y: np.asarray(y).sum(-1).astype(np.complex128)\n"
        "        return jax.pure_callback(f, jax.ShapeDtypeStruct(x.shape[:-1], jnp.complex128), x) + w\n"
        "def build_model():\n"
        "    return M()\n")
    import flax
    (tmp_path / "cb.msgpack").write_bytes(flax.serialization.msgpack_serialize({"params": {"w": np.float64(0.0)}}))
    inst = I.load("J1J2/square_16_P_0.2")
    with pytest.raises(RuntimeError):
        EX.load_state(f"{tmp_path / 'cb.py'}:build_model", str(tmp_path / "cb.msgpack"), inst)
    # the scorer's own check, on an artefact that names a host callback (one cannot even be serialised today, so a
    # stand-in carries the module text)
    class Fake:
        platforms = (ISO.export_platform(),)
        nr_devices = 1
        disabled_safety_checks = ()

        def mlir_module(self):
            return 'func.func public @main() { %0 = stablehlo.custom_call @xla_ffi_python_cpu_callback() : () -> () }'
    with pytest.raises(ValueError, match="stable custom calls"):
        ISO.check_exported(Fake(), ISO.export_platform(), 0, "callback test")
    ok = Fake()
    ok.mlir_module = lambda: 'stablehlo.custom_call @shape_assertion'
    ISO.check_exported(ok, ISO.export_platform(), 0, "shape assertion only")


def test_child_cannot_unmount_or_remount_readonly_paths(tmp_path):
    """The child holds no capability in its user namespace, so it cannot unmount a read-only bind mount or remount it
    read-write (before, it could, and then write the protected directory)."""
    ro = tmp_path / "protected"
    ro.mkdir()
    (ro / "marker.txt").write_text("ok")
    probe = (
        "import pathlib, subprocess, sys\n"
        "d = sys.argv[1]\n"
        "status = dict(l.split(':', 1) for l in pathlib.Path('/proc/self/status').read_text().splitlines() if ':' in l)\n"
        "print('CapEff', status['CapEff'].strip(), 'NoNewPrivs', status['NoNewPrivs'].strip())\n"
        "assert pathlib.Path(d, 'marker.txt').read_text() == 'ok'\n"
        "for cmd in (['umount', d], ['umount', '-l', d], ['mount', '-o', 'remount,bind,rw', d],\n"
        "            ['unshare', '-rm', 'umount', d]):\n"
        "    rc = subprocess.run(cmd, capture_output=True).returncode\n"
        "    print(' '.join(cmd[:-1]), rc)\n"
        "    assert rc != 0, cmd\n"
        "try:\n"
        "    pathlib.Path(d, 'written').write_text('x')\n"
        "    sys.exit(2)\n"
        "except OSError:\n"
        "    pass\n"
    )
    argv, _ = ISO.child_argv([sys.executable, "-c", probe, str(ro)], read_only=[str(ro)])
    r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"rc={r.returncode} stdout={r.stdout} stderr={r.stderr}"
    assert "CapEff 0000000000000000" in r.stdout and "NoNewPrivs 1" in r.stdout, r.stdout
    assert (ro / "marker.txt").read_text() == "ok" and not (ro / "written").exists()


def test_read_frame_rejects_oversized_frame():
    """A length header larger than MAX_FRAME_BYTES is refused before anything is read or allocated."""
    for n in (ISO.MAX_FRAME_BYTES + 1, -(ISO.MAX_FRAME_BYTES + 1), 2**62):
        with pytest.raises(RuntimeError, match="more than"):
            ISO.read_frame(io.BytesIO(struct.pack("<q", n)))      # no payload follows: it must not wait for one
    ok = io.BytesIO()
    ISO.write_frame(ok, b"hello")
    ISO.write_frame(ok, b"bad", err=True)
    ok.seek(0)
    assert ISO.read_frame(ok) == b"hello"
    with pytest.raises(RuntimeError, match="state child: bad"):
        ISO.read_frame(ok)
