"""(v1.12) The submitted code runs in a child process; the scorer evaluates only what the child hands back.

Before v1.12 a state's Python file was imported into the scorer's own process, so it ran with the scorer's
memory: it could replace functions of qrec_verify, or write a score file of its own. Since v1.12 no submitted
code runs in the scorer:

- flax and JAX states (and a flax state's `--kernel`): a child process imports the state, builds its log psi
  f(variables, x) and hands it back as a jax.export artefact (StableHLO, with the batch as a symbolic dimension,
  and for states in continuous space the derivatives up to second order, vjp_order 2). The scorer deserialises
  it, checks it (no custom calls outside JAX's list of stable targets, no host callbacks, one device, the
  scorer's platform) and evaluates it: compiled code, no Python of the entrant. The variables are read by the
  scorer itself from the parameter file (msgpack or npz, never pickle) and must equal the child's.
- torch, plain Python and C states: the child serves log psi over a pipe (hostproc.py), as Julia states
  already did.

The child runs in its own user, mount, network and PID namespaces (`unshare -rmnpf`, no root needed): it sees
no process of the scorer, has no network, and the scorer's working directory, the score's output directory,
the instance file, the parameter file and the verifier (code and Python environment) are read-only to it; it
gets a private tmpfs as HOME and TMPDIR. When the child ends, every process it started ends with it.
QMBL_CHILD_SANDBOX=0 drops the namespaces (a plain child process; only for code you trust); QMBL_ISOLATE=0
loads the state in the scorer's process as before v1.12 (tests of the scorer itself).
"""

from __future__ import annotations

import functools
import io
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent        # the verifier checkout: the child's PYTHONPATH
FIXED_BATCH = 512                                            # batch of an export without a symbolic batch
SHARED_DERIVATIVES = True       # continuous space: take the Laplacian from a second export of the child. Off with --plain
SHARED_FROM = 150               # coordinates from which that is faster
DIRECTIONS_SECONDS = 600        # for the child to export it
MEMORY_SHARE = 0.4              # of the free memory, at most, for one configuration
DIRECTIONS, DIRECTIONS_SIZE = 32, 5_000_000     # at a time, at most, and times coordinates^2 for the memory: 16 at 543
MAX_FRAME_BYTES = int(os.environ.get("QMBL_MAX_FRAME_BYTES", 256 * 1024 * 1024))
NS_DESC = ("child process in its own user, mount, network and PID namespaces (unshare -rmnpf, capabilities dropped); "
           "the scorer's files read-only to it")


def directions_for(d: int) -> int:
    """How many directions at a time for d coordinates"""
    return min(DIRECTIONS, max(4, DIRECTIONS_SIZE // d ** 2))


def in_child() -> bool:
    return os.environ.get("QMBL_IN_CHILD") == "1"


def enabled() -> bool:
    """Load submitted states through a child process (the default)."""
    return os.environ.get("QMBL_ISOLATE", "1") != "0" and not in_child()


# ------------------------------------------------------------------ the child's namespaces

# Run inside the new namespaces: every path given becomes a read-only bind mount (the flags a user namespace may
# not drop, nosuid/nodev/noexec, are kept where the mount has them), then a private tmpfs on /dev/shm serves as
# HOME and TMPDIR, then the command runs. Any failure stops the child before it starts (fail closed).
_NS_SCRIPT = r'''
n=$1; shift
i=0
while [ "$i" -lt "$n" ]; do
  p=$1; shift; i=$((i+1))
  [ -e "$p" ] || continue
  mount --bind "$p" "$p" || { echo "qmbl child: cannot bind $p" >&2; exit 97; }
  ok=
  for extra in "" ",nosuid" ",nosuid,nodev" ",nosuid,nodev,noexec"; do
    if mount -o "remount,bind,ro$extra" "$p" 2>/dev/null; then ok=1; break; fi
  done
  [ -n "$ok" ] || { echo "qmbl child: cannot make $p read-only" >&2; exit 97; }
done
if [ -d /dev/shm ] && mount -t tmpfs -o mode=700 qmbl-child /dev/shm; then
  export HOME=/dev/shm TMPDIR=/dev/shm
fi
exec setpriv --inh-caps=-all --bounding-set=-all --ambient-caps=-all --no-new-privs "$@"
'''


def sandbox_wanted() -> bool:
    return os.environ.get("QMBL_CHILD_SANDBOX", "1") != "0"


@functools.lru_cache(maxsize=None)
def _unshare_problem() -> str | None:
    exe = shutil.which("unshare")
    if exe is None:
        return "unshare (util-linux) is not installed"
    if shutil.which("setpriv") is None:
        return "setpriv (util-linux) is not installed"
    try:
        r = subprocess.run([exe, "-rmnpf", "--mount-proc", "--kill-child", "sh", "-c", _NS_SCRIPT, "sh", "1",
                            str(ROOT), "true"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unshare failed: {exc}"
    if r.returncode != 0:
        return f"unshare -rmnpf failed (unprivileged user namespaces off?): {r.stderr.strip()[:300]}"
    return None


def default_read_only() -> list[str]:
    """What the child may read but never change: the verifier and its Python environment, the working directory."""
    return [str(ROOT), sys.prefix, sys.base_prefix, os.getcwd()]


def child_argv(cmd: list[str], read_only: list[str] | None = None) -> tuple[list[str], str]:
    """The command line that starts cmd as an isolated child, and a description of the isolation for the card."""
    if not sandbox_wanted():
        return cmd, "child process without namespaces (QMBL_CHILD_SANDBOX=0)"
    why = _unshare_problem()
    if why:
        raise RuntimeError(f"cannot isolate the submitted code: {why}. Set QMBL_CHILD_SANDBOX=0 only for code you "
                           "trust (the child then runs as a plain process).")
    ro = []
    for p in list(read_only or []) + default_read_only():
        if not p:
            continue
        q = str(pathlib.Path(p).resolve())
        if os.path.exists(q) and q not in ro:
            ro.append(q)
    ro.sort(key=len)                         # parents first
    return [shutil.which("unshare"), "-rmnpf", "--mount-proc", "--kill-child", "sh", "-c", _NS_SCRIPT, "sh",
            str(len(ro)), *ro, *cmd], NS_DESC


# ------------------------------------------------------------------ frames over pipes

def write_frame(f, b: bytes, err: bool = False):
    f.write(struct.pack("<q", -len(b) if err else len(b)) + b)
    f.flush()


def read_exact(f, n: int, proc=None) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        b = f.read(n - len(buf))
        if not b:
            rc = None if proc is None else proc.poll()
            raise RuntimeError(f"state child ended (exit {rc})")
        buf += b
    return bytes(buf)


def read_frame(f, proc=None, max_bytes: int | None = None) -> bytes:
    limit = MAX_FRAME_BYTES if max_bytes is None else max_bytes
    (n,) = struct.unpack("<q", read_exact(f, 8, proc))
    size = -n if n < 0 else n
    if size > limit:
        raise RuntimeError(f"state child sent oversized frame ({size} bytes, limit {limit})")
    if n < 0:
        raise RuntimeError("state child: " + read_exact(f, size, proc).decode(errors="replace"))
    return read_exact(f, size, proc)


class Child:
    """A child process (qrec_verify.hostproc) with two pipes, started isolated (child_argv)."""

    def __init__(self, kind: str, target: str, params: str | None, init: dict, read_only: list[str] | None = None,
                 env: dict | None = None):
        e = dict(os.environ)
        e["PYTHONPATH"] = str(ROOT) + os.pathsep + e.get("PYTHONPATH", "")
        e["QMBL_IN_CHILD"] = "1"
        e.update(env or {})
        # Own pipes, not stdin/stdout: Julia's runtime switches fds 0-2 to non-blocking mode.
        r_req, w_req = os.pipe()
        r_res, w_res = os.pipe()
        cmd = [sys.executable, "-m", "qrec_verify.hostproc", kind, target, params or "", str(r_req), str(w_res)]
        argv, self.isolation = child_argv(cmd, read_only)
        self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=sys.stderr, env=e,
                                     pass_fds=(r_req, w_res))
        os.close(r_req)
        os.close(w_res)
        self.w = os.fdopen(w_req, "wb")
        self.r = os.fdopen(r_res, "rb")
        write_frame(self.w, json.dumps(init).encode())

    def frame(self) -> bytes:
        return read_frame(self.r, self.proc)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.w.write(struct.pack("<qq", -1, 0))
                self.w.close()
                self.proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                self.proc.kill()
                self.proc.wait(timeout=30)


class HostChild:
    """A host function `fn(x int8 (n, d)) -> complex128 (n,)` served by a Child (torch, python, c, julia)."""

    def __init__(self, kind: str, target: str, params: str | None, inst: dict, read_only=None):
        self.child = Child(kind, target, params, {"instance": inst}, read_only)
        self.isolation = self.child.isolation
        msg = self.child.frame()
        if not msg.startswith(b"ready"):
            raise RuntimeError(f"{kind} state {target}: the child did not start: {msg.decode(errors='replace')}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n, d = x.shape
        self.child.w.write(struct.pack("<qq", n, d) + np.ascontiguousarray(x, dtype=np.int8).tobytes())
        self.child.w.flush()
        r = np.frombuffer(self.child.frame(), dtype=np.complex128).copy()
        if r.shape != (n,):
            raise RuntimeError(f"state child answered {r.shape} values for {n} configurations")
        return r

    def close(self):
        self.child.close()


# ------------------------------------------------------------------ exported states (flax, JAX)

def export_platform() -> str:
    """The jax.export platform name of the scorer's default device."""
    import jax
    p = jax.devices()[0].platform
    return {"gpu": "cuda"}.get(p, p)


def allowed_custom_calls() -> set[str]:
    from jax._src.export import _export as E
    return set(getattr(E, "_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE", ())) | {"shape_assertion"}


def custom_calls(exp) -> set[str]:
    text = exp.mlir_module()
    return set(re.findall(r"custom_call\s*@([\w.$-]+)", text)) | \
        set(re.findall(r'call_target_name\s*=\s*"([^"]+)"', text))


_WARM = [False]


def register_linalg_targets():
    """Run JAX's linear algebra once in this process (tiny matrices, real and complex). An exported module that calls
    LAPACK or cuSOLVER (a determinant, a solve) needs those custom-call targets registered, which jaxlib does
    lazily on first use; lowering such a module before that crashes jaxlib 0.8 (a segfault in make_ir_context)."""
    if _WARM[0]:
        return
    import jax.numpy as jnp
    for dt in (jnp.float64, jnp.complex128):
        a = jnp.eye(3, dtype=dt) * 2 + jnp.ones((3, 3), dt) * 0.1
        for f in (jnp.linalg.slogdet, jnp.linalg.det, jnp.linalg.inv, lambda m: jnp.linalg.solve(m, m[:, 0]),
                  jnp.linalg.qr, jnp.linalg.eigh, jnp.linalg.svd, jnp.linalg.cholesky, jnp.linalg.eig,
                  lambda m: jnp.linalg.lstsq(m, m[:, 0])):
            try:
                jax_out = f(a)
                __import__("jax").block_until_ready(jax_out)
            except Exception:  # noqa: BLE001  (eig has no GPU kernel, for one)
                pass
    _WARM[0] = True


def check_exported(exp, platform: str, vjp_order: int, what: str):
    """An artefact the child sent: only JAX's stable custom calls (so no host callback, which would run Python),
    one device, the scorer's platform, no disabled safety checks; the same for its derivatives."""
    allowed = allowed_custom_calls()
    e = exp
    for k in range(vjp_order + 1):
        bad = custom_calls(e) - allowed
        if bad:
            raise ValueError(f"{what}: the exported function calls {sorted(bad)}, which are not among JAX's stable "
                             "custom calls (a host callback would run Python in the scorer); not accepted")
        if getattr(e, "disabled_safety_checks", ()):
            raise ValueError(f"{what}: exported with disabled safety checks")
        if getattr(e, "nr_devices", 1) != 1:
            raise ValueError(f"{what}: exported for {e.nr_devices} devices")
        if platform not in e.platforms:
            raise ValueError(f"{what}: exported for {e.platforms}, the scorer runs on {platform}")
        if k < vjp_order:
            e = e.vjp()


class ExportedLogPsi:
    """log psi from an Exported f(variables, x (b, d) float64) -> (b,) complex128. Hashed by identity (it is a
    static field of the flax module). `rowwise_vmap` gives it a batching rule (fold any vmap dimension into the
    batch), which NetKet's local estimators need; the continuous-space path never vmaps it and differentiates it
    in reverse mode only (exported functions have no forward mode)."""

    def __init__(self, exp, n_dof: int, fixed: int | None, rowwise_vmap: bool, buf=None):
        import jax
        import jax.numpy as jnp
        self.exp, self.n_dof, self.fixed = exp, int(n_dof), fixed
        self.second = None      # SecondDerivatives of the same function, if the child sent them and they passed check_second
        self.buf = buf          # the serialised bytes: the deserialised artefact reads from them, so they stay alive
        d = self.n_dof

        def call(v, x2):
            if self.fixed is None:
                return exp.call(v, x2)
            n = x2.shape[0]
            k = -(-n // self.fixed)
            pad = k * self.fixed - n
            xp = jnp.concatenate([x2, jnp.broadcast_to(x2[:1], (pad, d))]) if pad else x2
            y = jax.lax.map(lambda c: exp.call(v, c), xp.reshape(k, self.fixed, d))
            return y.reshape(-1)[:n]

        if rowwise_vmap:
            call = jax.custom_batching.custom_vmap(call)

            @call.def_vmap
            def _rule(axis_size, in_batched, v, x2):
                vb, _ = in_batched
                if any(jax.tree_util.tree_leaves(vb)):
                    raise NotImplementedError("vmap over the variables of an exported state")
                return call(v, x2.reshape(-1, d)).reshape(axis_size, -1), True
        self._call = call

    def __call__(self, variables, x):
        import jax.numpy as jnp
        lead = x.shape[:-1]
        y = self._call(variables, jnp.reshape(jnp.asarray(x), (-1, self.n_dof)).astype(jnp.float64))
        return y.reshape(lead)


class SecondDerivatives:
    """The child's second export for a state in continuous space: (variables, x (d,), t (k, d)) -> 1 + d complex numbers,
    sum_i t_i H t_i for the Hessian H of log psi at x, and its gradient. The part all directions share is evaluated once and k
    directions go through the rest together, where 'revrev' evaluates everything again for each. These are the state's own
    derivative rules, as in the first export: no more and no less trusted, and held to the same finite differences of psi."""

    def __init__(self, blob: bytes, platform: str, n_dof: int, k: int, what: str):
        from jax import export
        if type(k) is not int or not 1 <= k <= DIRECTIONS:
            raise ValueError(f"{what}: {k!r} directions at a time")
        self.buf = bytearray(blob)
        self.exp = export.deserialize(self.buf)
        check_exported(self.exp, platform, 0, f"{what}, second derivatives")
        self.n_dof, self.k = int(n_dof), k
        shape = lambda avals: [(tuple(a.shape), str(a.dtype)) for a in avals]     # noqa: E731
        d = self.n_dof
        if shape(self.exp.in_avals)[-2:] != [((d,), "float64"), ((k, d), "float64")] or \
                shape(self.exp.out_avals) != [((1 + d,), "complex128")]:
            raise ValueError(f"{what}: second derivatives of another shape")

    def along(self, variables, x, t):
        """x (d,), t (k, d)"""
        y = self.exp.call(variables, x, t)
        return y[0], y[1:]

    def laplacian(self, variables, x):
        """x (b, d) -> the Laplacian and the gradient of log psi, both complex. One row after another, so that memory doesn't
        grow with b"""
        import jax
        import jax.numpy as jnp
        d, k = self.n_dof, self.k
        if x.shape[-1] != d:
            raise ValueError(f"expected {d} coordinates")

        def row(y):
            def some(c):
                return self.along(variables, y, jax.nn.one_hot(c, d, dtype=y.dtype))     # columns past the last are zero
            h, g = jax.lax.map(some, jnp.arange(-(-d // k) * k).reshape(-1, k))
            return h.sum(0), g[0]
        return jax.lax.map(row, x)


def check_second(fn, variables, inst, rtol: float = 1e-9) -> float:
    """fn.second against reverse over reverse of the first export at a few configurations, with another random direction in every
    place. Each sum of t H t has to agree relative to the lengths of the H t, and each component of the gradient relative to
    its own size or that of a typical one. Raises ValueError where they differ or where the free memory is too small.
    Returns the largest relative difference."""
    import jax
    import jax.numpy as jnp

    from .rowbatch import free_memory
    d, k = fn.n_dof, fn.second.k
    x = jnp.asarray(_configurations(inst, d))
    t = np.random.default_rng(20261231).normal(size=(len(x), k, d))
    t = jnp.asarray(t / np.linalg.norm(t, axis=-1, keepdims=True))
    second = jax.jit(lambda y, u: fn.second.along(variables, y, u)).lower(x[0], t[0]).compile()
    try:
        need, free = second.memory_analysis().temp_size_in_bytes, free_memory()
    except (AttributeError, NotImplementedError, TypeError):
        need = free = None
    if need is not None and free is not None and need > MEMORY_SHARE * free:
        raise ValueError(f"it needs {need / 1e9:.1f} GB for one configuration, {free / 1e9:.1f} are free")

    def grads(y):
        ones = jnp.ones(y.shape[0])
        return tuple(jax.vjp(lambda z: part(fn(variables, z)), y)[1](ones)[0] for part in (jnp.real, jnp.imag))

    @jax.jit
    def reference(y, u):                                # u (rows, k, d): sum of t H t and of the lengths of H t, the gradient
        (gr, gi), pull = jax.vjp(grads, y)
        zero = jnp.zeros_like(y)

        def one(j):
            w = u[:, j]
            h = pull((w, zero))[0] + 1j * pull((zero, w))[0]
            return (h * w).sum(-1), jnp.linalg.norm(h, axis=-1)
        h, size = jax.lax.map(one, jnp.arange(k))
        return h.sum(0), size.sum(0), gr + 1j * gi
    want, size, slope = (np.asarray(a) for a in reference(x, t))
    worst = 0.0
    for i in range(len(x)):
        h, g = (np.asarray(a) for a in second(x[i], t[i]))
        off = _apart(h, g, want[i], size[i], slope[i])
        if not off <= rtol:
            raise ValueError(f"the second export differs from the first by {off:.2g}")
        worst = max(worst, float(off))
    return worst


def _apart(h, g, want, size, slope) -> float:
    """The largest relative difference between a sum of t H t and a gradient (h, g) and the reference (want, slope). size: the
    summed lengths of the H t. ValueError where a number, or a scale made from them, is not finite."""
    with np.errstate(all="ignore"):
        length = np.abs(slope)
        top = max(float(length.max()), 1e-300)
        typical = top * np.sqrt(np.mean((length / top) ** 2))       # no square of a large number on its own
        errors = np.append(np.abs(g - slope) / np.maximum(np.maximum(length, typical), 1e-300), abs(h - want) / max(size, 1e-300))
    if not all(np.isfinite(a).all() for a in (h, g, want, size, slope, typical, errors)):
        raise ValueError("derivatives that are not finite")
    return float(errors.max())


def _configurations(inst, d: int) -> np.ndarray:
    """Configurations to compare exports at. A gas: uniform in its cell. A solid: also gathered near its protons. Bound electrons:
    spread by a bohr or two around the nuclei, or the centre of a dot, and gathered within a tenth of that"""
    from . import instance as I
    rng = np.random.default_rng(20261231)
    if inst["model"] in I.HEG_MODELS or inst["model"] in I.SOLID_MODELS:
        from . import continuum as CT, solids
        solid = inst["model"] in I.SOLID_MODELS
        cell = solids.solid_of(inst) if solid else CT.cell_from_instance(inst)
        x = rng.uniform(size=(2, cell.n, cell.dim)) @ cell.A
        if solid:
            x[1] = cell.protons[rng.integers(len(cell.protons), size=cell.n)] + 0.15 * rng.normal(size=(cell.n, 3))
        return x.reshape(2, d)
    if inst["model"] == "QDot2D":
        return rng.normal(size=(3, d)) * np.array([[1.5], [0.7], [0.15]]) * max(d // 2, 1) ** 0.5
    from . import atoms, molecule
    nuclei = np.asarray((atoms if I.in_space(inst) else molecule).molecule_of(inst).atoms)
    x = rng.normal(size=(3, d // 3, 3)) * np.array([2.0, 0.8, 0.15])[:, None, None]
    return (x + nuclei[rng.integers(len(nuclei), size=(3, d // 3))]).reshape(3, d)


def frame_within(child, seconds: float) -> bytes:
    """The next frame of a child, or RuntimeError after `seconds`. The child is then ended."""
    import threading
    got = []

    def read():
        try:
            got.append(child.frame())
        except Exception as exc:  # noqa: BLE001
            got.append(exc)
    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(seconds)
    if not got:
        child.proc.kill()
        thread.join(30)
        raise RuntimeError(f"no answer within {seconds:.0f} s")
    if isinstance(got[0], Exception):
        raise RuntimeError(str(got[0])[:300])
    return got[0]


def _exported_module():
    import flax
    import flax.linen as nn

    class ExportedState(nn.Module):
        """A state handed back by the child as a jax.export artefact; its variables are the scorer's."""
        fn: Any
        exported = True

        @nn.compact
        def __call__(self, x):
            return self.fn(flax.core.unfreeze(self.variables), x)

    return ExportedState


def _npz_bytes(leaves) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, *[np.asarray(a) for a in leaves])
    return buf.getvalue()


def _npz_leaves(b: bytes) -> list:
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return [np.asarray(z[f"arr_{i}"]) for i in range(len(z.files))]


def load_exported(kind: str, rest: str, params: str | None, inst: dict, *, kernel: str | None,
                  read_only: list[str] | None, parent_variables=None):
    """A flax or JAX state through a child: (model, variables, kernel_fn or None, info dict).
    parent_variables(header): the scorer's own reading of the parameter file, or None when only the state's own
    load_params can read it (then the child's values are used)."""
    import jax
    from jax import export
    from . import external as EX
    plat = export_platform()
    cont = EX.continuous(inst)
    init = {"instance": inst, "kernel": kernel, "platform": plat, "continuous": cont,
            "directions": directions_for(EX.n_dof(inst))
            if cont and SHARED_DERIVATIVES and EX.n_dof(inst) >= SHARED_FROM else 0}
    env = {"JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}   # the child only traces
    child = Child("export", f"{kind}:{rest}", params, init, read_only, env)
    try:
        head = json.loads(child.frame())
        blob = child.frame()
        kblob = child.frame() if head["kernel"] else None
        leaves = _npz_leaves(child.frame())
        # The state is complete here. Whatever happens to the second derivatives, it stays loadable.
        directions, dblob = {}, None
        if init["directions"]:
            try:
                directions = json.loads(frame_within(child, DIRECTIONS_SECONDS))
                if directions.get("directions"):
                    dblob = frame_within(child, DIRECTIONS_SECONDS)
            except (RuntimeError, ValueError) as exc:
                directions = {"error": f"the child failed on them: {exc}"}
    finally:
        child.close()
    order = 2 if cont else 0
    register_linalg_targets()
    buf = bytearray(blob)
    exp = export.deserialize(buf)
    check_exported(exp, plat, order, f"{kind} state {rest}")
    var_def = exp.in_tree.children()[0].children()[0]
    variables = None if parent_variables is None else parent_variables(head)
    if variables is None:
        variables = jax.tree_util.tree_unflatten(var_def, leaves)
        source = "the state's load_params, in the child"
    else:
        mine = jax.tree_util.tree_leaves(variables)
        if jax.tree_util.tree_structure(variables) != var_def or len(mine) != len(leaves) or not all(
                np.asarray(a).dtype == b.dtype and np.array_equal(np.asarray(a), b) for a, b in zip(mine, leaves)):
            raise ValueError(f"{kind} state {rest}: the variables the state was built with differ from the parameter "
                             "file as the scorer reads it")
        source = "the parameter file, read by the scorer"
    d = EX.n_dof(inst)
    fn = ExportedLogPsi(exp, d, head.get("fixed"), rowwise_vmap=not cont, buf=buf)
    model = _exported_module()(fn=fn)
    shared = None
    if init["directions"]:
        shared = {"used": False, "why_not": directions.get("error") or "the child sent none"}
        if dblob is not None:
            try:
                fn.second = SecondDerivatives(dblob, plat, d, init["directions"], f"{kind} state {rest}")
                shared = {"used": True, "directions": fn.second.k,
                          "largest_difference": check_second(fn, variables, inst)}
            except (ValueError, TypeError, RuntimeError, NotImplementedError, MemoryError) as exc:
                fn.second = None
                shared["why_not"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    kern = None
    if kblob is not None:
        kbuf = bytearray(kblob)
        kexp = export.deserialize(kbuf)
        check_exported(kexp, plat, 0, f"kernel {kernel}")
        kfn = ExportedLogPsi(kexp, d, head.get("kernel_fixed"), rowwise_vmap=False, buf=kbuf)

        def kern(v, x):
            import flax
            return kfn(flax.core.unfreeze(v), x)
    info = {"isolation": child.isolation, "transport": "jax.export (StableHLO)"
            + (f", fixed batch {head['fixed']}" if head.get("fixed") else ", symbolic batch")
            + (", derivatives to second order (reverse mode)" if cont else ""),
            "variables_from": source}
    if shared is not None:
        info["shared_derivatives"] = shared
    if head.get("symbolic_error"):
        info["symbolic_batch_error"] = head["symbolic_error"]
    return model, variables, kern, info


# ------------------------------------------------------------------ the child's side of an export

def serve_export(kind_rest: str, params: str | None, init: dict, out) -> None:
    """In the child: import the state, export f(variables, x) (and the kernel), send header, artefacts, leaves."""
    import jax
    import jax.numpy as jnp
    from jax import export
    jax.config.update("jax_enable_x64", True)
    from . import continuum as CT, external as EX
    inst = init["instance"]
    cont = bool(init["continuous"])
    st = EX.load_state(kind_rest, params, inst)          # in this process: the child may run the entrant's code
    if cont:
        native = jnp.float64
    else:
        from . import score as SC
        native = SC.sample_dtype(inst)
    model = st.model
    variables = jax.tree_util.tree_map(jnp.asarray, _unfreeze(st.variables))
    d = EX.n_dof(inst)

    def f(v, x):
        y = model.apply(v, x.astype(native))
        return CT.as_logpsi(y).reshape(x.shape[0]) if cont else jnp.asarray(y).astype(jnp.complex128).reshape(x.shape[0])

    vspec = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), variables)
    plats = [init["platform"]]
    head = {"fixed": None, "kernel": bool(init.get("kernel")), "load_params": bool(st.info.get("load_params"))}

    def do_export(fun):
        try:
            (b,) = export.symbolic_shape("b")
            return export.export(jax.jit(fun), platforms=plats)(vspec, jax.ShapeDtypeStruct((b, d), jnp.float64)), None, None
        except Exception as exc:  # noqa: BLE001  (a state that needs a concrete batch)
            e = export.export(jax.jit(fun), platforms=plats)(vspec, jax.ShapeDtypeStruct((FIXED_BATCH, d), jnp.float64))
            return e, FIXED_BATCH, f"{type(exc).__name__}: {str(exc)[:300]}"

    exp, head["fixed"], err = do_export(f)
    if err:
        head["symbolic_error"] = err
    blobs = [exp.serialize(vjp_order=2 if cont else 0)]
    if init.get("kernel"):
        from . import score as SC
        k = SC.make_kernel(init["kernel"], model, inst)
        kexp, head["kernel_fixed"], _ = do_export(lambda v, x: jnp.asarray(k(v, x.astype(native))).reshape(x.shape[0]))
        blobs.append(kexp.serialize(vjp_order=0))
    write_frame(out, json.dumps(head).encode())
    for b in blobs:
        write_frame(out, bytes(b))
    write_frame(out, _npz_bytes(jax.tree_util.tree_leaves(variables)))
    if init.get("directions"):
        out.flush()
        try:                                            # if memory runs out from here on, this process goes first
            pathlib.Path("/proc/self/oom_score_adj").write_text("1000")
        except OSError:
            pass
        _serve_second(f, vspec, d, int(init["directions"]), plats, out)
    st.close()


def _serve_second(f, vspec, d, k, plats, out):
    """In the child: the second derivatives along k directions, forward over reverse, or why they can't be had"""
    import jax
    import jax.numpy as jnp
    from jax import export

    def second(v, x, t):
        def grads(y):
            return tuple(jax.grad(lambda z: part(f(v, z[None])[0]))(y) for part in (jnp.real, jnp.imag))
        (gr, gi), along = jax.linearize(grads, x)
        hr, hi = jax.vmap(along)(t)
        return jnp.concatenate([(jnp.vdot(hr, t) + 1j * jnp.vdot(hi, t))[None], gr + 1j * gi])
    try:
        dexp = export.export(jax.jit(second), platforms=plats)(
            vspec, jax.ShapeDtypeStruct((d,), jnp.float64), jax.ShapeDtypeStruct((k, d), jnp.float64))
        blob = bytes(dexp.serialize(vjp_order=0))
    except Exception as exc:  # noqa: BLE001  (no forward or no reverse rule somewhere: the first export serves)
        write_frame(out, json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}).encode())
        return
    write_frame(out, json.dumps({"directions": k}).encode())
    write_frame(out, blob)


def _unfreeze(v):
    try:
        import flax
        return flax.core.unfreeze(v)
    except Exception:  # noqa: BLE001
        return v
