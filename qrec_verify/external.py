"""States from any framework.

The scorer (`score.py`) samples and measures a flax module. A state written in another framework
reaches it through one of two wrappers, so the samplers, the estimator and the gates stay the same
for every entry:

- a host function `logpsi(x) -> log psi(x)` (numpy in, numpy out), called from inside the compiled
  sampler through `jax.pure_callback` (`HostState`). PyTorch, Julia, C/C++ and plain Python states
  use this path.
- a pure JAX function `apply_fn(params, x)` with its parameter tree, traced and compiled like a flax
  module (`JaxFunctionState`). JAX states without flax (Equinox, Haiku, plain functions) use it.

The host contract, the same for every adapter:
- `x` is an `int8` array of shape `(n_conf, n_dof)`, C order, one configuration per row, in the
  verifier's convention (README.md, "Conventions"): spins +1/-1 per site, fermions 0/1 per
  orbital in NetKet's `SpinOrbitalFermions` order. `n_dof` is the number of sites for spin models
  and twice that for Hubbard models.
- the return value is `log psi(x)` as `complex128` of shape `(n_conf,)` (a real result is taken as
  a positive amplitude). The phase is read modulo 2 pi.
- the function may be called many times with up to `chunk` configurations; it must be
  deterministic and must not keep state between calls.

State specs (`op_verify.py --state`):

    file.py:build_model                    flax (the default; also `flax:file.py:build_model`)
    torch:file.py:NAME     --params x.pt   NAME(instance) or NAME() returns a torch.nn.Module
    jax:file.py:NAME       --params x.npz  NAME(instance) or NAME() returns apply_fn(params, x)
    julia:file.jl         [--params P]     the file defines logpsi(x::Matrix{Int8})::Vector{ComplexF64}
    c:libstate.so         [--params P]     the library exports logpsi (adapters/qmbl_state.h)
    python:file.py:NAME   [--params P]     NAME(params_path) or NAME(params_path, instance) returns logpsi

Since v1.12 every submitted state runs in a child process (isolate.py): a flax or JAX state comes back as a
jax.export artefact, the others serve log psi over a pipe. QMBL_ISOLATE=0 loads it in this process (tests).
"""

from __future__ import annotations

import hashlib
import inspect
import os
import pathlib
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

KINDS = ("flax", "torch", "jax", "julia", "c", "python", "det")     # det: v1.10, hydrogen in a Gaussian basis
HOST_KINDS = ("torch", "julia", "c", "python")
DEFAULT_CHUNK = 8192
STATE_COLLECTION = "qmbl_state"        # holds the sha256 of the state's files, so state_hash differs per state


# ------------------------------------------------------------------ spec

def parse_spec(spec: str) -> tuple[str, str]:
    """'torch:model.py:Net' -> ('torch', 'model.py:Net'); 'model.py:build_model' -> ('flax', ...)."""
    head, sep, rest = spec.partition(":")
    if sep and head in KINDS:
        return head, rest
    return "flax", spec


def n_dof(inst: dict) -> int:
    """Length of one configuration: sites for spin models, 2 x sites (orbitals) for Hubbard."""
    from . import instance as I
    n = int(inst["n_sites"])
    if inst["model"] in I.HEG_MODELS:
        return n * (2 if inst["model"] == "HEG2D" else 3)   # electron coordinates
    if inst["model"] == "QDot2D":                           # (v1.15) electron coordinates in the plane
        return 2 * n
    if inst["model"] in I.SOLID_MODELS:                     # electron coordinates in a periodic cell
        return 3 * n
    if inst["model"] in I.ATOM_MODELS:                      # electron coordinates in space
        from . import atoms
        return 3 * atoms.molecule_of(inst).n
    if inst["model"] in I.BOSON_MODELS:                     # occupations of electrons, then phonons, or of bosons
        from . import bosons
        return bosons.n_dof(inst)
    if inst["model"] == "Impurity":                         # (v1.9) 2 x (impurity + bath orbitals)
        from . import impurity
        p = impurity.read(impurity.file_for(inst))
        return 2 * p["M"] * (1 + p["Nb"])
    if inst["model"] in ("Hchain", "Hsheet"):               # (v1.9) 2 x the Gaussian basis' orbitals
        from . import chem, molecule
        if molecule.is_continuum_hydrogen(inst):            # (v1.10) basis none: electron coordinates
            return 3 * n
        return 2 * chem.n_orbitals(inst)
    return n if inst["model"] in I.SPIN_MODELS else 2 * n


def files_sha256(paths) -> np.ndarray:
    """sha256 over the bytes of the state's files (code and parameters), as 32 uint8."""
    h = hashlib.sha256()
    for p in paths:
        if p is None:
            continue
        p = pathlib.Path(p)
        h.update(p.name.encode() + b"\0")
        h.update(p.read_bytes())
    return np.frombuffer(h.digest(), dtype=np.uint8).copy()


def wants_argument(f: Callable) -> bool:
    """True when f has a positional parameter without a default (then it gets the instance)."""
    try:
        ps = inspect.signature(f).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.default is inspect.Parameter.empty and
               p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)


def n_positional(f: Callable) -> int:
    try:
        ps = inspect.signature(f).parameters.values()
    except (TypeError, ValueError):
        return 0
    return sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)


# ------------------------------------------------------------------ host functions

class HostLogPsi:
    """A host function `fn(x int8 (n, d)) -> complex128 (n,)`, made safe to call from the sampler:
    any leading batch shape, chunks of at most `chunk` configurations, one call at a time, output
    shape and dtype checked. Hashed by identity (it is a static field of the flax module)."""

    def __init__(self, fn: Callable, n_dof: int, chunk: int = DEFAULT_CHUNK, name: str = "",
                 close: Callable | None = None):
        self.fn, self.n_dof, self.chunk, self.name = fn, int(n_dof), int(chunk), name
        self._lock = threading.Lock()
        self._close = close
        self.n_calls = 0
        self.n_configs = 0

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x)
        lead = x.shape[:-1]
        if x.shape[-1] != self.n_dof:
            raise ValueError(f"{self.name}: configurations of length {x.shape[-1]}, expected {self.n_dof}")
        x = x.reshape(-1, self.n_dof)
        # np.rint takes integer occupations through floating point, slowly (int8: float16) and without effect
        flat = np.ascontiguousarray((x if x.dtype.kind in "iub" else np.rint(x)).astype(np.int8))
        out = np.empty(flat.shape[0], dtype=np.complex128)
        with self._lock:
            for k in range(0, flat.shape[0], self.chunk):
                part = flat[k:k + self.chunk]
                r = np.asarray(self.fn(part))
                if r.shape != (part.shape[0],):
                    raise ValueError(f"{self.name}: logpsi returned shape {r.shape} for {part.shape[0]} "
                                     "configurations, expected (n_conf,)")
                out[k:k + part.shape[0]] = r
                self.n_calls += 1
            self.n_configs += flat.shape[0]
        return out.reshape(lead)

    def close(self):
        if self._close is not None:
            self._close()
            self._close = None


class SpinEnergyHost:
    """Evaluate consecutive identical C inputs once within a NetKet energy callback.

    Keep no cache across callbacks. The original model handles all proposals,
    repeat tests, sampled amplitudes and independent local-energy checks.

    With check=True the first callback with repeated rows also evaluates every row as usual. If one value differs in
    any bit, `fallback` says so and this and all later callbacks use the ordinary evaluation.
    """

    def __init__(self, host, check=False):
        if not isinstance(host, HostLogPsi) or not host.name.startswith("c:"):
            raise ValueError("spin energy deduplication needs a C host")
        self.host = host
        self.work = dict(calls=0, requested=0, evaluated=0)
        self.fallback = None
        self._check = check
        self._lock = threading.Lock()

    def __call__(self, x):
        x = np.asarray(x)
        flat = x.reshape(-1, self.host.n_dof)
        if (x.shape[-1] != self.host.n_dof or not len(flat)
                or not np.all((flat == 1) | (flat == -1))):
            raise ValueError("invalid C host spin energy inputs")
        first = np.r_[True, np.any(flat[1:] != flat[:-1], axis=1)]
        with self._lock:                                   # calls can overlap, the check must end before the next one
            if self.fallback is not None:
                first[:] = True
            values = self.host(flat[first])
            if self._check and not first.all():
                self._check = False
                full, spread = self.host(flat), values[np.cumsum(first)-1]
                if not np.array_equal(full, spread, equal_nan=True):
                    self.fallback = f"first repeated rows: {int(np.sum(full != spread))} of {len(full)} log psi differ"
                    first[:] = True
                    values = full
            self.work["calls"] += 1
            self.work["requested"] += len(flat)
            self.work["evaluated"] += len(values)
        # Restore all multiplicities and order before NetKet sees a log psi.
        return values[np.cumsum(first)-1].reshape(x.shape[:-1])


def _host_module():
    import flax.linen as nn
    import jax
    import jax.numpy as jnp

    class HostState(nn.Module):
        """log psi from a host function, through jax.pure_callback (vectorised: one host call per
        batch, any vmap dimensions folded into the batch)."""
        host: Any

        @nn.compact
        def __call__(self, x):
            out = jax.ShapeDtypeStruct(x.shape[:-1], jnp.complex128)
            return jax.pure_callback(self.host, out, x, vmap_method="broadcast_all")

    return HostState


def _jax_module(continuous: bool = False):
    import flax.linen as nn
    import jax.numpy as jnp

    class JaxFunctionState(nn.Module):
        """log psi = apply_fn(params, x) with a parameter tree stored as the variable params/tree."""
        apply_fn: Callable

        @nn.compact
        def __call__(self, x):
            p = self.get_variable("params", "tree")
            lead = x.shape[:-1]
            if continuous:   # electron positions (float64); output log psi or (sign, log|psi|)
                from .continuum import as_logpsi
                y = as_logpsi(self.apply_fn(p, jnp.asarray(x).reshape(-1, x.shape[-1])))
                return y.reshape(lead)
            y = self.apply_fn(p, jnp.asarray(x).reshape(-1, x.shape[-1]).astype(jnp.int8))
            return jnp.asarray(y).reshape(lead).astype(jnp.complex128)

    return JaxFunctionState


# ------------------------------------------------------------------ loaded state

@dataclass
class LoadedState:
    kind: str
    model: Any                       # flax module
    variables: dict
    host: HostLogPsi | None = None
    files: list = field(default_factory=list)
    kernel: Any = None               # (v1.10) the verifier's own local-energy kernel for this state, if any
    info: dict = field(default_factory=dict)   # (v1.12) how the state reached the scorer (isolate.py)

    def close(self):
        if self.host is not None:
            self.host.close()


def continuous(inst: dict) -> bool:
    """A state of electron positions: the electron gas, (v1.10) hydrogen with basis none or (v1.15) a quantum dot."""
    from . import instance as I, molecule
    return inst["model"] in I.HEG_MODELS or inst["model"] == "QDot2D" or inst["model"] in I.ATOM_MODELS | I.SOLID_MODELS or molecule.is_continuum_hydrogen(inst)


def load_state(spec: str, params: str | None, inst: dict, *, chunk: int | None = None, kernel: str | None = None,
               read_only: list | None = None) -> LoadedState:
    """Any state spec -> a flax module and its variables, ready for score.evaluate. `kernel` (flax only): a
    local-energy kernel file.py:factory, built where the state is (v1.12: in the child). `read_only`: further
    paths the child may not change (isolate.child_argv)."""
    from . import isolate as ISO
    from . import score as SC
    kind, rest = parse_spec(spec)
    chunk = chunk or int(os.environ.get("QMBL_HOST_CHUNK", DEFAULT_CHUNK))
    d = n_dof(inst)
    if continuous(inst) and kind not in ("flax", "jax"):
        raise ValueError("a state in continuous space (electron gas, hydrogen with basis none, quantum dot) must be a flax module "
                         "or a JAX function: the kinetic energy needs derivatives of log psi, which a host state does "
                         "not provide")
    if kernel and kind != "flax":
        raise ValueError("a local-energy kernel (--kernel) goes with a flax state only")
    if kind == "det":                                        # (v1.10) det:FILE.npz, hydrogen in a Gaussian basis
        return _load_det(rest, inst)                         # the verifier's own code: no child needed
    isolate = ISO.enabled()
    if kind in ("flax", "jax") and isolate:
        if kind == "flax" and not params:
            raise ValueError("a flax state needs --params (msgpack)")
        files = [_file_and_name(rest)[0]] + ([params] if params else [])

        def mine(head):
            if kind == "flax":
                return SC.load_variables(params)
            if head.get("load_params"):
                return None                                  # only the state's own load_params reads its file
            return {"params": {"tree": _read_tree(params)}}
        model, variables, kern, info = ISO.load_exported(kind, rest, params, inst, kernel=kernel,
                                                         read_only=_ro(read_only, files), parent_variables=mine)
        return LoadedState(kind, model, variables, files=files, kernel=kern, info=info)
    if kind == "flax":
        if not params:
            raise ValueError("a flax state needs --params (msgpack)")
        model = SC.build_model(rest, inst)
        return LoadedState("flax", model, SC.load_variables(params), files=[params],
                           kernel=SC.make_kernel(kernel, model, inst) if kernel else None,
                           info={"isolation": "none: loaded in the scorer's process (QMBL_ISOLATE=0 or a child)"})
    if kind == "jax":
        return _load_jax(rest, params, inst)
    if isolate or kind == "julia":                           # Julia always had a process of its own
        files = [str(pathlib.Path(rest if kind in ("c", "julia") else _file_and_name(rest)[0]).resolve())] + \
            ([params] if params else [])
        target = files[0] if kind in ("c", "julia") else str(pathlib.Path(_file_and_name(rest)[0]).resolve()) + \
            ":" + _file_and_name(rest)[1]
        w = ISO.HostChild(kind, target, None if params is None else str(pathlib.Path(params).resolve()), inst,
                          read_only=_ro(read_only, files))
        fn, close, info = w, w.close, {"isolation": w.isolation, "transport": "log psi over a pipe"}
    else:
        if kind == "torch":
            fn, files, close = _torch_host(rest, params, inst)
        elif kind == "c":
            fn, files, close = _c_host(rest, params)
        elif kind == "python":
            fn, files, close = _python_host(rest, params, inst)
        else:                                                # pragma: no cover
            raise ValueError(kind)
        info = {"isolation": "none: loaded in the scorer's process (QMBL_ISOLATE=0 or a child)"}
    host = HostLogPsi(fn, d, chunk, name=f"{kind}:{rest}", close=close)
    model = _host_module()(host=host)
    variables = {"params": {}, STATE_COLLECTION: {"sha256": files_sha256(files)}}
    return LoadedState(kind, model, variables, host=host, files=files, info=info)


def _ro(extra, files) -> list:
    """Read-only paths for the child: the caller's, and the directories of the state's files."""
    return list(extra or []) + [str(pathlib.Path(f).resolve().parent) for f in files if f]


def _read_tree(params: str | None):
    """A JAX state's parameter file as the scorer reads it (npz or msgpack; never pickle)."""
    import jax
    import jax.numpy as jnp
    if params is None:
        raise ValueError("a jax state needs --params (.npz or .msgpack), or load_params(path) in its file")
    if params.endswith(".npz"):
        tree = load_npz_tree(params)
    else:
        import flax
        tree = flax.serialization.msgpack_restore(pathlib.Path(params).read_bytes())
    return jax.tree_util.tree_map(jnp.asarray, tree)


def _load_det(path: str, inst: dict) -> LoadedState:
    """A determinant state (chem_large.load_det_state) on a Gaussian-basis hydrogen instance: the module, and the
    verifier's determinant kernel on the instance's factorised integrals."""
    from . import chem, chem_large, score as SC
    from . import hamiltonians as Hm
    if not chem.is_chem(inst):
        raise ValueError("a det: state (orbital matrices in the Loewdin orbitals) needs a hydrogen instance in a "
                         "Gaussian basis")
    st = chem_large.load_det_state(path, inst)
    system = Hm.build(inst)
    n, nu, nd = system.n_sites, system.meta["n_up"], system.meta["n_dn"]
    if st["phi_dn"].shape != (n, nd) or st["phi_up"].shape != (n, nu):
        raise ValueError(f"det state: phi_dn {st['phi_dn'].shape}, phi_up {st['phi_up'].shape}; the instance needs "
                         f"({n}, {nd}) and ({n}, {nu})")
    ints = system.meta["integrals"]
    if "Lp" not in ints:                                     # dense integrals (<= chem.MAX_ORBITALS): factorise
        ints = chem_large.factorised(inst)
    kern = chem_large.det_local_energy_fn(ints, st["phi_dn"], st["phi_up"], nd, nu)
    model = chem_large.det_model(st["phi_dn"], st["phi_up"])
    variables = {"params": {}, STATE_COLLECTION: {"sha256": files_sha256([path])}}
    return LoadedState("det", model, variables, files=[path], kernel=lambda variables, x: kern(x))


def _file_and_name(rest: str) -> tuple[str, str]:
    path, _, name = rest.rpartition(":")
    if not path or not name:
        raise ValueError(f"expected <file.py>:<name>, got {rest!r}")
    return path, name


# ------------------------------------------------------------------ JAX without flax

def load_npz_tree(path: str) -> dict:
    """An .npz whose keys are '/'-joined paths ('dense/w') -> nested dicts of arrays
    (adapters/jax_npz.py writes this layout)."""
    tree: dict = {}
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            node = tree
            parts = key.split("/")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = np.asarray(z[key])
    return tree


def _load_jax(rest: str, params: str | None, inst: dict) -> LoadedState:
    from . import score as SC
    import jax.numpy as jnp
    import jax
    path, name = _file_and_name(rest)
    factory = SC.load_callable(rest)
    mod = sys.modules[factory.__module__]
    apply_fn = factory(inst) if wants_argument(factory) else factory()
    own = hasattr(mod, "load_params")
    tree = jax.tree_util.tree_map(jnp.asarray, mod.load_params(params)) if own else _read_tree(params)
    model = _jax_module(continuous=continuous(inst))(apply_fn=apply_fn)
    return LoadedState("jax", model, {"params": {"tree": tree}}, files=[path] + ([params] if params else []),
                       info={"load_params": own})


# ------------------------------------------------------------------ PyTorch

def _torch_host(rest: str, params: str | None, inst: dict):
    from . import score as SC
    import torch
    path, _ = _file_and_name(rest)
    if not params:
        raise ValueError("a torch state needs --params (a state_dict saved with torch.save)")
    make = SC.load_callable(rest)
    module = make(inst) if wants_argument(make) else make()
    sd = torch.load(params, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    module.load_state_dict(sd)
    dev = os.environ.get("QMBL_TORCH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    module = module.to(dev).eval()

    def fn(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            y = module(torch.from_numpy(x).to(dev))
        y = y.detach().to("cpu")
        y = y.to(torch.complex128) if y.is_complex() else y.to(torch.float64)
        return y.numpy().astype(np.complex128, copy=False)

    return fn, [path, params], None


# ------------------------------------------------------------------ C / C++ (ctypes)

def _c_host(lib: str, params: str | None):
    import ctypes
    p = str(pathlib.Path(lib).resolve())
    so = ctypes.CDLL(p)
    f = so.logpsi
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    if params is not None:
        try:
            init = so.qmbl_init
        except AttributeError:
            raise ValueError(f"{lib}: --params given but the library exports no qmbl_init") from None
        init.restype = ctypes.c_int
        init.argtypes = [ctypes.c_char_p]
        rc = init(str(pathlib.Path(params).resolve()).encode())
        if rc != 0:
            raise RuntimeError(f"{lib}: qmbl_init({params}) returned {rc}")

    def fn(x: np.ndarray) -> np.ndarray:
        n, d = x.shape
        re = np.empty(n, dtype=np.float64)
        im = np.empty(n, dtype=np.float64)
        f(x.ctypes.data, n, d, re.ctypes.data, im.ctypes.data)
        return re + 1j * im

    return fn, [p] + ([params] if params else []), None


# ------------------------------------------------------------------ plain Python

def _python_host(rest: str, params: str | None, inst: dict):
    from . import score as SC
    path, _ = _file_and_name(rest)
    make = SC.load_callable(rest)
    fn = make(params, inst) if n_positional(make) >= 2 else make(params)
    return fn, [path] + ([params] if params else []), None


# ------------------------------------------------------------------ Julia
# Julia states run in a child process of their own (isolate.HostChild, qrec_verify.hostproc): Julia must run on the
# thread that started it, and the sampler calls back from another thread.
