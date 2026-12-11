"""Child process that runs a submitted state (see isolate.py; started isolated by isolate.Child).

    python -m qrec_verify.hostproc KIND TARGET PARAMS READ_FD WRITE_FD

KIND julia | torch | python | c: serves the state's log psi over two pipes. export: imports a flax or JAX state
(TARGET 'flax:file.py:NAME' or 'jax:file.py:NAME'), sends it back as a jax.export artefact and ends.

Protocol on the two pipes the parent passes (not stdin/stdout, which Julia's runtime switches to non-blocking
mode), little endian; a frame is an int64 byte count and the bytes, a negative count an error message. The parent
first sends one frame of JSON ({"instance": ...; for export also "kernel", "platform", "continuous"}). A host child
answers "ready", then for each request (int64 n, int64 d, n*d int8 configurations) a frame of n complex128 values;
n = -1 ends it. An export child sends a JSON header, the artefact (and the kernel's), and the variables' leaves
(npz), then ends. Anything the state prints goes to stderr, so it cannot corrupt the pipe.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import traceback

import numpy as np


def _julia(path: str, params: str | None):
    from juliacall import Main as jl
    m = jl.seval("Module(:QMBLState)")
    jl.Base.include(m, path)
    if not jl.isdefined(m, jl.Symbol("logpsi")):
        raise RuntimeError(f"{path} defines no logpsi")
    if params:
        if not jl.isdefined(m, jl.Symbol("init")):
            raise RuntimeError(f"{path}: --params given but the file defines no init(path)")
        m.init(params)
    call = jl.seval("(f, x) -> Vector{ComplexF64}(Base.invokelatest(f, Matrix{Int8}(x)))")
    f = m.logpsi

    def fn(x: np.ndarray) -> np.ndarray:
        return np.asarray(call(f, x), dtype=np.complex128)
    return fn


def _host(kind: str, target: str, params: str | None, inst: dict):
    from . import external as EX
    if kind == "julia":
        return _julia(target, params)
    if kind == "torch":
        return EX._torch_host(target, params, inst)[0]
    if kind == "python":
        return EX._python_host(target, params, inst)[0]
    if kind == "c":
        return EX._c_host(target, params)[0]
    raise ValueError(f"unknown worker kind {kind!r}")


def main() -> int:
    from .isolate import read_frame, write_frame
    kind, target, params, rfd, wfd = sys.argv[1:6]
    params = params or None
    rfd, wfd = int(rfd), int(wfd)
    inp, out = os.fdopen(rfd, "rb"), os.fdopen(wfd, "wb")
    sys.stdout = sys.stderr                   # prints of the state go to stderr
    try:
        init = json.loads(read_frame(inp))
        if kind == "export":
            from .isolate import serve_export
            serve_export(target, params, init, out)
            return 0
        fn = _host(kind, target, params, init.get("instance") or {})
    except Exception:  # noqa: BLE001
        write_frame(out, traceback.format_exc().encode(), err=True)
        return 1
    os.set_blocking(rfd, True)
    os.set_blocking(wfd, True)
    write_frame(out, b"ready")
    while True:
        h = inp.read(16)
        if len(h) < 16:
            return 0
        n, d = struct.unpack("<qq", h)
        if n < 0:
            return 0
        raw = inp.read(n * d)
        x = np.frombuffer(raw, dtype=np.int8).reshape(n, d)
        try:
            r = np.ascontiguousarray(fn(x), dtype=np.complex128)
            if r.shape != (n,):
                raise ValueError(f"logpsi returned shape {r.shape} for {n} configurations")
            write_frame(out, r.tobytes())
        except Exception:  # noqa: BLE001
            write_frame(out, traceback.format_exc().encode(), err=True)


if __name__ == "__main__":
    sys.exit(main())
