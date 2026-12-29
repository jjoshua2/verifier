"""Offline diagnostics only. Run the archived solver in a separate process."""
import ctypes as C
from pathlib import Path
import subprocess
import sys

import numpy as np


def child(entry):
    x = np.frombuffer(sys.stdin.buffer.read(), np.int32).reshape(-1, 196)
    z = np.load(entry / "state.npz")
    i, j = np.nonzero(np.triu(z["K"]))
    assert len(i) == 784
    # This test hook in transfer/mix.cpp reapplies the archived .8, .64 factors.
    weights = [z["t"] / .8, z["m"], 1., z["s"] / .64, z["w"], 0., 0., 1.]
    args = [np.ascontiguousarray(v, dt) for v, dt in zip(
        (i, j, z["K"][i, j], z["f"], weights), ("i", "i", "d", "d", "d"))]
    fn = C.CDLL(str((entry / "square.so").resolve())).controls
    fn.argtypes = [C.c_void_p]*5 + [C.c_int, C.c_void_p, C.c_void_p]
    fn.restype = None
    out = np.full((len(x), 5), np.nan)
    fn(*(a.ctypes.data for a in args), len(x), x.ctypes.data, out.ctypes.data)
    sys.stdout.buffer.write(out.tobytes())


def solver(entry, x):
    from qrec_verify.isolate import child_argv
    assert x.shape[-1] == 196 and np.isin(x, [-1, 1]).all() and not x.sum(axis=-1).any()
    cmd, _ = child_argv([sys.executable, __file__, str(entry)], [str(entry)])
    buf = subprocess.check_output(cmd, input=np.asarray(x, np.int32).tobytes())
    out = np.frombuffer(buf, np.float64).reshape(*x.shape[:-1], 5)
    assert np.isfinite(out).all()
    return out


if __name__ == "__main__":
    child(Path(sys.argv[1]))
