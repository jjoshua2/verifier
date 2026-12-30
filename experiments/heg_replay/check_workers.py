"""Verify that the worker implementation replays both methods in order on four archived rows."""
import json
import resource
import sys
import time
from types import SimpleNamespace

import jax
import numpy as np

from bench import ROOT, checked
from qrec_verify import continuum as C, molecule as M


def main():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    checked("pkg/state.py", "f57904a45547d6970ca49a37ef92b1808339f8e48b7555dfa1fad9712f490e6d")
    sys.path.insert(0, str(ROOT))
    from pkg import state
    inst = dict(model="HEG3D", lattice="fcc", n_sites=184, boundary="P",
                params=dict(N_up=161, N_dn=23, rs=80, twist="Gamma"),
                instance_id="HEG3D/fcc_184_P_161_23_80", rows=[])
    cell = C.cell_from_instance(inst)
    ew = C.Ewald.build(cell.A)
    model = SimpleNamespace(apply=state.build(inst))
    params = dict(np.load(ROOT/"params/h184b_80.npz"))
    z = np.load(ROOT/"cmp/184b_80.npz")

    def parts(method):
        return C.local_energy_parts_fn(model, params, cell, ew, method)

    t, cpu = time.perf_counter(), time.process_time()
    capture = {}
    # This is a cost and ordering test only. No score sigma or pass decision.
    M.kinetic_paths(parts, z["x"][:4], ("revrev", "fdpsi"), 1, capture=capture, workers=4)
    elapsed = time.perf_counter()-t
    result = dict(wall_s=elapsed, cpu_s=time.process_time()-cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for name, a in capture.items():
        assert a.shape == (4,) and np.isfinite(a).all()
        result[name] = a.real.tolist()
        result[name+"_error"] = float(np.max(np.abs(a-z["kinetic"][:4])))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
