"""Time the two packaged-state operations used by kinetic_paths. A probe, never a gate."""
from types import SimpleNamespace
import json
import resource
import sys
import time

import jax
import numpy as np

from bench import ROOT, peak, checked
from qrec_verify import continuum as C

jax.config.update("jax_enable_x64", True)


def main():
    workers = 4 if "--parallel" in sys.argv else 1
    if workers > 1:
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
    stats, kinetic = {"workers": workers}, {}
    for method in ("revrev", "fdpsi"):
        f = jax.jit(C.local_energy_parts_fn(model, params, cell, ew, method))
        times, cpu, measured = [], [], []
        # Compare singleton rows with identical shapes. Warm on a different
        # configuration, then time two windows, preserving row order.
        for i in range(3):
            t, c = time.perf_counter(), time.process_time()
            if workers > 1 and i:
                x = z["x"][(i-1)*workers:i*workers]
                values, reason, n = C._energy_batches(x, f, 1, workers, lambda: False)
                assert reason is None and n == workers
                e, k, g = values
            else:
                j = 15 if workers > 1 else i
                e, k, g = jax.block_until_ready(f(z["x"][j:j+1]))
            times.append(time.perf_counter()-t)
            cpu.append(time.process_time()-c)
            if workers == 1 or i:
                measured.extend(np.asarray(k))
            print(method, i, times[-1], cpu[-1], k, file=sys.stderr, flush=True)
        kinetic[method] = np.array(measured)
        stats[method] = dict(seconds=times, cpu_seconds=cpu, values=np.real(kinetic[method]).tolist(),
                             worst=peak(kinetic[method]-z["kinetic"][:len(measured)]))
    stats["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["max_difference"] = peak(kinetic["revrev"]-kinetic["fdpsi"])
    stats["projected_h_per_sampler"] = sum(np.mean(stats[k]["seconds"][1:]) for k in kinetic)*256/workers/3600
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
