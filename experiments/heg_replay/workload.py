"""Time intact second-sampler blocks. No reduction, score, gate override or checkpoint updates."""
import ctypes
import json
import os
import resource
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from bench import ROOT, N, H, STEP, peak, build
from panels import transform

W = 128
BURN = 677150


def workload(tmp, slices=32):
    if slices < 1:
        raise ValueError("positive slice count required")
    start = time.perf_counter()
    gas, lib, p, scalar = build(tmp, kap=5.25, transform=transform)
    archive = np.load(ROOT/"cmp/184b_80.npz")
    x = archive["x"]
    initial = np.tile(x[:16], (8, 1))

    def advance(r, moves, seed):
        acc = np.zeros(W)
        la = np.zeros(W)
        lib.metro(W, p(r), p(la), moves, scalar(STEP), 1, ctypes.c_uint64(seed), p(acc))
        peak(la)
        return float(acc.mean())

    def fd(r):
        u, g, v = np.zeros((len(r), 4)), np.empty((len(r), 3)), np.empty((len(r), N*6))
        lib.gradient_potential(len(r), p(r), p(g))
        lib.stencil(len(r), p(r), scalar(H), 1, p(u), p(v))
        for a in (g, u, v):
            peak(a)
        return u, g, v

    lib.select_mode(1)
    advance(initial.copy(), 4, 44)
    fd(x[:8])
    stats = dict(threads=int(os.environ["OMP_NUM_THREADS"]), slices=slices,
                 setup_s=time.perf_counter()-start, measurements=[])
    # A full burn is not affordable here. Time a run of 50-move tuning windows
    # from the ordinary starts, with the archived final step held fixed.
    r = initial.copy()
    t0, c0 = time.perf_counter(), time.process_time()
    accepts = [advance(r, 50, 290900+i) for i in range(16)]
    stats.update(burn_step_s=(time.perf_counter()-t0)/800, burn_cpu_s=(time.process_time()-c0)/800,
                 burn_acceptance=np.mean(accepts))
    print(stats, file=sys.stderr, flush=True)
    points = []
    for i in range(slices):
        t0, c0 = time.perf_counter(), time.process_time()
        a = advance(r, N, 291000+i)
        points.append(r.copy())
        t1, c1 = time.perf_counter(), time.process_time()
        stats["measurements"].append(dict(move_s=(t1-t0)/N, move_cpu_s=(c1-c0)/N, acceptance=a))
    err, grad_err, log_err = [], [], []
    for i, r in enumerate(points):
        t0, c0 = time.perf_counter(), time.process_time()
        u, g, v = fd(r)
        dt, cpu = time.perf_counter()-t0, time.process_time()-c0
        stats["measurements"][i].update(energy_s=dt/W, energy_cpu_s=cpu/W)
        # Validation timed separately, never used for the finite differences.
        ref = gas.measure(r)
        err.extend(u[:, 3]+g[:, 1]-ref["E"]*N/1.e6)
        grad_err.extend(g[:, 2]-ref["Kg"]*N/1.e6)
        log_err.extend(u[:, 0]-g[:, 0])
        print(i, dt, cpu, peak(np.array(err)), file=sys.stderr, flush=True)

    def hours(prefix):
        m = stats["measurements"]
        burn = BURN*stats["burn_"+("cpu_s" if prefix else "step_s")]
        moves = 512*N*np.mean([v["move_"+prefix+"s"] for v in m])
        energies = 65536*np.mean([v["energy_"+prefix+"s"] for v in m])
        return [v/3600 for v in (burn, moves, energies, burn+moves+energies)]

    stats.update(estimated_wall_h=hours(""), estimated_cpu_h=hours("cpu_"),
                 max_E_error=peak(np.array(err)), mean_E_error=np.mean(err),
                 max_grad_kinetic_error=peak(np.array(grad_err)), max_log_error=peak(np.array(log_err)),
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return stats


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(workload(tmp, int(sys.argv[2])), indent=2, allow_nan=False))
