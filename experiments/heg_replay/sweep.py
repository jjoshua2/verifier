"""One complete retained time slice of the second sampler, plus independent checks."""
import json
import os
import resource
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from bench import build, H, N, peak, ROOT, STEP


def trial(tmp):
    gas, lib, p, scalar = build(tmp, kap=5.25)
    x = np.load(ROOT/"cmp/184b_80.npz")["x"][:16]
    start = np.tile(x, (8, 1))

    def step():
        y = start.copy()
        s = np.zeros((len(y), 9))
        lib.replay(len(y), p(y), N, scalar(STEP), 1, p(s))
        peak(s)
        return y, s[:, 0].sum()

    def energies(y):
        g = np.zeros((len(y), 3))
        u = np.zeros((len(y), 4))
        v = np.empty((len(y), N*6))
        lib.gradient_potential(len(y), p(y), p(g))
        lib.stencil(len(y), p(y), scalar(H), 1, p(u), p(v))
        peak(g)
        peak(u)
        peak(v)
        return g, u, u[:, 3]+g[:, 1]

    energies(x)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        y, accepted = step()
        t1 = time.perf_counter()
        g, u, e = energies(y)
        t2 = time.perf_counter()
        times.append([(t1-t0)/N, (t2-t1)/len(y)])
        print(times[-1], file=sys.stderr)
    m, cost = map(median, zip(*times))
    other = gas.measure(y)
    d = e-other["E"]*N/1e6
    proposal_count = 771358
    return dict(threads=int(os.environ["OMP_NUM_THREADS"]), repeats=times, accepted=accepted,
                chains=len(y), sweeps_per_repeat=1, moves_per_chain=N, step_s=m, energy_s=cost,
                min_burn_hours=(m*proposal_count+cost*65536)/3600,
                max_E_delta=peak(d), mean_E_delta=d.mean(), max_Tgrad_delta=peak(g[:, 2]-other["Kg"]*N/1e6),
                max_V_delta=peak(g[:, 1]-other["V"]*N/1e6), max_log_delta=peak(g[:, 0]-u[:, 0]),
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(trial(tmp), indent=2, allow_nan=False))
