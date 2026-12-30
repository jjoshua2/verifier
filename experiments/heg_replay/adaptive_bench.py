"""Probe the first 16 tuning windows on uniform starts. Does not run a score."""
import json
import os
import resource
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np

from draft_bench import INST, ROOT, HK


def windows(k, mode):
    n, w, seed = 184, 128, 301004
    one = mode == "one"
    draws = HK.make_draws(w, n, 3, mode)
    key, init = jax.random.split(jax.random.PRNGKey(seed))
    x = np.asarray(jax.random.uniform(init, (w, n, 3)) @ k.cell.A).reshape(w, -1)
    log = k.logpsi(x)[1]
    step = (1. if one else .3)*np.linalg.norm(k.cell.A, axis=1).mean()/n**(1/3)
    real = jnp.zeros(1, bool).mean().dtype.type
    hist = []
    for i in range(16):
        t, c = time.perf_counter(), time.process_time()
        key, sub = jax.random.split(key)
        batch, = draws(sub, 50)
        start = time.perf_counter()
        x, log, a = k.moves(x, log, step, batch, one)
        mean = (a.astype(real)*real(1/50)).mean()
        step *= float(np.exp(mean-.5))
        row = dict(window=i, step=step, acceptance=float(mean), draw_s=start-t,
                   total_s=time.perf_counter()-t, cpu_s=time.process_time()-c)
        hist.append(row)
        print(mode, i, row["total_s"], row["step"], file=sys.stderr, flush=True)
    np.testing.assert_allclose(k.logpsi(x)[1], log, rtol=0, atol=1.e-7)
    return dict(seed=seed, history=hist,
                seconds_per_move=np.mean([r["total_s"] for r in hist[1:]])/50,
                cpu_per_move=np.mean([r["cpu_s"] for r in hist[1:]])/50)


if __name__ == "__main__":
    k = HK.select(INST, dict(np.load(ROOT/"params/h184b_80.npz")))
    stats = dict(threads=int(os.environ["OMP_NUM_THREADS"]), one=windows(k, "one"), all=windows(k, "all"),
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(stats, allow_nan=False, indent=2))
