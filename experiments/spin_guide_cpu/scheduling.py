"""Linux-only CPU scheduling diagnostic, no scored samples.

Run with OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1 on one allowed CPU.
Repeat the first four full batches of the archived 96341849 comparison.
Time in the Linux run queue is measured for these probes only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from compare import digest, g


def sample(a, engine):
    with np.load(a.batch) as b:
        args = [b[k] for k in ('edges', 'f', 'x', 'beta', 'seeds')]
    # Discard an untimed call before measuring. A process may increase its
    # own nice value without changing the priority of any other process.
    if a.lower:
        os.nice(6)
    g.propose(engine, *args)
    stat = Path('/proc/thread-self/schedstat')
    clock = lambda: int(stat.read_text().split()[1]) / 1.e9
    load = os.getloadavg()[0]
    q, t, cpu = clock(), time.perf_counter(), time.thread_time()
    y, meta = g.propose(engine, *args)
    cpu, t, q = time.thread_time() - cpu, time.perf_counter() - t, clock() - q
    return dict(nice=os.nice(0), load=load, seconds=t, cpu_s=cpu, queue_s=q,
                replays=int(meta[:, 4].sum()),
                sha256=hashlib.sha256(y.tobytes()+meta.tobytes()).hexdigest())


def run(a, tmp):
    seed = 96341849
    with np.load(a.entry / "state.npz") as entry:
        f = entry["f"]
    with np.load(a.hot) as hot:
        x0, beta0 = hot['x'], hot['beta'].ravel()
    i, j = np.triu_indices(196, 1)
    dx, dy = abs(i//14-j//14), abs(i%14-j%14)
    edges = np.stack([i, j], 1)[(np.minimum(dx, 14-dx)<=2) & (np.minimum(dy, 14-dy)<=2)]
    rng = np.random.default_rng(seed)
    rows = []
    # Compile the baseline once. All worker processes load those same bytes.
    lib = tmp / 'guide.so'
    subprocess.run(['g++','-O3','-march=native','-mprefer-vector-width=512','-fno-math-errno',
                    '-fopenmp','-shared','-fPIC',str(a.baseline),'-o',str(lib)], check=True)
    for b in range(4):
        idx = rng.integers(len(x0), size=256)
        x, beta = x0[idx], beta0[idx]
        if b % 4 == 1:
            x = np.where(rng.random((256,196)).argsort(axis=1)<98, 1, -1).astype(np.int8)
        batch = tmp/'batch.npz'
        np.savez(batch, edges=edges, f=f, x=x, beta=beta, seeds=rng.bit_generator.random_raw(len(x)))
        results = []
        for lower in ([False,True] if b%2 == 0 else [True,False]):
            cmd = [sys.executable, __file__, str(a.baseline), str(a.entry), str(a.hot),
                   '--batch', str(batch)] + (['--lower'] if lower else [])
            r = json.loads(subprocess.check_output(cmd, text=True))
            results.append(r)
            print(b, r, file=sys.stderr, flush=True)
        assert results[0]['sha256'] == results[1]['sha256']
        rows.append(results)
    return dict(source=digest(a.baseline), engine=digest(lib), seed=seed, rows=rows,
                size=256, affinity=sorted(os.sched_getaffinity(0)), hot=digest(a.hot))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'entry', 'hot'):
        p.add_argument(name, type=Path)
    p.add_argument('--batch', type=Path)
    p.add_argument('--lower', action='store_true')
    a = p.parse_args()
    assert os.environ['OMP_NUM_THREADS'] == '1' and len(os.sched_getaffinity(0)) == 1
    if a.batch:
        import ctypes as C
        engine = C.CDLL(str(a.batch.with_name('guide.so'))).proposals
        engine.argtypes = [C.c_int] * 3 + [C.c_void_p] * 7 + [C.c_int]
        engine.restype = C.c_int
        print(json.dumps(sample(a, engine)))
    else:
        with tempfile.TemporaryDirectory() as folder:
            print(json.dumps(run(a, Path(folder)), indent=2, allow_nan=False))
