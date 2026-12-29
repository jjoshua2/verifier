"""Compare fixed-work paths against a pinned prior guide, with no score."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import guided as g


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engines(baseline):
    source = g.SOURCE
    try:
        g.SOURCE = baseline
        before = g.load_engine()
    finally:
        g.SOURCE = source
    return {"base": before, "optimized": g.load_engine()}


def paths(a, libs):
    f = np.load(a.entry/"state.npz")["f"]
    hot = np.load(a.hot)
    i, j = np.triu_indices(196, 1)
    dx, dy = abs(i//14-j//14), abs(i%14-j%14)
    edges = np.stack([i, j], 1)[(np.minimum(dx,14-dx)<=2) & (np.minimum(dy,14-dy)<=2)]
    assert edges.shape == (2352, 2)
    rng = np.random.default_rng(a.seed)
    report = {}
    for kind, mode, batches, n in (("mixed", 0, 16, 256), ("dense", 1, 4, 32),
                                    ("direct", -1, 4, 256)):
        cpu = {k: [] for k in libs}
        wall = {k: [] for k in libs}
        h = hashlib.sha256()
        replay = 0
        for b in range(batches):
            idx = rng.integers(len(hot["x"]), size=n)
            x, beta = hot["x"][idx], hot["beta"].ravel()[idx]
            if b%4 == 1:
                # Unthermalized random starts, same temperature law.
                x = np.where(rng.random((n,196)).argsort(axis=1)<98, 1, -1).astype(np.int8)
            seeds = rng.bit_generator.random_raw(n)
            out = []
            for k in (list(libs) if b%2 == 0 else list(libs)[::-1]):
                t, c = time.perf_counter(), time.process_time()
                out.append(g.propose(libs[k], edges, f, x, beta, seeds, mode))
                cpu[k].append(time.process_time()-c)
                wall[k].append(time.perf_counter()-t)
            for u, v in zip(*out):
                assert u.tobytes() == v.tobytes(), (kind, b)
                h.update(u.tobytes())
            replay += int(out[0][1][:,4].sum())
            print(kind, b, cpu["base"][-1], cpu["optimized"][-1], file=sys.stderr, flush=True)
        report[kind] = dict(rows=n*batches, replays=replay, cpu=cpu, wall=wall,
                            matched_sha256=h.hexdigest(), median_cpu_ratio=float(
                                np.median(cpu["base"])/np.median(cpu["optimized"])),
                            median_paired_ratio=float(np.median(np.divide(cpu["base"], cpu["optimized"]))))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("entry", type=Path)
    p.add_argument("hot", type=Path)
    p.add_argument("--seed", type=int, default=96341849)
    a = p.parse_args()
    libs = engines(a.baseline)
    print(json.dumps(dict(base=digest(a.baseline), optimized=digest(g.SOURCE), seed=a.seed,
                          guide=digest(a.entry/"state.npz"), hot=digest(a.hot),
                          compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                          arch=platform.machine(), threads=os.getenv("OMP_NUM_THREADS"),
                          paths=paths(a, libs)), indent=2, allow_nan=False))
