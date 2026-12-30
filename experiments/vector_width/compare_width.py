"""One-core paired AVX2 timing and separate decision replay on a compatible host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'spin_guide_cpu'))
from compare import g, engines, digest
from decisions import instrument

SEED = 3037196
BATCHES, ROWS = 16, 128


def compile_for(arch):
    run = subprocess.run

    def compile_cmd(cmd, **kw):
        assert cmd[0] == 'g++' and '-march=native' in cmd
        return run([f'-march={arch}' if v == '-march=native' else v for v in cmd], **kw)
    return patch.object(subprocess, 'run', compile_cmd)


def batches(hot):
    rng = np.random.default_rng(SEED)
    for i in range(BATCHES):
        idx = rng.integers(len(hot['x']), size=ROWS)
        x, beta = hot['x'][idx], hot['beta'].ravel()[idx]
        if i % 4 == 1:
            x = np.where(rng.random((ROWS, 196)).argsort(axis=1) < 98, 1, -1).astype(np.int8)
        yield x, beta, rng.bit_generator.random_raw(ROWS)


def check(versions, edges, f, hot, trace):
    h, decisions = hashlib.sha256(), hashlib.sha256()
    cpu, wall = {k: [] for k in versions}, {k: [] for k in versions}
    total = replays = 0
    for b, args in enumerate(batches(hot)):
        outputs = []
        for k in list(versions)[::1 if b % 2 == 0 else -1]:
            if trace:
                engine, dll = versions[k]
                dll.reset()
            else:
                engine = versions[k]
            t, c = time.perf_counter(), time.process_time()
            y, meta = g.propose(engine, edges, f, *args)
            cpu[k].append(time.process_time()-c)
            wall[k].append(time.perf_counter()-t)
            out = [y, meta]
            if trace:
                out.append(np.ctypeslib.as_array(dll.events(), shape=(dll.count(),)).copy())
            outputs.append(out)
        for a, z in zip(*outputs):
            assert a.tobytes() == z.tobytes(), (b, trace)
        h.update(y.tobytes())
        h.update(meta.tobytes())
        replays += int(meta[:, 4].sum())
        if trace:
            total += len(out[-1])
            decisions.update(out[-1].tobytes())
        print(b, 'trace' if trace else 'time', cpu['base'][-1], cpu['optimized'][-1], file=sys.stderr, flush=True)
    result = dict(matched_sha256=h.hexdigest(), replays=replays)
    if trace:
        assert total == 196*(ROWS*BATCHES+replays)
        result.update(events=total, decision_sha256=decisions.hexdigest())
    else:
        x, y = np.array(cpu['base']), np.array(cpu['optimized'])
        idx = np.random.default_rng(SEED).integers(BATCHES, size=(10000, BATCHES))
        diff = 1-np.median(y[idx], axis=1)/np.median(x[idx], axis=1)
        result.update(cpu=cpu, wall=wall, median_saving=float(1-np.median(y)/np.median(x)),
                      paired_95=np.quantile(diff, [.025, .975]).tolist(), faster=int((y<x).sum()))
    return result


def run(baseline, entry):
    assert os.environ['OMP_NUM_THREADS'] == '1'
    hotpath = here.parent / 'spin_production/hot.npz'
    hot = np.load(hotpath)
    f = np.load(entry / 'state.npz')['f']
    i, j = np.triu_indices(196, 1)
    dx, dy = abs(i//14-j//14), abs(i%14-j%14)
    edges = np.stack([i, j], 1)[(np.minimum(dx,14-dx)<=2) & (np.minimum(dy,14-dy)<=2)]
    assert edges.shape == (2352, 2)
    with compile_for('x86-64-v3'):
        timing = check(engines(baseline), edges, f, hot, False)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            trace = check(dict(base=instrument(baseline, p/'before.cpp'),
                               optimized=instrument(g.SOURCE, p/'after.cpp')), edges, f, hot, True)
    for k in ('matched_sha256', 'replays'):
        assert timing[k] == trace[k]
    return dict(seed=SEED, paths=BATCHES*ROWS, target='x86-64-v3', base=digest(baseline),
                candidate=digest(g.SOURCE), guide=digest(entry/'state.npz'), hot=digest(hotpath),
                compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                timing=timing, replay=trace)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('baseline', type=Path)
    ap.add_argument('entry', type=Path)
    args = ap.parse_args()
    print(json.dumps(run(args.baseline, args.entry), indent=2))
