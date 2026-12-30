"""Offline trajectory comparison. Instrument temporary copies of the two guides."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from compare import g, digest


def instrument(path, output):
    src = path.read_text()
    needle = "if(u<threshold){"
    assert src.count(needle) == 1
    head = """
#include <cstdint>
#include <omp.h>
// A failed ratio check can trigger one complete replay with the same seed.
static uint32_t decisions[2 * 256 * 196];
static int used;
extern "C" void reset() { used = 0; }
extern "C" int count() { return used; }
extern "C" uint32_t *events() { return decisions; }
"""
    record = """
        if (omp_get_num_threads() != 1 || used >= 2 * 256 * 196) return 97;
        decisions[used++] = (ref << 17) | ((u<threshold) << 16) | (i << 8) | j;
        """
    output.write_text(head + src.replace(needle, record + needle))
    old = g.SOURCE
    try:
        g.SOURCE = output
        engine = g.load_engine()
    finally:
        g.SOURCE = old
    # The exported functions share the loaded library's lifetime.
    dll = engine._objects["0"]
    dll.events.restype = C.POINTER(C.c_uint32)
    return engine, dll


def compare(args, folder):
    assert os.environ["OMP_NUM_THREADS"] == "1"
    before = instrument(args.baseline, folder/"reference.cpp")
    after = instrument(g.SOURCE, folder/"candidate.cpp")
    f = np.load(args.entry/"state.npz")["f"]
    hot = np.load(args.hot)
    i, j = np.triu_indices(196, 1)
    dx, dy = abs(i//14-j//14), abs(i%14-j%14)
    edges = np.stack([i, j], 1)[(np.minimum(dx,14-dx)<=2) & (np.minimum(dy,14-dy)<=2)]
    rng = np.random.default_rng(args.seed)
    h = hashlib.sha256()
    total = replays = 0
    for b in range(16):
        idx = rng.integers(len(hot["x"]), size=256)
        x, beta = hot["x"][idx], hot["beta"].ravel()[idx]
        if b%4 == 1:
            x = np.where(rng.random((256,196)).argsort(axis=1)<98, 1, -1).astype(np.int8)
        seeds = rng.bit_generator.random_raw(256)
        pair = []
        for engine, dll in (before, after):
            dll.reset()
            y, meta = g.propose(engine, edges, f, x, beta, seeds)
            events = np.ctypeslib.as_array(dll.events(), shape=(dll.count(),)).copy()
            pair.append((y, meta, events))
        for a, z in zip(*pair):
            assert a.tobytes() == z.tobytes(), b
        h.update(events.tobytes())
        total += len(events)
        replays += int(meta[:,4].sum())
    assert total == 196*(4096+replays)
    return dict(base=digest(args.baseline), optimized=digest(g.SOURCE), seed=args.seed,
                paths=4096, replays=replays, events=total, identical=True,
                decision_sha256=h.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("entry", type=Path)
    p.add_argument("hot", type=Path)
    p.add_argument("--seed", type=int, default=96341849)
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(compare(p.parse_args(), Path(d)), indent=2))
