"""Compare the guide against the original implementation using identical random bits."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import guided as g, research


def compare(args):
    original = g.SOURCE
    after = g.load_engine()
    g.SOURCE = args.baseline
    before = g.load_engine()
    g.SOURCE = original
    f = np.load(args.entry / "state.npz")["f"]
    # Distance two on the periodic J1/J2 graph.
    i, j = np.triu_indices(196, 1)
    dx, dy = abs(i//14-j//14), abs(i%14-j%14)
    edges = np.stack([i, j], 1)[(np.minimum(dx,14-dx)<=2) & (np.minimum(dy,14-dy)<=2)]
    assert edges.shape == (2352, 2)
    data = np.load(args.hot)
    seed = 171303
    rng = np.random.default_rng(seed)
    result = dict(before=research.file_digest(args.baseline), after=research.file_digest(original),
                  threads=os.getenv("OMP_NUM_THREADS"), seed=seed)
    for mode, batches, n in [(1, 4, 32), (0, 8, 512), (-1, 2, 256)]:
        report = dict(rows=batches*n, replayed=0, before=[], after=[])
        for t in range(batches):
            idx = rng.integers(len(data["x"]), size=n)
            x = data["x"][idx]
            beta = data["beta"].ravel()[idx]
            seeds = rng.bit_generator.random_raw(n)
            calls = [("before", before), ("after", after)]
            if t%2:
                calls.reverse()
            out = []
            for name, engine in calls:
                start = time.process_time()
                out.append(g.propose(engine, edges, f, x, beta, seeds, mode))
                report[name].append(time.process_time()-start)
            for a,b in zip(*out):
                assert a.tobytes() == b.tobytes()
            report["replayed"] += int(out[0][1][:, 4].sum())
        report["ratio"] = sum(report["before"])/sum(report["after"])
        result[{0:"normal", 1:"dense", -1:"direct"}[mode]] = report
        print(mode, report["ratio"], report["replayed"], file=sys.stderr, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entry", type=Path)
    p.add_argument("hot", type=Path)
    p.add_argument("baseline", type=Path)
    print(json.dumps(compare(p.parse_args()), indent=2, allow_nan=False))
