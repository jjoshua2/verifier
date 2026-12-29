"""Short, full-width corrected warm-up comparison on the square-196 C host."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import jax

# Set CPU dispatch before importing NetKet or creating any CPU arrays.
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("entry", type=Path)
    p.add_argument("--seed", type=int, default=96341863)
    p.add_argument("--sync-cpu", action="store_true",
                   help="run the benchmark with synchronous JAX CPU dispatch")
    a = p.parse_args()
    if a.sync_cpu:
        jax.config.update("jax_cpu_enable_async_dispatch", False)

import netket as nk
import numpy as np

from compare import engines, digest, g
from qrec_verify import hamiltonians, score, external, research

jax.config.update("jax_enable_x64", True)


def run(a, st, system, libs):
    # Compile exactly the two sources under test before timing any steps.
    sampler = score.spin_sampler(system)
    def initialize():
        return nk.vqs.MCState(sampler, model=st.model, variables=st.variables,
                              sampler_seed=a.seed, n_samples=256*16, n_discard_per_chain=0)
    burns = {}
    load = g.load_engine
    try:
        for key, engine in libs.items():
            g.load_engine = lambda: engine
            burns[key] = g.GuidedBurn(initialize(), a.entry/"state.npz", a.seed)
    finally:
        g.load_engine = load
    base, opt = burns.values()
    assert base.beta.shape == (256, 16)
    def check():
        for name in ("x", "lp", "beta", "moved", "changes"):
            assert getattr(base, name).tobytes() == getattr(opt, name).tobytes(), name
        assert base.report == opt.report
        for name in ("rng", "probes"):
            assert getattr(base, name).bit_generator.state == getattr(opt, name).bit_generator.state
    check()
    seconds = {key: [] for key in libs}
    components = {key: [] for key in libs}

    def timed(fn, name, counters):
        def wrap(*args, **kwargs):
            start, cpu = time.perf_counter(), time.process_time()
            result = fn(*args, **kwargs)
            counters[name + "_cpu"] += time.process_time() - cpu
            counters[name + "_wall"] += time.perf_counter() - start
            return result
        return wrap

    for b in range(4):
        for k in (list(libs) if b%2==0 else list(libs)[::-1]):
            c = dict(propose_cpu=0., propose_wall=0., target_cpu=0., target_wall=0.)
            with patch.object(g, "propose", timed(g.propose, "propose", c)), \
                    patch.object(burns[k], "target", timed(burns[k].target, "target", c)):
                start = time.perf_counter()
                burns[k].step()
                if b == 3:
                    burns[k]._sync()  # normal first boundary after four guided sweeps
                seconds[k].append(time.perf_counter()-start)
            components[k].append(c)
            print(b, k, seconds[k][-1], file=sys.stderr, flush=True)
        check()
    return dict(seed=a.seed, base=digest(a.baseline), optimized=digest(g.SOURCE),
                dependencies=research.versions(), threads=os.getenv("OMP_NUM_THREADS"),
                host=st.info, chains=256, replicas=16, seconds=seconds, components=components,
                rng_streams_matched=True,
                hashes={name:digest(a.entry/name) for name in
                        ("square.so", "square.dat", "instance.json", "state.npz")},
                matched=base.report)


if __name__ == "__main__":
    libs = engines(a.baseline)
    inst = json.loads((a.entry/"instance.json").read_text())
    st = external.load_state("c:"+str(a.entry/"square.so"), str(a.entry/"square.dat"),
                             inst, chunk=8192)
    try:
        print(json.dumps(run(a, st, hamiltonians.build(inst), libs), indent=2, allow_nan=False))
    finally:
        st.close()
