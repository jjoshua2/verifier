"""Measure the 184-electron move windows and verify sparse draws against dense JAX."""
import json
import os
import resource
import sys
import time

import jax
import numpy as np

from draft_bench import HK, INST, ROOT


def timed_draw(draws, key, count):
    t = time.perf_counter()
    cpu = time.process_time()
    result = list(draws(key, count))
    return result, time.perf_counter()-t, time.process_time()-cpu


def identical(a, b):
    if len(a) != len(b):
        raise AssertionError("changed chunk count")
    for ca, cb in zip(a, b):
        if len(ca) != len(cb):
            raise AssertionError("changed draw tuple")
        for x, y in zip(ca, cb):
            if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                raise AssertionError("changed proposal stream")


def main():
    k = HK.select(INST, dict(np.load(ROOT/"params/h184b_80.npz")))
    x = np.tile(np.load(ROOT/"cmp/184b_80.npz")["x"][:16], (8, 1))
    log0 = k.logpsi(x)[1]
    results = []
    for mode, step in (("one", 20.29101277418352), ("all", 1.2887918938958371)):
        options = [False, True] if mode == "one" else [False]
        functions = {opt: HK.make_draws(128, 184, 3, mode, sparse=opt) for opt in options}
        for count in (50, 184):
            for opt in options:
                list(functions[opt](jax.random.PRNGKey(4100), count))
            for rep in range(3):
                first = None
                for opt in options[::1 if rep % 2 == 0 else -1]:
                    key = jax.random.PRNGKey(4101 + rep)
                    batches, draw_s, draw_cpu = timed_draw(functions[opt], key, count)
                    r, log = x, log0
                    acc = np.zeros(len(x), np.int32)
                    t, c = time.perf_counter(), time.process_time()
                    for d in batches:
                        r, log, accepted = k.moves(r, log, step, d, mode == "one")
                        acc += accepted
                    wall = time.perf_counter() - t
                    cpu = time.process_time() - c
                    row = dict(mode=mode, count=count, rep=rep, sparse=opt,
                               draw_s=draw_s, draw_cpu_s=draw_cpu,
                               kernel_s=wall, kernel_cpu_s=cpu, accepted=int(acc.sum()))
                    sign, check = k.logpsi(r)
                    np.testing.assert_allclose(check, log, rtol=0, atol=1.e-7)
                    if count == 184:
                        t, c = time.perf_counter(), time.process_time()
                        energy, kinetic, grad, lp = k.energy(r)
                        row.update(energy_s=time.perf_counter()-t, energy_cpu_s=time.process_time()-c)
                        np.testing.assert_allclose(lp, log, rtol=0, atol=1.e-7)
                        if not np.all(np.isfinite([energy, kinetic, grad])):
                            raise ArithmeticError("invalid energy")
                    end = (r, acc, log, sign) + ((energy, kinetic, grad) if count == 184 else ())
                    if first is None:
                        first = batches, end
                    else:
                        identical(first[0], batches)
                        for a, b in zip(first[1], end):
                            np.testing.assert_array_equal(a, b)
                    results.append(row)
                    print(mode, count, rep, opt, draw_s, wall, cpu, file=sys.stderr, flush=True)
    return dict(threads=int(os.environ["OMP_NUM_THREADS"]), jax=jax.__version__,
                seed_range=[4101,4103], one_draws_compared=128*(50+184)*3,
                mismatches=0, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                rows=results)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
