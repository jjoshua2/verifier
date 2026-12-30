"""Paired timings and decision checks on the frozen fcc 184 checkpoint. No scoring."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np

from qrec_verify import heg_kernels as HK

jax.config.update("jax_enable_x64", True)
ROOT = Path(sys.argv[1])
INST = dict(instance_id="HEG3D/fcc_184_P_161_23_80", model="HEG3D", lattice="fcc", boundary="P",
            n_sites=184, params=dict(N_up=161, N_dn=23, rs=80, twist="Gamma"), rows=[])


def kernels():
    base = Path(sys.argv[2]).resolve() / "qrec_verify/heg_kernels"
    import importlib.util
    p = HK.numbers(dict(np.load(ROOT / "params/h184b_80.npz")))
    new = HK.select(INST, p)
    path = HK.HERE
    try:
        HK.HERE = base
        spec = importlib.util.spec_from_file_location("qrec_verify.heg_kernels.old_cap", base / "capped3d.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = module.make(INST, p)
    finally:
        HK.HERE = path
    assert old.lib is not new.lib
    return old, new


def peak(x):
    assert np.isfinite(x).all()
    return float(np.max(abs(x)))


def bench():
    pair = kernels()
    z = np.load(ROOT / "cmp/184b_80.npz")
    ref = json.loads((ROOT / "timing/shared_184b_80.json").read_text())["revrev_e"]
    x = z["x"]
    y = np.tile(x[:16], (8, 1))
    report = dict(threads=int(os.environ["OMP_NUM_THREADS"]), checks=[], times=[])
    for k in pair:
        sign, lp = k.logpsi(x)
        np.testing.assert_array_equal(sign, np.sign(np.cos(z["logpsi"].imag)))
        e, t, g, la = k.energy(x)
        report["checks"].append(dict(log=peak(lp-z["logpsi"].real), log_energy=peak(la-lp),
                                    total=peak(e[:16]-ref), kinetic=peak(t-z["kinetic"])))
        np.testing.assert_allclose(lp, z["logpsi"].real, rtol=0, atol=1.e-7)
        np.testing.assert_allclose(t, z["kinetic"], rtol=0, atol=1.e-7)
    np.testing.assert_array_equal(pair[0].logpsi(x)[0], pair[1].logpsi(x)[0])
    assert report["checks"][1]["total"] < 1.e-7
    for mode, step in (("one", 20.29101277418352), ("all", 1.2887918938958371)):
        one = mode == "one"
        draws = HK.make_draws(len(y), 184, 3, mode)
        # Test every decision separately, then the two final sign vectors.
        pos = [y, y]
        logs = [k.logpsi(y)[1] for k in pair]
        err = 0.
        for batch in draws(jax.random.PRNGKey(300080), 64):
            for j in range(len(batch[-1])):
                d = tuple(q[j:j+1] for q in batch)
                accepted = []
                for m, k in enumerate(pair):
                    pos[m], logs[m], a = k.moves(pos[m], logs[m], step, d, one)
                    accepted.append(a)
                np.testing.assert_array_equal(*accepted)
                np.testing.assert_array_equal(*pos)
                err = max(err, peak(logs[0]-logs[1]))
        np.testing.assert_array_equal(pair[0].logpsi(pos[0])[0], pair[1].logpsi(pos[1])[0])
        assert err < 1.e-7
        report[mode] = dict(decisions=64*len(y), max_log_delta=err, mismatches=0)
        print(report[mode], file=sys.stderr, flush=True)
        for count in (50, 184):
            list(draws(jax.random.PRNGKey(300081), count))
            for run, order in enumerate(((0, 1), (1, 0), (0, 1))):
                results = []
                for m in order:
                    k = pair[m]
                    r, l = y, k.logpsi(y)[1]
                    key = jax.random.PRNGKey(300082+run)
                    acc = 0
                    t, c = time.perf_counter(), time.process_time()
                    for d in draws(key, count):
                        r, l, a = k.moves(r, l, step, d, one)
                        acc += a
                    dt, dc = time.perf_counter()-t, time.process_time()-c
                    results.append((r, l, acc))
                    row = dict(mode=mode, count=count, run=run, variant=m, move_s=dt/count, cpu_s=dc/count,
                               acceptance=float(acc.mean()/count))
                    if count == 184:
                        t, c = time.perf_counter(), time.process_time()
                        e, kinetic, grad, lp = k.energy(r)
                        row.update(energy_s=(time.perf_counter()-t)/len(r),
                                   energy_cpu_s=(time.process_time()-c)/len(r))
                        np.testing.assert_allclose(lp, l, rtol=0, atol=1.e-7)
                        results[-1] += (kinetic, grad, e)
                    print(row, file=sys.stderr, flush=True)
                    report["times"].append(row)
                for a, b in zip(*results):
                    np.testing.assert_allclose(a, b, atol=1.e-7, rtol=0)
                np.testing.assert_array_equal(results[0][0], results[1][0])
    return report


if __name__ == "__main__":
    print(json.dumps(bench(), indent=2, allow_nan=False))
