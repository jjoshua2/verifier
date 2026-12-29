"""Time 2.8.0's second-sampler operations locally, then the cache on the same CPU set."""
import json
import resource
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from qrec_verify import continuum as C
from bench import build, ROOT, STEP, N, H, peak

jax.config.update("jax_enable_x64", True)


def main(tmp):
    # Load only the trusted packaged fixture. Do not run arbitrary entry code this way.
    gas, lib, p, scalar = build(tmp, kap=5.25)
    import export
    from pkg import state
    inst = export.inst((161, 23), 80.)
    cell = C.cell_from_instance(inst)
    np.testing.assert_allclose(C.fd_step(cell), H, atol=1e-14, rtol=0)
    model = SimpleNamespace(apply=state.build(inst))
    params = dict(np.load(ROOT/"params/h184b_80.npz"))
    lp = C.logpsi_fn(model, params)
    eloc = jax.jit(C.local_energy_parts_fn(model, params, cell, C.Ewald.build(cell.A), "fdpsi"))
    a = jnp.asarray(cell.A)
    inverse = jnp.linalg.inv(a)

    @jax.jit
    def move(key, x, la):
        k1, k2 = jax.random.split(key)
        y = C._wrap_positions(x+STEP*C._displacement(k1, x.shape, N, 3, "one"), a, inverse, N, 3)
        lb = jnp.real(lp(y))
        acc = jnp.log(jax.random.uniform(k2, la.shape)) < 2*(lb-la)
        return jnp.where(acc[:, None], y, x), jnp.where(acc, lb, la)

    archive = np.load(ROOT/"cmp/184b_80.npz")
    x = archive["x"][:16]
    start = np.tile(x, (8, 1))
    pos = jnp.asarray(start)
    la = jnp.tile(jnp.asarray(archive["logpsi"][:16].real), 8)
    jax.block_until_ready(move(jax.random.PRNGKey(51), pos, la))
    jax.block_until_ready(eloc(x[:1]))
    times = []
    for k in range(3):
        key = jax.random.PRNGKey(52+k)
        t0 = time.perf_counter()
        jax.block_until_ready(move(key, pos, la))
        t1 = time.perf_counter()
        y = start.copy()
        s = np.zeros((128, 9))
        lib.replay(128, p(y), N, scalar(STEP), 1, p(s))
        peak(s)
        t2 = time.perf_counter()
        times.append([t1-t0, (t2-t1)/N])
        print(times[-1], file=sys.stderr)

    def cached(rows):
        g = np.zeros((len(rows), 3))
        u = np.zeros((len(rows), 4))
        v = np.empty((len(rows), N*6))
        lib.gradient_potential(len(rows), p(rows), p(g))
        lib.stencil(len(rows), p(rows), scalar(H), 1, p(u), p(v))
        peak(v)
        return u[:, 3]+g[:, 1], u[:, 3], g[:, 2]

    cached(x[:4])
    t0 = time.perf_counter()
    new = cached(x)
    fast = (time.perf_counter()-t0)/len(x)
    t0 = time.perf_counter()
    ref, reason, rows = C._energy_batches(x, eloc, 1, 4, lambda: False)
    original = (time.perf_counter()-t0)/len(x)
    if reason or rows != len(x):
        raise ValueError("incomplete comparison")
    m0, m1 = map(median, zip(*times))
    project = lambda m, e: (m*771358 + e*65536)/3600
    return dict(moves=times, seconds_per_energy=[original, fast],
                transition_factor=m0/m1, energy_factor=original/fast,
                estimated_hours=[project(m0, original), project(m1, fast)],
                max_error=[peak(a-b) for a, b in zip(new, ref)],
                mean_signed_E_error=float(np.real(new[0]-ref[0]).mean()),
                reference_T_error=peak(ref[1]-archive["kinetic"][:16]),
                cached_T_error=peak(new[1]-archive["kinetic"][:16]),
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(main(tmp), indent=2, allow_nan=False))
