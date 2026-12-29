"""Three-dimensional simple cubic, rs=40, 7+7. Independent HF draws for estimator calibration."""
from pathlib import Path
import json
import sys
import time

import jax
import numpy as np

from controls import compare, fit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import continuum as C

jax.config.update("jax_enable_x64", True)


def determinant(rng, cell, k, count):
    """Project uniform plane-wave rows away from those already drawn, then thin by squared norm."""
    m = len(k)
    proj = np.tile(np.eye(m, dtype=complex), (count, 1, 1))
    out = np.empty((count, m, 3))
    for i in range(m):
        idx = np.arange(count)
        while len(idx):
            x = rng.random((len(idx), 3)) @ cell.A
            v = np.exp(1j*(x@k.T))
            w = np.einsum("bi,bij->bj", v, proj[idx])
            p = (abs(w)**2).sum(1)
            if np.any(p > m+1.e-8):
                raise ValueError("projection failure")
            take = rng.uniform(0., m, len(idx)) < p
            sel = idx[take]
            out[sel, i] = x[take]
            u = w[take]/np.sqrt(p[take, None])
            proj[sel] -= u.conj()[:, :, None]*u[:, None, :]
            idx = idx[~take]
    return out


def gradient(x, k):
    m = np.exp(1j*(x@k.T))
    return ((1j*m*np.linalg.inv(m).transpose(0, 2, 1)) @ k).real


def periodic(x, g, length):
    """Compact pair fields in the minimum image. Cubic 3D unpolarized state only."""
    i, j = np.triu_indices(x.shape[1], 1)
    d = x[:, i]-x[:, j]
    d -= length*np.rint(d/length)
    t = np.linalg.norm(d, axis=2)*2/length
    if (t == 0).any():
        raise ValueError("coincident electrons")
    u = np.maximum(1-t, 0)
    a = ((g[:, i]-g[:, j])*d).sum(2)
    same = (i < x.shape[1]//2) == (j < x.shape[1]//2)
    cols = []
    for power in (-1, 0, 1, 2):
        # F_i = d t^power (1-t)^3_+, F_j = -F_i
        h = 2*t**power*u**2*((3+power+a)*u-3*t)
        cols.extend([(h*same).sum(1), (h*~same).sum(1)])
    return np.stack(cols, 1)


def trials():
    cell = C.make_cell(3, "sc", 7, 7, 40.)
    ref = C.hf_energy(cell)
    k, kd, partial = C.occupied_k(cell)
    assert not partial and np.array_equal(k, kd)
    ewald = jax.jit(jax.vmap(C.Ewald.build(cell.A).energy_fn(cell.n)))
    length = cell.A[0, 0]
    np.testing.assert_allclose(cell.A, length*np.eye(3))

    def sample(seed, count):
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        up, dn = (determinant(rng, cell, k, count) for _ in range(2))
        x = np.concatenate([up, dn], axis=1)
        pots = [np.asarray(ewald(chunk.reshape(32, -1))) for chunk in np.split(x, count//32)]
        y = np.concatenate(pots)/cell.n + ref["kinetic_per_electron"]
        raw = time.perf_counter()-start
        start = time.perf_counter()
        g = np.concatenate([gradient(up, k), gradient(dn, k)], axis=1)
        c = periodic(x, g, length)
        info = dict(seed=seed, count=count, raw_s=raw, feature_s=time.perf_counter()-start)
        return y, c, info

    y, c, pilot = sample(290200, 2048)
    start = time.perf_counter()
    coef = fit(y, c)
    pilot.update(fit_s=time.perf_counter()-start, coefficients=coef.tolist(), raw=y.mean())
    pilot_cost = pilot["raw_s"]+pilot["feature_s"]+pilot["fit_s"]
    holdouts = []
    for seed in (290201, 290202):
        y, c, result = sample(seed, 8192)
        start = time.perf_counter()
        result.update(compare(y[:, None], (c@coef)[:, None]))
        result["analysis_s"] = time.perf_counter()-start
        overhead = result["feature_s"]+result["analysis_s"]
        result["warm_efficiency"] = result["variance_factor"]/(1+overhead/result["raw_s"])
        result["with_pilot"] = result["variance_factor"]/(1+(overhead+pilot_cost)/result["raw_s"])
        for name in ("raw", "adjusted"):
            result[name+"_z"] = (result[name]-ref["E_HF_per_electron"])/result[name+"_se"]
        holdouts.append(result)
        print(result, file=sys.stderr)
    return dict(energy_per_electron=ref["E_HF_per_electron"], pilot=pilot, holdouts=holdouts)


if __name__ == "__main__":
    print(json.dumps(trials(), indent=2, allow_nan=False))
