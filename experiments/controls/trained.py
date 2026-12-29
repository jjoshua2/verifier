"""Two trained-state diagnostics. Inputs must be the trusted, pinned source archives."""
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from controls import fit, compare


def setup(root, tmp, dim):
    if dim not in (2, 3):
        raise ValueError("expected dimension 2 or 3")
    if dim == 3:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"heg_replay"))
        import bench
        if bench.ROOT != root:
            raise ValueError("pass the archive as the first argument")
        gas, _, _, _ = bench.build(tmp, kap=5.25)
        z = np.load(bench.checked("cmp/184b_80.npz",
                                   "d2a8a45edf1b2cb469c4c31591871f6dfd2c3a69c15585f83d6b87948e23652c"))
        x = z["x"]
        m = gas.measure(x)
        np.testing.assert_allclose(m["Kl"]*184/1.e6, z["kinetic"], atol=1.e-7, rtol=0)

        def sample(y, step, count, seed):
            a = gas.hmc(y, count, 5, step, seed)[1]
            return y, a

        def energy(y):
            v = gas.measure(y)
            return v["E"], v["lp"], v["Kg"]*184/1.e6

        def gradient(y):
            return np.stack([gas.grad(r)[1] for r in y])
        return sample, energy, gradient, x, gas.L, 161

    case = root/"square_114_P_57_57_30"
    path = case/"params.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "79a58f890c8f8bf092bfe17b2cd6ab25719d7010b3c304906a1b7cb92f9d0cc5":
        raise ValueError("wrong 2D state")
    sys.path[:0] = [str(root/"train"), str(case)]
    from engine import Engine
    from model import make_cfg
    params = dict(np.load(path))
    cfg = make_cfg(nup=57, ndn=57, layers=sum(k.startswith("ws") for k in params),
                   K=params["u"].shape[1], npw=params["pw"].shape[0], H=params["b0"].size, rs=30.)
    engine = Engine(cfg, params, "double")
    data = case/"checks/compare-evaluators.npz"
    if hashlib.sha256(data.read_bytes()).hexdigest() != "4564b738cb8fd561942d868adba7bfa945babb9c4f8fd99bf26db00ba4429d79":
        raise ValueError("wrong 2D starts")
    z = np.load(data)
    x = z["x"]
    _, _, _, l, g = engine.energy(params, x)
    np.testing.assert_allclose(l+g, z["kinetic"], atol=1.e-7, rtol=0)

    def sample(y, step, count, seed):
        return engine.sample(params, y, step, count, 25*(5/30)**1.55, seed)

    def energy(y):
        e, log, _, l, g = engine.energy(params, y)
        return e*1.e6/114, log, -g

    def gradient(y):
        return engine.run(params, y, 1)[2]
    return sample, energy, gradient, x, cfg.L*30., 57


def calibrate(setup_result, dim):
    sample, energy, gradient, x, length, up = setup_result
    for i, step in enumerate([4., 8., 12.] if dim == 3 else [6., 12., 24.]):
        y = np.tile(x[:16], (2, 1))
        start = time.perf_counter()
        y, a = sample(y, step, 8 if dim == 3 else 24, 290601+i)
        sample_s = time.perf_counter()-start
        e, lp, kg = energy(y)
        g = gradient(y)
        print(json.dumps(dict(step=step, acceptance=a, sample_s=sample_s,
                              total_s=time.perf_counter()-start, mean=e.mean(), sd=e.std(),
                              max_gradient_norm_error=np.max(np.abs(.5*(g*g).sum(1)-kg)))), flush=True)


def fields(x, g, length, up):
    """Compact pair flux in square or primitive fcc. The radius is the inradius."""
    n, dim = x.shape[1:]
    i, j = np.triu_indices(n, 1)
    d = x[:, i]-x[:, j]
    d -= length*np.rint(d/length)
    radius = length/2
    if dim == 3:
        # fcc translations are the conventional cubic lattice plus face centers.
        # Choose the nearest face if the two largest absolute coordinates sum to > L/2.
        a = abs(d)
        smallest = a.argmin(2)
        mask = a.sum(2)-a.min(2) > length/2
        change = mask[..., None] & (np.arange(3) != smallest[..., None])
        d -= np.where(change, length/2*np.sign(d), 0.)
        radius = length/np.sqrt(8)
    t = np.linalg.norm(d, axis=2)/radius
    if (t == 0).any():
        raise ValueError("coincident electrons")
    u = np.maximum(1-t, 0)
    dot = ((g[:, i]-g[:, j])*d).sum(2)
    same = (i < up) == (j < up)
    cols = []
    for power in range(2-dim, 3):
        c = 2*t**power*u**2*((dim+power+dot)*u-3*t)
        cols.extend((c[:, same].sum(1), c[:, ~same].sum(1)))
    return np.stack(cols, 1)


def measure_state(fixture, dim):
    sample, energy, gradient, x, length, up = fixture
    # Single frozen protocol per state. No pilot or holdout shares an archived start.
    step, burn, thin = (12., 96, 8) if dim == 2 else (4., 32, 2)
    reference = (-31959.84, .12) if dim == 2 else (-9424.91343, .117)
    result = dict(dimension=dim, step=step, burn=burn, thin=thin, reference=reference, trials=[])
    for run, (lo, hi) in enumerate(((0, 4), (4, 10), (10, 16))):
        seed = 290700 + 1000*dim + run*100
        start = time.perf_counter()
        y = np.repeat(x[lo:hi], 8, axis=0)
        y, warm = sample(y, step, burn, seed)
        acc, batches = [], []
        for i in range(16):
            y, a = sample(y, step, thin, seed+i+1)
            batches.append(y.copy())
            acc.append(a)
        draws = np.stack(batches, 1)
        moved = (np.diff(draws, axis=1) != 0).any(2).mean(1)
        rows = draws.reshape(-1, x.shape[1])
        e, lp, kg = energy(rows)
        raw = e.reshape(len(y), -1)
        elapsed = time.perf_counter()-start
        t = time.perf_counter()
        g = gradient(rows)
        norms = .5*(g*g).sum(1)
        np.testing.assert_allclose(norms, kg, rtol=1.e-8, atol=1.e-9)
        shape = (len(rows), -1, dim)
        c = np.concatenate([fields(r, v, length, up) for r, v in
                            zip(np.split(rows.reshape(shape), len(y)), np.split(g.reshape(shape), len(y)))])
        info = dict(seed=seed, rows=len(rows), parents=[lo, hi], chains=len(y), raw_s=elapsed,
                    mean=e.mean(), warm_accept=warm, acceptance=np.mean(acc), min_move=moved.min(),
                    log_range=[lp.min(), lp.max()], max_grad_kinetic_error=abs(norms-kg).max(),
                    raw_first_half=raw[:, :8].mean(), raw_second_half=raw[:, 8:].mean())
        if run == 0:
            beta = fit(e, c)
            info.update(coefficients=beta.tolist(), extra_s=time.perf_counter()-t)
            pilot = elapsed+info["extra_s"]
        else:
            shift = (c@beta).reshape(raw.shape)
            summary = compare(raw, shift)
            groups = compare(raw.reshape(hi-lo, -1), shift.reshape(hi-lo, -1))
            extra = time.perf_counter()-t
            for stats in (summary, groups):
                for name in ("raw", "adjusted"):
                    stats[name+"_z"] = (stats[name]-reference[0])/np.hypot(stats[name+"_se"], reference[1])
                stats["warm_efficiency"] = stats["variance_factor"]*elapsed/(elapsed+extra)
                stats["with_pilot"] = stats["variance_factor"]*elapsed/(elapsed+extra+pilot)
            info.update(chains_result=summary, parents_result=groups, extra_s=extra,
                        chain_means=raw.mean(1).tolist(), chain_shifts=shift.mean(1).tolist())
        print(info["seed"], info["mean"], info["acceptance"], info["min_move"], elapsed,
              info.get("chains_result"), file=sys.stderr, flush=True)
        result["trials"].append(info)
    return result


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        dim = int(sys.argv[2])
        fixture = setup(Path(sys.argv[1]).resolve(), work, dim)
        if "--calibrate" in sys.argv:
            calibrate(fixture, dim)
        else:
            print(json.dumps(measure_state(fixture, dim), allow_nan=False, indent=2))
