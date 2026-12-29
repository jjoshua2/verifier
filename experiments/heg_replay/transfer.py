"""New stress geometries after choosing a step pair on the archived configurations."""
from tempfile import TemporaryDirectory
import json
import numpy as np

from bench import build, ROOT, N, H, peak


def test(tmp):
    gas, lib, p, scalar = build(tmp, kap=5.25)
    x = np.load(ROOT/"cmp/184b_80.npz")["x"][:16].copy()
    # These are dependent stress rows, not additional sampling evidence.
    x += np.random.default_rng(290310).normal(size=x.shape)
    f = (x.reshape(16, N, 3) @ gas.Ai) % 1
    summary = {}
    for scale in (1., .9, .7, .5):
        y = np.ascontiguousarray(((.5+scale*(f-.5)) @ gas.A).reshape(x.shape))
        ref = gas.measure(y)
        err = {}
        for step in (1, 2, 4):
            u = np.zeros((len(y), 4))
            ratios = np.empty((len(y), N*6))
            lib.stencil(len(y), p(y), scalar(H*step), 1, p(u), p(ratios))
            peak(ratios)
            peak(u)
            err[step] = u[:, 3]-ref["Kl"]*N/1e6
        extrap = (4*err[2]-err[4])/3
        summary[scale] = dict(kg=(ref["Kg"]*N/1e6).tolist(), kinetic=(ref["Kl"]*N/1e6).tolist(),
                              error_h=err[1].tolist(), error_extrapolated=extrap.tolist(),
                              max_h=peak(err[1]), max_extrapolated=peak(extrap))
    return summary


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(test(tmp), indent=2, allow_nan=False))
