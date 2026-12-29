"""Diagnostic truncation sweep. Do not tune the verifier's step on scored samples."""
import json
from tempfile import TemporaryDirectory

import numpy as np

from bench import build, ROOT, H, N, peak


def scan(tmp):
    gas, lib, ptr, scalar = build(tmp)
    archive = np.load(ROOT/"cmp/184b_80.npz")
    x, ref = archive["x"], archive["kinetic"]
    kg = gas.measure(x)["Kg"]*N/1.e6
    errors, extrapolated = {}, {}
    for scale in (.5, 1., 2., 4., 8.):
        out = np.zeros((len(x), 4))
        ratios = np.empty((len(x), N*6))
        lib.stencil(len(x), ptr(x), scalar(H*scale), 1, ptr(out), ptr(ratios))
        peak(out)
        peak(ratios)
        errors[scale] = out[:, 3]-ref
        if scale > .5:
            extrapolated[scale] = (4*errors[scale/2]-errors[scale])/3
    return dict(step=H, kinetic=ref.tolist(), t_grad=kg.tolist(),
                errors={k: v.tolist() for k, v in errors.items()},
                richardson={k: v.tolist() for k, v in extrapolated.items()})


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(scan(tmp), indent=2, allow_nan=False))
