"""Isolate the older 3D offset. Same archive argument as bench.py, verifier root on PYTHONPATH."""
from tempfile import TemporaryDirectory
import json
import time
import numpy as np
import jax

from qrec_verify import continuum as C
from bench import ROOT, N, build, peak

jax.config.update("jax_enable_x64", True)


def main(tmp):
    x = np.load(ROOT/"cmp/184b_80.npz")["x"][:16]
    gas, lib, P, D = build(tmp)
    import heg
    import export
    from pkg import state
    params = dict(np.load(ROOT/"params/h184b_80.npz"))
    apply = state.build(export.inst((161, 23), 80.))
    grad = jax.jit(jax.grad(lambda q: apply(params, q)[1].sum()))
    g = np.asarray(grad(x))
    native = np.stack([gas.grad(r)[1] for r in x])
    ew = jax.jit(C.Ewald.build(gas.A).energy_fn(N))
    ref = np.array([ew(r) for r in x])
    ref_e = np.array(json.loads((ROOT/"timing/shared_184b_80.json").read_text())["revrev_e"])
    ref_c = np.array(json.loads((ROOT/"timing/own_184b_80.json").read_text())["e"])
    summary = dict(max_gradient_error=peak(native-g),
                   max_Tgrad_error=peak(.5*(native**2-g**2).sum(1)), settings={})
    for kap in (4.05, 5.25, 6.0):
        # setup changes only Ewald parameters here. Explicitly reload the same state.
        gas = heg.Gas((161, 23), 80., lat="fcc", kapL=kap, pick=gas.pick)
        lib.setcap(D(float(params["cap"])))
        args = [np.r_[params["u_same"], params["u_opp"]], np.r_[params["eta_same"], params["eta_opp"]],
                params["pc"], params["ps"], params["T"]]
        lib.setpar(*(P(a) for a in args))
        a = gas.measure(x)
        v, t = (a[key]*N/1e6 for key in ("V", "Kl"))
        big = np.tile(x, (4, 1))
        times = []
        for _ in range(3):
            start = time.perf_counter()
            gas.measure(big)
            times.append((time.perf_counter()-start)/len(big))
        if kap == 4.05:
            np.testing.assert_allclose(v+t, ref_c, atol=1e-10, rtol=0)
        summary["settings"][kap] = dict(max_T_error=peak(ref_e-ref-t), max_V_error=peak(ref-v),
                                       min_V_delta=min(ref-v), max_V_delta=max(ref-v),
                                       max_E_error=peak(ref_e-v-t), seconds_per_row=times)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(tmp)
