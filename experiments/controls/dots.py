"""Fixed-seed QDot2D diagnostic. Run from a verifier checkout on CPU. Trusted fixtures only."""
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from controls import compare, dot_fields, fit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qrec_verify import continuum as C, quantum_dot as Q

jax.config.update("jax_enable_x64", True)
CHAINS, BLOCK = 512, 16
PILOT, HOLDOUT = 16384, 65536
TRIAL = 3.0049762178962807
CASES = [(2, 1., .94, None), (6, 1., .922, .561), (6, .1, .810, .219)]


def two(p, x):
    return jnp.log1p(jnp.linalg.norm(x[:, :2]-x[:, 2:], axis=1)) - .5*p["alpha"]*(x*x).sum(1)


def trials(case):
    n, omega, alpha, beta = CASES[case]
    inst = Q.small_instance(n//2, n//2, omega)
    apply, params = two, {"alpha": alpha}
    if n == 6:
        data = ROOT/"tests/data/quantum_dot_slater_jastrow.py"
        apply = runpy.run_path(str(data))["build"](inst)
        params["beta"] = beta
    model = SimpleNamespace(apply=apply)
    lp = C.logpsi_fn(model, params)

    @jax.jit
    def features(x):
        grad = jax.grad(lambda y: jnp.real(lp(y)).sum())(x)
        return dot_fields(x.reshape(-1, n, 2), grad.reshape(-1, n, 2), n//2, omega)

    def sample(seed, second, count):
        # Observe the scorer's actual positions and energies in order. The wrapper
        # returns the original batch unchanged. Single scorer per process only.
        batches = []
        original = C._energy_batches

        def record(xs, *args, **kwargs):
            out = original(xs, *args, **kwargs)
            if out[1] is not None:
                raise RuntimeError(out[1])
            batches.append((xs, out[0][0].real))
            return out

        start = time.perf_counter()
        with patch.object(C, "_energy_batches", record):
            card = Q.evaluate(inst, model, params, seed=seed, n_chains=CHAINS,
                              min_samples=count, second=second, method="fdpsi" if second else "revrev",
                              chunk=512, log=lambda *a: None)
        raw_time = time.perf_counter()-start
        start = time.perf_counter()
        if card["stop"] != "budget" or len(batches)*CHAINS*BLOCK != count:
            raise RuntimeError("incomplete")
        energies = np.concatenate([e.reshape(CHAINS, BLOCK) for x, e in batches], axis=1)
        np.testing.assert_allclose(energies.mean(), card["energy_total"], atol=1e-10, rtol=0)
        fields = np.concatenate([np.asarray(features(x)).reshape(CHAINS, BLOCK, -1)
                                 for x, e in batches], axis=1)
        warnings = [g["name"] for g in card["gates"]+card["physics_gates"]
                    if g.get("status", "pass") != "pass" or not g.get("pass", True)]
        info = dict(seed=seed, variant=card["variant"], samples=count, status=card["status"],
                    warnings=warnings, score_sigma=card["sigma_total"], raw_s=raw_time,
                    feature_s=time.perf_counter()-start)
        print(info, file=sys.stderr, flush=True)
        return energies, fields, info

    seed = 290100 + case*10
    y, c, pilot = sample(seed, False, PILOT)
    start = time.perf_counter()
    coeff = fit(y.ravel(), c.reshape(y.size, -1))
    pilot.update(fit_s=time.perf_counter()-start, raw=float(y.mean()), coefficients=coeff.tolist())
    pilot_cost = pilot["raw_s"]+pilot["feature_s"]+pilot["fit_s"]
    tests = []
    for i in range(4):
        y, c, result = sample(seed+i+1, i%2 == 1, HOLDOUT)
        start = time.perf_counter()
        result.update(compare(y, c@coeff))
        result["analysis_s"] = time.perf_counter()-start
        overhead = result["analysis_s"] + result["feature_s"]
        result["warm_efficiency"] = result["variance_factor"]/(1+overhead/result["raw_s"])
        result["with_pilot"] = result["variance_factor"]/(1+(overhead+pilot_cost)/result["raw_s"])
        if n == 2:
            for name in ("raw", "adjusted"):
                result[name+"_z"] = (result[name]-TRIAL)/result[name+"_se"]
        tests.append(result)
    return dict(case=CASES[case], chains=CHAINS, pilot=pilot, holdouts=tests, jax=jax.__version__)


if __name__ == "__main__":
    print(json.dumps(trials(int(sys.argv[1])), indent=2, allow_nan=False, default=float))
