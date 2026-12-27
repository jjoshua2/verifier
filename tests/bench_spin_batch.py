"""Compile the full spin proposal batch without executing it, then run the bounded path.

Pass a prepared JAX spin directory (instance.json, state.py:build, params.npz).
No score or energy is produced. Use a single device and FP64.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrec_verify import external, hamiltonians, score, research


def benchmark(path, width, seed, sweep):
    import netket as nk
    jax.config.update("jax_enable_x64", True)
    inst = json.loads((path / "instance.json").read_text())
    if not score.is_spin(inst):
        raise ValueError("expected a spin instance")
    system = hamiltonians.build(inst)
    st = external.load_state(f"jax:{path / 'state.py'}:build", str(path / "params.npz"), inst)
    try:
        sampler = score.default_sampler(system, inst)
        n = sampler.n_chains * sampler.n_replicas
        if width < 1 or width >= n:
            raise ValueError("choose a batch smaller than the proposal count")
        x = system.hilbert.random_state(jax.random.key(seed), size=n, dtype=sampler.dtype)
        limited = score.spin_apply(st.model, width)
        result = dict(instance=inst["instance_id"], seed=seed, chains=sampler.n_chains,
                      replicas=sampler.n_replicas, proposals=n, batch=width, jax=jax.__version__,
                      netket=nk.__version__, diagnostic_only=True, claim_ready=False,
                      files={f: research.file_digest(path / f)
                             for f in ("instance.json", "state.py", "params.npz")})
        # CPU XLA buffer assignment predicts intermediate bytes for one log-amplitude
        # call. It is neither peak process RSS nor the memory of an entire sampler.
        for name, fn in (("full", st.model.apply), ("bounded", limited)):
            compiled = jax.jit(fn).lower(st.variables, x).compile()
            size = compiled.memory_analysis().temp_size_in_bytes
            result[name + "_temporary_bytes"] = size
            print(name, "compiled temporary bytes", size, flush=True)
            if name == "bounded":
                values = np.asarray(compiled(st.variables, x))
        # Compare to independent scalar calls, including first and last positions.
        idx = np.linspace(0, n - 1, num=32, dtype=int)
        reference = np.asarray(jax.jit(lambda v, y: jax.lax.map(
            lambda row: st.model.apply(v, row[None, :])[0], y))(st.variables, x[idx]))
        diff = values[idx] - reference
        err = float(np.max(np.abs(np.stack((diff.real, (diff.imag + np.pi) % (2*np.pi) - np.pi)))))
        if not np.isfinite(err) or err > score.REPEAT_CHECK["tol"]:
            raise ValueError(f"singleton mismatch {err}")
        result.update(checked=len(idx), max_diff=err)
        print("max error", err, flush=True)
        if sweep:
            start = time.monotonic()
            vs = nk.vqs.MCState(sampler, apply_fun=limited, variables=st.variables,
                                sampler_seed=seed, n_samples=sampler.n_chains, n_discard_per_chain=0)
            draws = np.asarray(vs.sample(chain_length=1, n_discard_per_chain=0))
            if draws.shape != (sampler.n_chains, 1, system.n_sites):
                raise ValueError(f"unexpected sample shape {draws.shape}")
            lp = np.asarray(vs.log_value(draws[:, 0])).reshape(sampler.n_chains, 1)
            singletons = jax.jit(lambda v, y: jax.lax.map(
                lambda row: st.model.apply(v, row[None, :])[0], y))
            check = score.spin_batch_check(vs, draws, lp, np.arange(len(draws)), singletons, width)
            if not check["pass"]:
                raise ValueError(f"one-sweep check failed {check}")
            result.update(sweeps=1, sweep_size=int(sampler.sweep_size), sweep_check=check,
                          sweep_and_compile_seconds=time.monotonic() - start)
        return result
    finally:
        st.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=82420344)
    parser.add_argument("--sweep", action="store_true")
    a = parser.parse_args()
    print(json.dumps(benchmark(a.path.resolve(), a.batch, a.seed, a.sweep), allow_nan=False))
