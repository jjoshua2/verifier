"""Fixed-work timing probe on the frozen square host. No energy estimate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import external, guided, hamiltonians, research, score

jax.config.update("jax_enable_x64", True)


def run(args, inst, st):
    system = hamiltonians.build(inst)
    sampler = score.spin_sampler(system, n_chains=args.chains)
    vs = nk.vqs.MCState(sampler, model=st.model, variables=st.variables,
                        sampler_seed=args.seed, n_samples=args.chains * 16,
                        n_discard_per_chain=0)
    # Start physical replicas on archived rows, leave others random.
    x = np.array(vs.sampler_state.σ)
    ref = np.load(args.entry / "ref-57013.npz")
    x[::16] = ref["x"][np.arange(args.chains) % len(ref["x"])]
    vs.sampler_state = vs.sampler_state.replace(σ=jnp.asarray(x))
    report = dict(chains=args.chains, replicas=16, seed=args.seed, steps=args.steps,
                  start_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  threads=os.getenv("OMP_NUM_THREADS"), host=st.info, dependencies=research.versions(),
                  hashes={p: research.file_digest(args.entry / p)
                          for p in ("state.npz", "square.dat", "square.cpp", "square.so", "ref-57013.npz")})
    if args.mode == "hybrid":
        burn = guided.GuidedBurn(vs, args.entry / "state.npz", args.seed)
        production = guided.GuidedProduction(burn)
    times = []
    for iteration in range(args.repeats + 1):
        start = vs.sampler_state
        physical = np.asarray(start.σ).reshape(args.chains, 16, 196)[
            np.arange(args.chains), np.asarray(start.beta_0_index)].copy()
        before = st.host.n_configs
        t = time.perf_counter()
        if args.mode == "ordinary":
            rows = vs.sample(chain_length=args.steps, n_discard_per_chain=0)
        else:
            rows, logp = production.sample(args.steps)
        rows = np.asarray(rows)
        dt = time.perf_counter() - t
        count = st.host.n_configs - before
        assert rows.shape == (args.chains, args.steps, 196) and not rows.sum(axis=2).any()
        if args.mode == "hybrid":
            production.check(logp, np.asarray(vs.log_value(rows.reshape(-1, 196))).reshape(logp.shape))
        np.testing.assert_array_equal(physical, np.asarray(start.σ).reshape(args.chains, 16, 196)[
            np.arange(args.chains), np.asarray(start.beta_0_index)])
        changed = np.any(np.diff(np.concatenate((physical[:, None], rows), axis=1), axis=1), axis=2)
        times.append(dict(seconds=dt, rows=count, changed=int(changed.sum())))
        print(iteration, times[-1], file=sys.stderr, flush=True)
    report.update(mode=args.mode, cold=times[0], warm=times[1:],
                  median_s=float(np.median([t["seconds"] for t in times[1:]])))
    if args.mode == "hybrid":
        report["production"] = production.report
    # Exercise the actual first estimator on the last timed block. No energies
    # are selected or reported. This is intentionally outside sampler timings.
    local = vs.local_estimators(system.hamiltonian, chunk_size=4096)
    flat = rows.reshape(-1, 196)
    ek = np.asarray(local.data).ravel()
    report["energy_check"] = score.kernel_check(
        system, st.model, vs.variables, None, flat[:32], ek=ek[:32])
    assert report["energy_check"]["pass"] and np.isfinite(ek).all()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["ordinary", "hybrid"])
    p.add_argument("entry", type=Path)
    p.add_argument("--chains", type=int, default=32)
    p.add_argument("--seed", type=int, default=126341)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    inst = json.loads((args.entry / "instance.json").read_text())
    st = external.load_state("c:" + str(args.entry / "square.so"), str(args.entry / "square.dat"),
                             inst, chunk=8192)
    try:
        print(json.dumps(run(args, inst, st), indent=2, allow_nan=False))
    finally:
        st.close()
