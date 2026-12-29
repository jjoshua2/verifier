"""Full-width PT diagnostic with archived starts. Never produces a score."""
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


def mc_state(st, system, chains, seed):
    return nk.vqs.MCState(score.spin_sampler(system, n_chains=chains),
                          model=st.model, variables=st.variables,
                          sampler_seed=seed, n_samples=chains * 16,
                          n_discard_per_chain=0)


def hot_starts(st, system, path):
    vs = mc_state(st, system, 16, 28222132)
    g = guided.GuidedBurn(vs, path, 26021421)
    for _ in range(8):
        g.advance(8)
    return dict(x=g.x, beta=g.beta)


def starts(vs, hot, held):
    # Take one physical configuration per archived chain per quarter.
    # Use the 16 pilot ladders cyclically, sorted into initial beta order.
    beta = np.asarray(vs.sampler_state.beta)
    order = np.argsort(-hot["beta"], axis=1)
    assert np.array_equal(beta, np.tile(np.take_along_axis(hot["beta"], order, 1), (16, 1)))
    base = hot["x"].reshape(16, 16, 14, 14)[np.arange(16)[:, None], order]
    x = np.stack([np.roll(base[c % 16], divmod(c // 16, 14), axis=(1, 2))
                  for c in range(256)]).reshape(256, 16, 196)
    x[:, 0] = held[:, 47::96].transpose(1, 0, 2).reshape(256, 196)
    assert np.unique(x[:, 0], axis=0).shape[0] == 256
    return x.reshape(-1, 196)


class Timed(guided.GuidedProduction):
    def step(self):
        t = time.perf_counter()
        prev = self.beta.argmax(axis=1)
        super().step()
        p = self.beta.argmax(axis=1)
        now = time.perf_counter()
        self.events.append(dict(t=now - self.begin, guide=now-t,
                                swaps=int(np.sum(p != prev)),
                                guide_changes=int(self.report["physical_changed"])))
        self.slots.append(p)
        print(self.report["sweeps"], self.events[-1], flush=True)


def run(args, st, system):
    guide = args.entry / "state.npz"
    hot = np.load(args.hot) if args.hot else hot_starts(st, system, guide)
    vs = mc_state(st, system, 256, args.seed)
    x = starts(vs, hot, np.load(args.hold)["xs"])
    vs.sampler_state = vs.sampler_state.replace(σ=jnp.array(x, dtype=vs.sampler_state.σ.dtype))
    sampler = Timed(guided.GuidedBurn(vs, guide, args.seed))
    sampler.events, sampler.slots = [], []
    report = dict(chains=256, seed=args.seed, threads=os.getenv("OMP_NUM_THREADS"),
                  start_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  host=st.info, dependencies=research.versions(),
                  hashes={p.name: research.file_digest(p) for p in
                          [args.hold, guide, args.entry / "square.dat", args.entry / "square.so"]},
                  blocks=[], events=sampler.events)
    sampler.begin = time.perf_counter()
    data, probabilities = [], []
    for _ in range(2):
        count = st.host.n_configs
        t = time.perf_counter()
        rows, logp = sampler.sample(16)
        rows = np.asarray(rows)
        dt = time.perf_counter() - t
        report["blocks"].append(dict(seconds=dt, rows=st.host.n_configs-count))
        sampler.check(logp, np.asarray(vs.log_value(rows.reshape(-1, 196))).reshape(logp.shape))
        data.append(rows.copy())
        probabilities.append(logp)
        report["production"] = sampler.report
        np.savez_compressed(args.out.with_suffix(".npz"), initial=x[::16],
                            rows=np.concatenate(data, axis=1), lp=np.concatenate(probabilities, axis=1),
                            slots=np.array(sampler.slots).T,
                            accepts=np.asarray(sampler.state.n_accepted_proc))
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(report["blocks"][-1], sampler.report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entry", type=Path)
    p.add_argument("hold", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hot", type=Path)
    p.add_argument("--seed", type=int, default=9634021)
    args = p.parse_args()
    inst = json.loads((args.entry / "instance.json").read_text())
    st = external.load_state("c:" + str(args.entry / "square.so"), str(args.entry / "square.dat"),
                             inst, chunk=8192)
    try:
        run(args, st, hamiltonians.build(inst))
    finally:
        st.close()
