"""Compare the same NetKet estimator with and without C callback run compression."""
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
from qrec_verify import external, hamiltonians, research, score

jax.config.update("jax_enable_x64", True)


def run(args, inst, st):
    system = hamiltonians.build(inst)
    sampler = score.spin_sampler(system, n_chains=32)
    vs = nk.vqs.MCState(sampler, model=st.model, variables=st.variables, sampler_seed=319,
                        n_samples=32, n_discard_per_chain=0)
    runs = external.SpinEnergyHost(st.host)
    dedup = vs._replace_model(model=st.model.clone(host=runs), variables=vs.variables)
    report = dict(threads=os.getenv("OMP_NUM_THREADS"), chunk=4096, host=st.info,
                  hashes={p.name: research.file_digest(p) for p in
                          (args.entry/"square.so", args.entry/"square.dat")},
                  versions=research.versions(), batches=[])
    ref = np.load(args.entry/"ref-57013.npz")["x"]
    hard = np.load(args.entry/"nodes.npz")["x"]
    trajectory = np.load(args.samples)["rows"]
    if args.v2:
        # Archived chain IDs are zero-based and draw numbers start at 1.
        extreme = json.loads((args.samples.parent / "outliers.json").read_text())["values"]
        stress = np.array([trajectory[t["chain"], t["draw"]-1] for t in extreme])
        cold = np.concatenate([hard, stress, ref[:21]])
        i = np.arange(256)
        batches = np.split(trajectory[i, i % 32], 8)
    else:
        cold = np.concatenate([hard, ref[:29]])
        i = np.arange(128)
        batches = np.split(trajectory[2*i, i % 16], 4)
    for b, rows in enumerate([cold, *batches]):
        rows = np.ascontiguousarray(rows, dtype=np.int8)
        vs._samples = jnp.asarray(rows.reshape(32, 1, 196))
        dedup._samples = vs.samples
        pair = [("plain", vs), ("dedup", dedup)]
        if b%2:
            pair.reverse()
        result = dict(sha256=hashlib.sha256(rows.tobytes()).hexdigest(), cold=b==0)
        energies = {}
        work = runs.work.copy()
        for name, state in pair:
            count = st.host.n_configs
            t = time.perf_counter()
            eloc = state.local_estimators(system.hamiltonian, chunk_size=4096)
            energies[name] = np.asarray(eloc.data).reshape(-1)
            result[name] = dict(seconds=time.perf_counter()-t, rows=st.host.n_configs-count)
        result["work"] = {k: v-work[k] for k,v in runs.work.items()}
        assert result["plain"]["rows"] == result["work"]["requested"]
        assert result["dedup"]["rows"] == result["work"]["evaluated"]
        assert np.isfinite(energies["plain"]).all()
        np.testing.assert_array_equal(energies["plain"], energies["dedup"])
        result["max_error"] = float(np.max(np.abs(energies["plain"]-energies["dedup"])))
        result["energy_per_site"] = (energies["plain"].real/784).tolist()
        result["imag_max"] = float(abs(energies["plain"].imag).max())
        if args.v2 and b == 0:
            err = abs(np.array(result["energy_per_site"])[3:11] - [t["jax"] for t in extreme])
            assert len(hard) == 3 and err.shape == (8,) and err.max() <= 1.e-8
            report["extreme_error"] = float(err.max())
        report["batches"].append(result)
        print(b, result["plain"], result["dedup"], file=sys.stderr, flush=True)
    warm = report["batches"][1:]
    for k in ("rows", "seconds"):
        report[k+"_ratio"] = sum(b["plain"][k] for b in warm)/sum(b["dedup"][k] for b in warm)
    report["trajectory_sha256"] = research.file_digest(args.samples)
    report["warm_rows_saved"] = 1-1/report["rows_ratio"]
    if args.v2:
        assert report["warm_rows_saved"] >= .2
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entry", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("--v2", action="store_true", help="cover all v2 chains plus outliers.json")
    args = p.parse_args()
    inst = json.loads((args.entry/"instance.json").read_text())
    st = external.load_state("c:" + str(args.entry/"square.so"), str(args.entry/"square.dat"),
                             inst, chunk=8192)
    try:
        print(json.dumps(run(args, inst, st), indent=2, allow_nan=False))
    finally:
        st.close()
