"""Check both NetKet callbacks on the same fresh v2 output. No score."""
import argparse
import json
from pathlib import Path
import numpy as np
import netket as nk

from bench import external, hamiltonians, score, research
from qrec_verify import guided


def check(entry, inst, st, seed):
    system = hamiltonians.build(inst)
    vs = nk.vqs.MCState(score.spin_sampler(system, n_chains=32),
                        model=st.model, variables=st.variables,
                        sampler_seed=seed, n_samples=32, n_discard_per_chain=0)
    callback = external.SpinEnergyHost(st.host)
    energy = vs._replace_model(model=st.model.clone(host=callback), variables=vs.variables)
    burn = guided.GuidedBurn(vs, entry/"state.npz", seed)
    burn.advance(2)  # Short path check. No scoring warm-up.
    sampler = guided.GuidedProduction(burn)
    rows, logp = sampler.sample(1)
    x = np.asarray(rows).reshape(-1, 196)
    sampler.check(logp, np.asarray(vs.log_value(x)).reshape(logp.shape))
    energy._samples = vs.samples
    assert energy.samples is vs.samples
    initial = np.array(vs.sampler_state.σ)
    reference, compressed = [
        np.asarray(model.local_estimators(system.hamiltonian, chunk_size=4096).data).ravel()
        for model in (vs, energy)]
    assert np.isfinite(reference).all() and reference.shape == (32,)
    np.testing.assert_array_equal(compressed, reference)
    np.testing.assert_array_equal(initial, vs.sampler_state.σ)
    dense = score.kernel_check(system, st.model, vs.variables, None, x, ek=compressed)
    assert dense["pass"] and callback.work["evaluated"] < callback.work["requested"]
    return dict(seed=seed, protocol=guided.HYBRID, host=st.info,
                version=research.VERSION, max_error=float(abs(compressed-reference).max()),
                dense=dense, work=callback.work, burn=burn.report, production=sampler.report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    args = parser.parse_args()
    inst = json.loads((args.entry/"instance.json").read_text())
    st = external.load_state("c:" + str(args.entry/"square.so"), str(args.entry/"square.dat"),
                             inst, chunk=8192)
    try:
        print(json.dumps(check(args.entry, inst, st, 96341803), indent=2, allow_nan=False))
    finally:
        st.close()
