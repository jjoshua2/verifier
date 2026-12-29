"""Compare offline controls with ordinary isolated NetKet on fresh draws."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import external, hamiltonians, score

jax.config.update("jax_enable_x64", True)


def compare(args, st, system):
    blocks = np.concatenate([np.load(p)["controls"] for p in args.controls], axis=1)
    x = np.load(args.samples)["rows"]
    # Preassigned random sample plus the largest absolute energy departure.
    energy = blocks[:, :, 2].ravel()
    i = np.random.default_rng(691634).choice(len(energy), size=32, replace=False)
    i = np.unique(np.append(i, np.argmax(np.abs(energy-np.median(energy)))))
    rows = np.ascontiguousarray(x.reshape(-1, 196)[i])
    ek = score.generic_local_energy(system, st.model, st.variables, rows, chunk=4096)/784
    delta = np.abs(energy[i]-ek)
    assert np.isfinite(ek).all() and delta.max() < 1e-8
    return dict(indices=i.tolist(), energy_per_site=ek.real.tolist(), max_error=delta.max(),
                max_imag=abs(ek.imag).max(), rows=st.host.n_configs,
                sha256=hashlib.sha256(rows.tobytes()).hexdigest(), host=st.info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entry", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("controls", type=Path, nargs=2)
    args = p.parse_args()
    inst = json.loads((args.entry/"instance.json").read_text())
    st = external.load_state("c:" + str(args.entry/"square.so"), str(args.entry/"square.dat"),
                             inst, chunk=8192)
    try:
        print(json.dumps(compare(args, st, hamiltonians.build(inst)), indent=2, allow_nan=False))
    finally:
        st.close()
