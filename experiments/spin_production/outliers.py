"""Rebuild the most extreme local energies from the original JAX wavefunction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


def child(entry):
    import jax
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, str(entry))
    from state import build
    evaluate = jax.jit(build(json.loads((entry/"instance.json").read_text())))
    weights = dict(np.load(entry/"state.npz"))
    x = np.frombuffer(sys.stdin.buffer.read(), np.int8).reshape(-1, 196)
    z = np.asarray(evaluate(weights, x))
    sys.stdout.buffer.write(z.astype(np.complex128).tobytes())


def replay(entry, samples):
    from qrec_verify import isolate
    rows = np.load(samples/"full.npz")["rows"]
    energies = np.concatenate([np.load(samples/f"control{i}.npz")["controls"][:, :, 2]
                               for i in (0, 1)], axis=1)
    order = np.argsort(-np.abs(energies.ravel()-np.median(energies)))[:8]
    x = rows.reshape(-1, 196)[order]
    # Build all off-diagonal exchanges directly in S.S units. Same-spin
    # pairs contribute to the diagonal only. Do not use the C host or NetKet.
    K = np.load(entry/"state.npz")["K"]
    i, j = np.nonzero(np.triu(K))
    args = []
    for s in x:
        mask = s[i] != s[j]
        y = np.repeat(s[None, :], mask.sum()+1, axis=0)
        a = np.arange(1, len(y))
        y[a, i[mask]] *= -1
        y[a, j[mask]] *= -1
        args.append((y, K[i[mask], j[mask]]/2))
    inputs = np.concatenate([a[0] for a in args])
    cmd, isolation = isolate.child_argv([sys.executable, __file__, str(entry), "--child"], [str(entry)])
    output = subprocess.check_output(cmd, input=inputs.astype(np.int8).tobytes())
    z = np.frombuffer(output, dtype=np.complex128)
    assert z.shape == (len(inputs),) and np.isfinite(z).all()
    values = []
    for (y, coeff), idx in zip(args, order):
        energy = (y[0] @ K @ y[0]/8 + coeff @ np.exp(z[1:len(y)]-z[0]))/196
        z = z[len(y):]
        c, t = np.unravel_index(idx, energies.shape)
        delta = abs(energy-energies[c,t])
        values.append(dict(chain=int(c), draw=int(t)+1, jax=energy.real, solver=energies[c,t],
                           imag=energy.imag, error=delta))
    return dict(rows=len(inputs), isolation=isolation, state_sha256=hashlib.sha256(
        (entry/"state.py").read_bytes()).hexdigest(), values=values,
        max_error=max(a["error"] for a in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("samples", type=Path, nargs="?")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        child(args.entry.resolve())
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        result = replay(args.entry.resolve(), args.samples)
        print(json.dumps(result, indent=2, allow_nan=False))
        assert result["max_error"] <= 1e-8
