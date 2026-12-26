"""Replay an FP32 or accelerated evaluator's fixtures with the packaged state in x64 mode."""
from __future__ import annotations

import math

import numpy as np

from . import external as EX, hamiltonians as Hm, molecule as MOL, score as SC


def vector(x, n, name):
    a = np.asarray(x)
    if a.shape != (n,) or a.dtype.kind not in "fci" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain exactly {n} finite values with shape ({n},)")
    return a.astype(np.complex128)


def compare(reference, candidate, *, atol, rtol, phase_offset=False):
    """Use absolute error on log amplitudes and wrapped phases, mixed tolerances on energies."""
    if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("expected finite nonnegative tolerances")
    n = len(reference["logpsi"])
    if not n or candidate.keys() != reference.keys():
        raise ValueError("need nonempty outputs for the same observables")
    ref, got = (vector(data["logpsi"], n, "logpsi") for data in (reference, candidate))
    diff = got - ref
    offset = float(np.angle(np.exp(1j * diff[0].imag))) if phase_offset else 0.0
    result = dict(n=n, atol=atol, rtol=rtol, phase_offset=offset, checks={})

    def check(name, error, limit):
        worst = int(np.argmax(np.abs(error)))
        result["checks"][name] = {"max_abs": float(abs(error[worst])), "index": worst,
                                  "pass": bool(np.all(np.abs(error) <= limit))}

    check("log_abs", diff.real, atol)
    check("phase", np.angle(np.exp(1j * (diff.imag - offset))), atol)
    for k in sorted(reference.keys() - {"logpsi"}):
        expected = vector(reference[k], n, k)
        check(k, vector(candidate[k], n, k) - expected, atol + rtol * np.abs(expected))
    result["pass"] = all(c["pass"] for c in result["checks"].values())
    return result


def replay(inst, state, path, *, atol, rtol, phase_offset=False, chunk=16):
    import jax
    import jax.numpy as jnp

    if chunk < 1:
        raise ValueError("chunk size must be positive")
    with np.load(path, allow_pickle=False) as z:
        if "x" not in z or "logpsi" not in z:
            raise ValueError("expected NPZ arrays x, logpsi")
        x = z["x"]
        candidate = {k: z[k] for k in z.files if k != "x"}
    continuous = EX.continuous(inst)
    optional = "kinetic" if continuous else "eloc"
    unknown = candidate.keys() - {"logpsi", optional}
    if unknown:
        raise ValueError(f"unexpected outputs {sorted(unknown)} (optional: {optional})")
    if x.ndim != 2 or not len(x) or x.shape[1] != EX.n_dof(inst) or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty finite matrix of configurations for this instance")
    if x.dtype.kind not in "iuf":
        raise ValueError("x must be real")
    if continuous:
        x = x.astype(np.float64)
    elif not np.isin(x, (-1, 1) if SC.is_spin(inst) else (0, 1)).all():
        raise ValueError("invalid lattice configuration values")
    model, variables = state.model, state.variables
    lp = jax.jit(lambda y: model.apply(variables, y))
    fns = {"logpsi": lp}
    if "kinetic" in candidate:
        fns["kinetic"] = jax.jit(lambda y: MOL.kinetic_parts_batched(lp, x.shape[1], "revrev")(y)[0])
    if "eloc" in candidate:
        system = Hm.build(inst)
        fns["eloc"] = lambda y: SC.generic_local_energy(system, model, variables, y)
    reference = {key: np.concatenate([np.asarray(fn(jnp.asarray(x[i:i + chunk])))
                                      for i in range(0, len(x), chunk)]) for key, fn in fns.items()}
    result = compare(reference, candidate, atol=atol, rtol=rtol, phase_offset=phase_offset)
    result.update(instance_id=inst["instance_id"], diagnostic_only=True,
                  candidate_dtypes={k: str(v.dtype) for k, v in candidate.items()},
                  reference_dtypes={k: str(v.dtype) for k, v in reference.items()})
    return result
