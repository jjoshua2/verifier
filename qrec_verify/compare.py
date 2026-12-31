"""Replay an FP32 or accelerated evaluator's fixtures with the packaged state in x64 mode."""
from __future__ import annotations

import math

import numpy as np

from . import bosons as B, external as EX, hamiltonians as Hm, molecule as MOL, score as SC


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
        if not np.isfinite(np.abs(error)).all() or not np.isfinite(limit).all():
            raise ValueError(f"nonfinite {name} difference or tolerance")
        worst = int(np.argmax(np.abs(error)))
        peak = float(abs(error[worst]))
        limits = np.broadcast_to(limit, error.shape)
        failed = np.flatnonzero(np.abs(error) > limits)
        item = result["checks"][name] = {
            "max_abs": peak, "index": worst, "mean_real": float(np.sum(error.real / n)),
            "rms": peak * float(np.sqrt(np.mean((np.abs(error)/peak)**2))) if peak else 0.,
            "failed_count": int(len(failed)), "pass": not len(failed),
        }
        # The largest absolute error can pass at large |reference| while
        # a smaller one elsewhere exceeds its own relative tolerance.
        if len(failed):
            item["failed_indices"] = failed[:32].tolist()
            i = int(np.argmax(np.abs(error) - limits))
            item["worst_failure"] = dict(index=i, abs_error=float(abs(error[i])), limit=float(limits[i]))

    check("log_abs", diff.real, atol)
    check("phase", np.angle(np.exp(1j * (diff.imag - offset))), atol)
    for k in sorted(reference.keys() - {"logpsi"}):
        expected = vector(reference[k], n, k)
        check(k, vector(candidate[k], n, k) - expected, atol + rtol * np.abs(expected))
    result["pass"] = all(c["pass"] for c in result["checks"].values())
    return result


def heg_stencil(lp, h):
    """Fourth-order differences of psi, for fixture screening only.

    Form psi(x+dx)/psi(x)-1, including phase. Take derivatives of psi
    itself, never of log psi across a sign change. Keep only one
    coordinate's shifts at a time, independent of the number of axes.
    """
    import jax
    import jax.numpy as jnp

    def parts(x):
        base = lp(x)

        def body(j, acc):
            dx = jnp.zeros_like(x).at[:, j].set(h)

            def shifts(step):
                plus = jnp.expm1(lp(x+step) - base)
                minus = jnp.expm1(lp(x-step) - base)
                return plus + minus, plus - minus
            a, da = shifts(dx)
            b, db = shifts(2*dx)
            return acc[0] + (16*a - b), acc[1] + jnp.abs(8*da - db)**2
        lap, norm = jax.lax.fori_loop(0, x.shape[1], body,
                                     (jnp.zeros(len(x), jnp.complex128), jnp.zeros(len(x), jnp.float64)))
        return -lap/(24*h*h), norm/(288*h*h)
    return parts


def replay(inst, state, path, *, atol, rtol, phase_offset=False, chunk=16, heg_fd_screen=False):
    import jax
    import jax.numpy as jnp

    if chunk < 1:
        raise ValueError("chunk size must be positive")
    with np.load(path, allow_pickle=False) as z:
        if "x" not in z or "logpsi" not in z:
            raise ValueError("expected NPZ arrays x, logpsi")
        x = z["x"]
        candidate = {k: z[k] for k in z.files if k != "x"}
    from . import continuum as CT
    continuous = EX.continuous(inst)
    gas = inst["model"] in CT.HEG_MODELS
    optional = {"kinetic", "t_grad", "eloc"} if gas else {"kinetic" if continuous else "eloc"}
    unknown = candidate.keys() - ({"logpsi"} | optional)
    if unknown:
        raise ValueError(f"unexpected outputs {sorted(unknown)} (optional: {sorted(optional)})")
    if heg_fd_screen and (not gas or "kinetic" not in candidate):
        raise ValueError("--heg-fd-screen requires an HEG fixture with kinetic")
    if gas and ("eloc" in candidate or "t_grad" in candidate) and "kinetic" not in candidate:
        raise ValueError("HEG eloc and t_grad require kinetic on the same rows")
    if x.ndim != 2 or not len(x) or x.shape[1] != EX.n_dof(inst) or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty finite matrix of configurations for this instance")
    if x.dtype.kind not in "iuf":
        raise ValueError("x must be real")
    if continuous:
        x = x.astype(np.float64)
    elif inst["model"] in B.MODELS:
        p, n = B.params(inst), int(inst["n_sites"])
        if np.any(x < 0) or np.any(x > B.MAX_OCC) or np.any(x != np.floor(x)):
            raise ValueError("expected integer occupations within the boson cutoff")
        x = x.astype(np.int8)
        if inst["model"] == "BoseHubbard":
            if np.any(x.sum(axis=1) != p["n_b"]):
                raise ValueError("wrong number of bosons")
        else:
            # Down then up (if spinful), followed by one phonon number per site.
            for i, count in enumerate((p["n_dn"], p["n_up"])):
                if count is not None:
                    block = x[:, i*n:(i+1)*n]
                    if np.any(block > 1) or np.any(block.sum(axis=1) != count):
                        raise ValueError("invalid fermion occupations or particle count")
    elif not np.isin(x, (-1, 1) if SC.is_spin(inst) else (0, 1)).all():
        raise ValueError("invalid lattice configuration values")
    model, variables = state.model, state.variables
    lp = jax.jit(lambda y: model.apply(variables, y))
    chunks = [x[i:i + chunk] for i in range(0, len(x), chunk)]

    def run(fn):
        return np.concatenate([np.asarray(fn(jnp.asarray(batch))) for batch in chunks])

    for key, values in candidate.items():
        vector(values, len(x), key)
    reference = {"logpsi": run(lp)}
    if "kinetic" in candidate:
        if heg_fd_screen:
            h = 4 * CT.fd_step(CT.cell_from_instance(inst))
            parts = heg_stencil(lp, h)
        else:
            parts = MOL.kinetic_parts_batched(lp, x.shape[1], "revrev")
        if "t_grad" in candidate:
            both = jax.jit(parts)
            arrays = [jax.device_get(both(jnp.asarray(batch))) for batch in chunks]
            reference["kinetic"], reference["t_grad"] = map(np.concatenate, zip(*arrays))
        else:
            reference["kinetic"] = run(jax.jit(lambda y: parts(y)[0]))
    if "eloc" in candidate:
        if gas:
            cell = CT.cell_from_instance(inst)
            potential = jax.jit(jax.vmap(CT.Ewald.build(cell.A).energy_fn(cell.n)))
            reference["eloc"] = reference["kinetic"] + run(potential)
        else:
            system = Hm.build(inst)
            reference["eloc"] = run(lambda y: SC.generic_local_energy(system, model, variables, y))
    result = compare(reference, candidate, atol=atol, rtol=rtol, phase_offset=phase_offset)
    if "kinetic" in candidate:
        result["kinetic_reference"] = "fd4_screen" if heg_fd_screen else "revrev"
        if heg_fd_screen:
            result.update(step_bohr=h, autodiff_checked=False, qualified=False,
                          note="Finite differences can fail near contacts or nodes. Check the same rows "
                               "without --heg-fd-screen before drawing a conclusion.")
    result.update(instance_id=inst["instance_id"], diagnostic_only=True,
                  candidate_dtypes={k: str(v.dtype) for k, v in candidate.items()},
                  reference_dtypes={k: str(v.dtype) for k, v in reference.items()})
    return result
