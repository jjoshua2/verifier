"""Low-cost screening on fixed inputs. Never create an energy estimate or scorecard."""
from pathlib import Path
import time

import numpy as np

from . import continuum as CT, external as EX, hamiltonians as Hm, instance as I
from . import measure as Me, molecule as MOL, research as R, score as SC

N = 8


def _mps(inst, path, out):
    from . import mps
    state = mps.load(path, inst)
    if inst["model"] in I.MOLECULE_MODELS:      # no MPO: the contraction of mps_chem.py, which needs charges
        from . import chem, mps_chem
        p = chem.params(inst)
        qs = mps_chem.charges(state.tensors(), (p["n_up"], p["n_dn"]))
        out.update(route="mps, Gaussian hydrogen", checkpoint_sha256=state.sha256, chi_max=state.chi_max,
                   n_orbitals=state.n_sites, cost=mps_chem.cost(qs), scope="file layout, orbitals and particle numbers only")
        out["checks"].append({"name": "format", "pass": True})
        return
    op = mps.build_mpo(inst, state.order)
    # The dense estimate is only a planning aid. Charge blocks can cost much less.
    cost = mps.cost_estimate(state.bond_dims, op.bond_dims, mps.BASES[state.basis],
                             16 if state.dtype == "complex128" else 8)
    out.update(route="mps", checkpoint_sha256=state.sha256, chi_max=state.chi_max, dense_cost=cost,
               scope="file layout, site count, basis and MPO construction only")
    out["checks"].append({"name": "format", "pass": True})


def _basis(inst, spec, out):
    from . import chem, chem_large
    params = chem.params(inst)
    mol, _ = chem_large.preflight(inst)
    n = int(mol.nao)
    if params["n_up"] != params["n_dn"] and inst["model"] in ("Hchain", "Hsheet"):
        raise ValueError("the Gaussian scorer requires equal spin counts")
    out.update(route="Gaussian hydrogen", n_orbitals=n, factorised=n > chem.MAX_ORBITALS)
    kind, path = EX.parse_spec(spec)
    if kind != "det":
        if n > chem.MAX_ORBITALS:
            out["scope"] = "log psi, and local energies with random excitations (chem_sampled.py) against plain loops"
        return False
    # Avoid _load_det here. It constructs all integrals before the shape check.
    phi = chem_large.load_det_state(path, inst)
    for spin in ("dn", "up"):
        a = phi["phi_" + spin]
        cols = params["n_" + spin]
        if a.shape != (n, cols) or not np.isfinite(a).all() or np.linalg.matrix_rank(a) != cols:
            raise ValueError(f"expected finite, full-rank phi_{spin} of shape {(n, cols)}")
    out.update(scope="basis, overlap and determinant matrices only, no integrals or sampling",
               checkpoint_sha256=R.file_digest(path))
    out["checks"].append({"name": "determinants", "pass": True})
    return True


def _inputs(inst, seed):
    import jax
    rng = np.random.default_rng(seed)
    if inst["model"] in I.HEG_MODELS:
        cell = CT.cell_from_instance(inst)
        x = (rng.random((N, cell.n, cell.dim)) @ cell.A).reshape(N, -1)
        return x, cell
    if inst["model"] == "QDot2D":
        from . import quantum_dot as QD
        dot = QD.dot_of(inst)
        return QD.start_positions(rng, dot, N, QD.rms_radius(dot) / np.sqrt(2)), dot
    if inst["model"] in I.SOLID_MODELS:
        from . import solids
        cell = solids.solid_of(inst)
        return (rng.random((N, cell.n, 3)) @ cell.A).reshape(N, -1), cell
    if I.in_space(inst):
        from . import atoms
        mol = atoms.molecule_of(inst)
        return atoms.start_positions(rng, mol, N), mol
    if MOL.is_continuum_hydrogen(inst):
        mol = MOL.molecule_of(inst)
        return MOL.start_positions(rng, mol, N, MOL.MOLECULE["start_width"]), mol
    key = jax.random.PRNGKey(seed)
    if inst["model"] in I.MOLECULE_MODELS:
        from . import chem
        p = chem.params(inst)
        hi = chem.hilbert(chem.n_orbitals(inst), p["n_up"], p["n_dn"])
        return np.asarray(hi.random_state(key, N)), None
    system = Hm.build(inst)
    if inst["model"] in I.BOSON_MODELS:
        from . import bosons
        x = bosons.inputs(system, key, N)
    elif inst["model"] == "tJ":
        from . import tj
        x = tj.random_configurations(key, system.n_sites, system.meta["n_up"], system.meta["n_dn"], N)
    else:
        x = system.hilbert.random_state(key, N)
    return np.asarray(x), system


def _sampled(inst, st, seed, out):
    import jax
    x, system = _inputs(inst, seed)
    lp = jax.jit(CT.logpsi_fn(st.model, st.variables))
    first = np.asarray(lp(x))
    if first.shape != (N,):
        raise ValueError("expected one log amplitude per input")
    # A node is allowed. An entirely nodal batch supplies no usable check.
    valid = np.isfinite(first)
    nodes = np.isneginf(first.real) & np.isfinite(first.imag)
    out.update(n_inputs=N, n_finite=int(valid.sum()), state_hash=Me.state_hash(st.variables),
               route=inst["model"], scope="fixed inputs, repeatability and the checks listed below")
    if not (valid | nodes).all():
        raise ValueError("invalid log amplitude or phase")
    if not valid.any():
        raise ValueError("no support on these inputs, inconclusive for sparse states")
    # Reverse the batch and compare in the original order, including the node mask.
    again = np.asarray(lp(x[::-1].copy()))[::-1]
    same = (again.shape == first.shape and np.isfinite(again[valid]).all()
            and np.isneginf(again.real[nodes]).all() and np.isfinite(again.imag[nodes]).all())
    if same:
        delta = again[valid] - first[valid]
        tol = SC.REPEAT_CHECK["tol"]
        same = (np.all(np.abs(delta.real) <= tol * np.maximum(1., np.abs(first[valid].real)))
                and np.all(np.abs(np.angle(np.exp(1j * delta.imag))) <= tol))
    out["checks"].append({"name": "repeat", "pass": bool(same)})
    if not same:
        return
    x = x[valid]
    if inst["model"] in I.HEG_MODELS:
        out["checks"].extend(CT.state_gates(lp, system, x, seed=seed))
    elif inst["model"] == "QDot2D":
        from . import quantum_dot as QD
        out["checks"].extend([QD.potential_gate(system, x),
                              MOL.antisymmetry_gate(lp, system.n_up, system.n, 2, x,
                                                    np.asarray(lp(x)), np.random.default_rng(seed))])
        out["scope"] = "trap, Coulomb, repeat and exchange only"
    elif inst["model"] in I.SOLID_MODELS:
        from . import solids
        out["checks"].extend([solids.coulomb_gate(system, system.coulomb(), x), *CT.state_gates(lp, system, x, seed=seed)])
    elif I.in_space(inst):
        from . import atoms
        out["checks"].extend([atoms.coulomb_gate(system, x), *MOL.state_gates(lp, system, x, seed=seed)])
    elif MOL.is_continuum_hydrogen(inst):
        out["checks"].extend(MOL.state_gates(lp, system, x, seed=seed))
    elif system is None:
        out["scope"] = "basis, overlap and repeated amplitudes, no integrals or local energies"
    else:
        if getattr(system.hamiltonian, "factorised", False) and st.kernel is None:
            from . import chem_sampled
            check = SC.kernel_check(system, st.model, st.variables, chem_sampled.LocalEnergy(system, st.model, seed=seed), x)
            out["checks"].append(dict(check, name="local_energy_agreement"))
            return
        # Bound the number of outer rows. Neither this nor a small wavefunction
        # chunk bounds all allocations inside a Hamiltonian or a model.
        width = max(1, int(getattr(system.hamiltonian, "max_conn_size", 1) or 1))
        xs = x[:max(1, (8 << 20) // (width * x.shape[1] * 8))]
        if st.kernel is None:
            e = SC.generic_local_energy(system, st.model, st.variables, xs)
            check = {"name": "generic_local_energy_finite", "n": len(xs),
                     "pass": bool(e.shape == (len(xs),) and np.isfinite(e).all())}
        else:
            check = SC.kernel_check(system, st.model, st.variables, st.kernel, xs)
            check["name"] = "local_energy_agreement"
        out["checks"].append(check)


def run(inst, args):
    from . import chem
    start = time.perf_counter()
    out = dict(instance_id=inst["instance_id"], instance_sha256=R.fingerprint(inst),
               verifier=R.VERSION, diagnostic_only=True, qualified=False, seed=args.seed, checks=[])
    try:
        if args.mps:
            _mps(inst, args.mps, out)
        elif chem.is_chem(inst) and _basis(inst, args.state, out):              # a Gaussian basis, not electrons in space
            pass
        else:
            import jax
            jax.config.update("jax_enable_x64", True)
            ro = [str(Path(f).resolve().parent) for f in (args.instance_file, args.out) if f]
            st = EX.load_state(args.state, args.params, inst, kernel=args.kernel, chunk=args.host_chunk, read_only=ro)
            try:
                _sampled(inst, st, args.seed, out)
            finally:
                st.close()
    except (ValueError, TypeError, OSError, KeyError, FloatingPointError, RuntimeError, ImportError,
            np.linalg.LinAlgError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["pass"] = "error" not in out and bool(out["checks"]) and all(g["pass"] for g in out["checks"])
    out["wall_s"] = time.perf_counter() - start
    return out
