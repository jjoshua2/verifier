"""Evidence checks for the research fork. These do not authenticate third-party cards."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
from numbers import Real
from pathlib import Path
import re
import platform
import re
import subprocess

from . import stats, external as EX, resume
from . import atoms as AT, continuum as CT, instance as I, molecule as MOL, quantum_dot as QD, score as SC, solids as SO

VERSION = "research 2.11.0 (based on QMBL v1.14.3)"
ROOT = Path(__file__).resolve().parent.parent


def fingerprint(inst):
    # Include the references too. A change of targets should be explicit.
    data = json.dumps(inst, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def hamiltonian_digest(inst):
    """Bind the model and unit convention independently of changing reference rows."""
    return fingerprint(dict(instance={k: v for k, v in inst.items() if k not in ("rows", "state_orbitals")},
                            divisor=I.per_site_divisor(inst)))


def state_identity(inst, meta, parameters):
    # Measurement accelerators do not change the physical state.
    return fingerprint(dict(hamiltonian=hamiltonian_digest(inst), variables=parameters,
                            source={k: meta.get(k) for k in ("framework", "state_file_sha256",
                                    "entry_point", "checkpoint_sha256", "orbitals_sha256")}))


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_digest():
    h = hashlib.sha256()
    files = [ROOT / "op_verify.py", ROOT / "qrec_verify/guide.cpp"]
    files.extend(sorted(p for p in (ROOT / "qrec_verify/heg_kernels").rglob("*") if p.suffix in (".cpp", ".hpp")))
    files.extend(sorted((ROOT / "qrec_verify/basis").glob("*.nw")))
    files.append(ROOT / "qrec_verify/ecp_tables/tables.json")
    for directory in ("qrec_verify", "adapters"):
        files.extend(sorted((ROOT / directory).rglob("*.py")))
    for path in files:
        h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + file_digest(path).encode())
    return h.hexdigest()


def versions():
    result = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "netket", "jax", "jaxlib", "flax", "h5py"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def revision():
    if (ROOT / "REVISION").is_file():
        return (ROOT / "REVISION").read_text().strip()
    if (ROOT / ".git").exists():
        try:
            return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def automatic(inst, args):
    """What a plain command turns on by itself, the same for score and pair. Only what leaves every number as it is:
    the ordinary path stays one switch away (--plain), and an option given by hand always counts. The electron gas
    chooses in continuum.evaluate, where the state is known."""
    if args.plain:
        return
    if SC.is_spin(inst):
        args.spin_compact = True
        from .external import parse_spec
        if getattr(args, "state", None) and not getattr(args, "kernel", None):
            args.spin_host_dedup |= parse_spec(args.state)[0] == "c"


def provenance(inst, args):
    """Capture the files before the measurement. Also retain the scorer's in-memory state_hash."""
    from .external import parse_spec
    # Only the score has attached the orthonormalized coefficients. Bind
    # the original problem and the separate orbital file exactly as the pair does.
    if getattr(args, "orbitals", None):
        from .chem import FRAME_KEY
        inst = {k: v for k, v in inst.items() if k != FRAME_KEY}
    meta = dict(instance_sha256=fingerprint(inst), verifier_sha256=source_digest(),
                verifier_commit=revision(), dependencies=versions())
    if hasattr(args, "plain") and inst["model"] not in I.HEG_MODELS:
        meta["plain"] = args.plain
    if args.cmd == "mps-score":
        if inst["model"] == "Impurity":
            from . import impurity as IM
            meta["hamiltonian_sha256"] = file_digest(IM.file_for(inst))
            meta["impurity_mps"] = "endpoint-v1"
            meta["variance"] = getattr(args, "variance", "auto")
        return dict(meta, checkpoint_sha256=file_digest(args.mps))
    # The gas picks its compiled kernel and workers itself, and the card says which it used (card["speedups"]).
    if hasattr(args, "plain") and inst["model"] in I.HEG_MODELS:
        meta["speedups"] = "off" if args.plain else "auto"
        meta["heg_crowding"] = not getattr(args, "no_heg_crowding", False)
        meta["heg_spin_order"] = True
        meta["heg_spin_swaps"] = not args.plain
        if not args.plain:
            meta["heg_workers"] = getattr(args, "heg_workers", None) or "auto"
    if getattr(args, "orbitals", None):
        meta["orbitals_sha256"] = file_digest(args.orbitals)
    if getattr(args, "spin_guide", None) is not None:
        meta["spin_guide_sha256"] = file_digest(args.spin_guide)
    if getattr(args, "spin_hybrid", False):
        from .guided import HYBRID
        meta["spin_hybrid"] = HYBRID
    if getattr(args, "spin_compact", False):
        meta["spin_compact"] = True
    if getattr(args, "spin_host_dedup", False):
        meta["spin_host_dedup"] = True
    if getattr(args, "spin_batch", None) is not None:
        meta["spin_batch"] = args.spin_batch
    if getattr(args, "early_abort", False):
        meta["early_abort"] = True
    for key in ("spin_starts", "spin_warm_start"):
        if getattr(args, key, None):
            meta[key + "_sha256"] = file_digest(getattr(args, key))
    kind, spec = parse_spec(args.state)
    if kind in ("c", "julia", "det"):
        path, name = spec, None
    else:
        path, name = spec.rsplit(":", 1)
    from . import isolate as ISO
    if hasattr(args, "plain") and args.cmd in ("score", "pair") and shared_derivatives_apply(inst, kind) and ISO.enabled():
        meta["shared_derivatives"] = not args.plain
    return dict(meta, framework=kind, entry_point=name, state_file_sha256=file_digest(path),
                checkpoint_sha256=file_digest(args.params) if args.params else None,
                kernel_sha256=file_digest(args.kernel.rsplit(":", 1)[0]) if args.kernel else None,
                kernel_entry_point=args.kernel.rsplit(":", 1)[1] if args.kernel else None,
                refresh=args.heg_burnin_refresh, spin_burn=getattr(args, "spin_burn", None),
                spin_chains=getattr(args, "spin_chains", None))


def shared_derivatives_apply(inst, kind):
    from . import external as EX, isolate as ISO
    return kind in ("jax", "flax") and EX.continuous(inst) and EX.n_dof(inst) >= ISO.SHARED_FROM


def shared_derivatives_problem(inst, c):
    """The card has to say whether the second export served, where and only where the plan asked for one"""
    from . import external as EX, isolate as ISO
    meta = c.get("research") if isinstance(c.get("research"), dict) else {}
    info = c.get("isolation") if isinstance(c.get("isolation"), dict) else {}
    plan, used = meta.get("shared_derivatives"), info.get("shared_derivatives")
    # the routes the card names, in the energies' and in the check of their Laplacian against another way
    gates = c.get("physics_gates") if isinstance(c.get("physics_gates"), list) else []
    checked = " ".join(str(g.get("detail")) for g in gates if isinstance(g, dict) and g.get("name") == "kinetic_paths")
    paths = [set(re.findall(r"forward over reverse, (\d+) directions", str(text))) for text in (c.get("local_energy"), checked)]
    if (paths[0] or paths[1]) and not (isinstance(used, dict) and used.get("used") is True):
        return "names second derivatives that its record says it didn't use"
    if plan is None and used is None:
        return None
    if type(plan) is not bool or not shared_derivatives_apply(inst, meta.get("framework")) or plan != isinstance(used, dict):
        return "second derivatives outside the plan"
    if not plan:
        return None if used is None else "second derivatives outside the plan"
    if used.get("used") is True:
        k, off = used.get("directions"), used.get("largest_difference")
        good = type(k) is int and k == ISO.directions_for(EX.n_dof(inst)) and type(off) in (int, float) and 0 <= off <= 1e-9
        old = MOL._METHOD_NAMES["revrev"]                   # what revrev was without them
        # a compiled kernel and finite differences name no such route for the energies
        if good and (paths[1] != {str(k)} or not paths[0] <= paths[1] or old in str(c.get("local_energy")) or old in checked):
            return "second derivatives other than those its checks name"
    else:
        good = used.get("used") is False and isinstance(used.get("why_not"), str) and bool(used["why_not"])
    return None if good else "invalid record of the second derivatives"


def budget(inst):
    if I.in_space(inst):
        return AT.budget_of(AT.molecule_of(inst))
    if inst["model"] == "QDot2D":
        return QD.budget_of(QD.dot_of(inst))
    if inst["model"] in I.HEG_MODELS | I.SOLID_MODELS:
        return CT.HEG["min_samples"]
    if MOL.is_continuum_hydrogen(inst):
        return MOL.MOLECULE["min_samples"]
    return SC.settings(inst)["min_samples"]


def needs_cross_check(inst):
    """Matrix product routes of this fork: only the samples test their operator against a second code."""
    return inst["model"] == "Impurity" or inst["model"] in I.BOSON_MODELS


def sampling_cross_check(card, *, gaussian=False):
    """An exact expectation alone is useful as a screen, not a completed pair."""
    from .mps import SAMPLING_Z
    s = card.get("sampling")
    if not isinstance(s, dict) or not isinstance(card.get("gates"), list):
        return False
    checks = [g.get("status") for g in card["gates"] if isinstance(g, dict) and g.get("name") == "sampling"]
    if (checks != ["pass"] or type(s.get("seed")) is not int or s["seed"] != card.get("seed")
            or type(s.get("n_samples")) is not int or s["n_samples"] < (1 if gaussian else 512)
            or type(card.get("n_samples")) is not int or s["n_samples"] != card["n_samples"]
            or not finite_number(card.get("energy_total"))
            or not all(finite_number(s.get(k)) for k in
                       ("mean_total", "stderr_total", "imag_mean", "imag_stderr", "imag_max", "z"))):
        return False
    e, se = card["energy_total"], s["stderr_total"]
    if se < 0 or s["imag_stderr"] < 0 or s["imag_max"] < 0:
        return False
    delta = s["mean_total"] - e
    real_ok = (abs(delta) < 1e-9 * max(1., abs(e)) and s["z"] == 0 if se == 0 else
               abs(s["z"]) <= SAMPLING_Z and math.isclose(delta / se, s["z"], abs_tol=1e-12))
    if gaussian and se <= 1e-10 * max(1., abs(e)):
        # mps_chem.sampling_check treats spread below this threshold as roundoff.
        real_ok = abs(delta) < 1e-8 and s["z"] == 0
    return real_ok and abs(s["imag_mean"]) <= max(1e-10 * max(1., abs(e)), SAMPLING_Z * s["imag_stderr"])


def spin_screen(card, meta=None):
    meta = card.get("research") if meta is None else meta
    return bool(card.get("spin_screen") or card.get("aborted") or (isinstance(meta, dict) and any(
        meta.get(k) for k in ("early_abort", "spin_starts_sha256", "spin_warm_start_sha256"))))


def mpo_gauge(inst, card):
    """Ordinary lattice MPOs need independent QR normalization and sampling evidence."""
    if inst["model"] == "Impurity" or inst["model"] in I.MOLECULE_MODELS:
        return True  # Separate Hamiltonian and contraction implementations.
    if not sampling_cross_check(card):
        return False
    qr, raw = card["sampling"].get("qr_log_norm_squared"), card.get("log_norm")
    return (finite_number(qr) and finite_number(raw) and abs(qr - raw) <= 1e-8
            and [g.get("status") for g in card["gates"] if isinstance(g, dict)
                 and g.get("name") == "gauge"] == ["pass"])


def gaussian_integrals(inst, card):
    """Validate saved diagnostics against the actual orbital route without rebuilding integrals."""
    from . import chem, chem_large
    d = card.get("integral_checks")
    if not isinstance(d, dict) or not all(finite_number(d.get(k)) for k in (
            "overlap_min", "overlap_max", "coefficient_norm", "orthogonality_error",
            "max_coulomb_error", "max_exchange_error", "tolerance")):
        return False
    norm = d["coefficient_norm"]
    if not (0 < norm <= chem.FRAME_NORM and d["overlap_min"] <= d["overlap_max"] and d["overlap_max"] > 0
            and 0 <= d["orthogonality_error"] <= chem.FRAME_TOL and d["tolerance"] == chem.INTEGRAL_TOL
            and 0 <= d["max_coulomb_error"] <= chem.INTEGRAL_TOL
            and 0 <= d["max_exchange_error"] <= chem.INTEGRAL_TOL):
        return False
    frame = card.get("orbitals")
    mps = card.get("kind") == "mps"
    basis = chem.n_orbitals(inst)
    n = basis
    own = chem.FRAME_KEY in inst
    if mps or "orbitals" in card:
        if not isinstance(frame, dict) or type(frame.get("n")) is not int or not 0 < frame["n"] <= min(basis, chem.MAX_ORBITALS):
            return False
        n = frame["n"]
        own = not mps or frame.get("kind") == "the file's own"
        if mps and (type(frame.get("basis_functions")) is not int or frame["basis_functions"] != basis
                    or (not own and (frame.get("kind") != "Loewdin" or n != basis))):
            return False
    p = chem.params(inst)
    if n < max(p["n_dn"], p["n_up"]):
        return False
    # A supplied subspace can avoid unstable directions of the full overlap matrix.
    if not own and (d["overlap_min"] <= 0 or not math.isclose(norm, d["overlap_min"] ** -0.5, rel_tol=1e-6)):
        return False
    columns = d.get("columns")
    if not (isinstance(columns, list) and min(3, n) <= len(columns) <= min(4, n)
            and all(type(i) is int and 0 <= i < n for i in columns) and columns == sorted(set(columns))):
        return False
    if n <= chem.MAX_ORBITALS:
        return ("cd_rank" not in d and "cd_tol" not in d
                and finite_number(d.get("min_self")) and d["min_self"] >= -1e-10
                and finite_number(d.get("max_asymmetry")) and 0 <= d["max_asymmetry"] <= chem.INTEGRAL_TOL)
    return ("min_self" not in d and "max_asymmetry" not in d
            and type(d.get("cd_rank")) is int and 0 < d["cd_rank"] <= n * (n + 1) // 2
            and finite_number(d.get("cd_tol")) and 0 < d["cd_tol"] <= chem_large.cd_tolerance(norm))


def gaussian_mps_cross_check(inst, card):
    """Require a different contraction cut or a checked sample from the molecular operator."""
    from . import chem, chem_large, mps_chem
    gates, e = card.get("gates"), card.get("energy_total")
    if not isinstance(gates, list) or not finite_number(e):
        return False
    n = card["orbitals"]["n"]  # validated in gaussian_integrals

    def status(name):
        return [g.get("status") for g in gates if isinstance(g, dict) and g.get("name") == name]

    cut_ok = False
    if status("second cut") == ["pass"]:
        second = card.get("second_cut")
        if not (isinstance(second, dict) and type(second.get("cut")) is int and second["cut"] == n // 3
                and type(card.get("cut")) is int and card["cut"] == n // 2
                and finite_number(second.get("energy_total"))
                and abs(second["energy_total"] - e) <= 1e-9 * max(1., abs(e))):
            return False
        cut_ok = second["cut"] != card["cut"]
    elif status("second cut") != ["warn"] or "second_cut" in card:
        return False
    if status("sampling") == ["warn"]:
        return cut_ok and "sampling" not in card
    if not sampling_cross_check(card, gaussian=True):
        return False
    p = chem.params(inst)
    conn = chem_large.n_connected(n, p["n_dn"], p["n_up"])
    limit = int(mps_chem.MAX_CHECK_AMPLITUDES // conn)
    s = card["sampling"]
    return (n <= mps_chem.MAX_CHECK_ORBITALS and limit >= mps_chem.MIN_CHECK_SAMPLES
            and type(s.get("connected_per_sample")) is int and s["connected_per_sample"] == conn
            and s["n_samples"] <= limit and (cut_ok or s["n_samples"] >= mps_chem.MIN_CHECK_SAMPLES))


def gaussian_problem(inst, card):
    if inst["model"] in I.MOLECULE_MODELS:
        from . import chem
        if chem.is_chem(inst):
            if not gaussian_integrals(inst, card):
                return "missing or invalid Gaussian integral evidence"
            if card.get("kind") == "mps" and not gaussian_mps_cross_check(inst, card):
                return "missing or inconsistent Gaussian MPS cross-check"
    return None


def full_budget(inst, card, *, upstream=False):
    if spin_screen(card) or (not upstream and gaussian_problem(inst, card)):
        return False
    if card.get("kind") == "mps":
        if (not upstream and not mpo_gauge(inst, card)) or (needs_cross_check(inst) and not sampling_cross_check(card)):
            return False
        return (card.get("deterministic") is True and card.get("method") == "exact MPS contraction"
                and card.get("sigma_per_site") == 0)
    n, requested = card.get("n_samples"), card.get("budget_samples")
    return (type(n) is int and type(requested) is int and n >= requested >= budget(inst)
            and card.get("stop") in ("budget", "target"))


def burn_floor(inst, variant):
    if I.in_space(inst):
        return AT.burn_of(AT.molecule_of(inst), variant == "second")
    if inst["model"] == "QDot2D":
        return max(QD.QDOT["n_burn"], (1000 if variant == "second" else 100) * QD.dot_of(inst).n)
    if inst["model"] in I.HEG_MODELS | I.SOLID_MODELS:
        n = int(inst["n_sites"])
        return max(CT.HEG["n_burn"], 20 * n) * (n if variant == "second" else 1)
    if MOL.is_continuum_hydrogen(inst):
        return MOL.MOLECULE["n_burn"] * (int(inst["n_sites"]) if variant == "second" else 1)
    return SC.settings(inst)["n_burn"]


def standard_chains(inst, variant):
    if inst["model"] in I.HEG_MODELS | I.SOLID_MODELS:
        return (CT.HEG["n_chains"],)
    if inst["model"] == "QDot2D" or I.in_space(inst) or MOL.is_continuum_hydrogen(inst):
        return tuple(MOL.CHAINS.values())
    if inst["model"] in I.BOSON_MODELS and variant == "second":
        return (SC.settings(inst)["second_chains"],)
    if variant == "second":
        return (SC.SECOND["spin_chains" if SC.is_spin(inst) else "fermion_chains"],)
    return (SC.settings(inst)["n_chains"],)


def stamp(inst, card, meta):
    card["hamiltonian_sha256"] = hamiltonian_digest(inst)
    if card.get("kind") != "mps" and card.get("state_hash") and meta.get("state_file_sha256"):
        params = card.setdefault("parameter_hash", card["state_hash"])
        card["state_hash"] = state_identity(inst, meta, params)
    if I.provisional(inst):
        card["provisional"] = I.provisional(inst)
    if spin_screen(card, meta):
        card.update(spin_screen=True, qualified=False, __METRIC__=None,
                    beats_qmbl_bar=False, beats_project_bar=False)
    if card.get("qualified") and not valid_estimate(card):
        card.update(qualified=False, status="fail", beats_qmbl_bar=False, beats_project_bar=False)
        card.setdefault("gates", []).append(dict(name="estimate", status="fail",
                                                 detail="Invalid energy or uncertainty"))
    full = full_budget(inst, card) and (card.get("kind") == "mps" or
            (card.get("n_burn", 0) >= burn_floor(inst, card.get("variant")) and
             card.get("n_chains") in standard_chains(inst, card.get("variant")) and
             meta.get("spin_chains") is None))
    if "spin_guide_sha256" in meta or "guided_burn" in card:
        from .guided import EXTRA
        w = card.get("guided_burn")
        full = (full and isinstance(w, dict) and type(w.get("sweeps")) is int
                and w["sweeps"] >= SC.SPIN["n_burn"] and w.get("ordinary_extra") == EXTRA
                and card.get("n_burn") == w["sweeps"] + EXTRA)
    if not valid_hybrid(inst, card, meta):
        full = False
        card.update(qualified=False, status="fail", __METRIC__=None,
                    beats_qmbl_bar=False, beats_project_bar=False)
        card.setdefault("gates", []).append(dict(name="hybrid", status="fail",
                                                detail="Missing or inconsistent hybrid PT evidence"))
    card.update(verifier=VERSION, research=meta, full_budget=full,
                evidence="screen" if not full else "accelerated" if accelerated(card) else "research")


def finite_number(value):
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def valid_estimate(card):
    for key in ("energy_per_site", "sigma_per_site", "energy_total", "sigma_total"):
        if key.endswith("_total") and key not in card:
            continue
        value = card.get(key)
        if not finite_number(value) or (key.startswith("sigma") and value < 0):
            return False
    return True


def unreliable_sigma(card):
    """Also handle older upstream cards without a machine-readable warning flag."""
    values = card.get("values")
    alpha = values.get("alpha") if isinstance(values, dict) else None
    gates = card.get("gates")
    return ((finite_number(alpha) and alpha < 2) or
            (isinstance(values, dict) and values.get("concentrated_influence") is True) or
            (isinstance(gates, list) and any(isinstance(g, dict) and g.get("name") == "tails"
                and "sigma unreliable" in str(g.get("detail", "")) for g in gates)))


def crowded_evidence(c):
    """The crowded-start report of a hydrogen solid and its line among the physics gates say the same, and nothing was hidden."""
    from . import heg_crowding as HC
    result, gates = c.get("crowded_starts"), c.get("physics_gates")
    verdict = result.get("verdict") if isinstance(result, dict) else None
    lines = [g for g in gates if isinstance(g, dict) and g.get("name") == "crowded_starts"] if isinstance(gates, list) else []
    return (verdict in (HC.CLEAR, HC.BORDERLINE, HC.NOT_RUN) and "detail" in result and len(lines) == 1 and lines[0] == HC.gate(result))


def valid_cutoffs(inst, c):
    """The largest number of bosons that each site of a matrix product state can hold, as the card lists it."""
    from .bosons import MAX_OCC
    cut = c.get("boson_cutoffs")
    return (isinstance(cut, list) and len(cut) == inst["n_sites"] and all(type(v) is int and 0 <= v <= MAX_OCC for v in cut)
            and all(type(c.get(k)) is int for k in ("boson_cutoff_min", "boson_cutoff_max"))
            and (c["boson_cutoff_min"], c["boson_cutoff_max"]) == (min(cut), max(cut)))

SPREAD_GATES = {"rhat", "ess", "sigma_agreement", "thermalisation", "tails"}       # of every energy that isn't constant


def finite_or_named(values, path, names):
    """values with the nan and inf that measure.to_json took out of a saved card and named in nonfinite_fields. A bare null stays"""
    names = names if isinstance(names, dict) else {}
    return {k: float(names[path + k]) if v is None and names.get(path + k) in ("nan", "inf", "-inf") else v for k, v in values.items()}


def gate_evidence(inst, c):
    """A truncated card cannot establish a full run just by keeping its verdict."""
    mps = c.get("kind") == "mps"
    gas = inst["model"] in I.HEG_MODELS
    required = ({"format", "size", "real", "sector", "stated energy", "sampling"} if mps else
                {"chains", "acceptance", "modes"})
    gates = c.get("gates")
    if not isinstance(gates, list) or not all(isinstance(g, dict) and isinstance(g.get("name"), str)
                                              and g.get("status") in ("warn", "pass") for g in gates):
        return "missing, malformed or failed checks in gates"
    if not required.issubset(g["name"] for g in gates):
        return "incomplete sampler or contraction gates"
    if mps:
        if inst["model"] in I.BOSON_MODELS and [g["status"] for g in gates if g["name"] == "floor"] != ["pass"]:
            return "missing lower bound of a phonon or boson model"
        if inst["model"] in I.BOSON_MODELS and not valid_cutoffs(inst, c):
            return "missing or inconsistent largest numbers of bosons on the sites"
        return None
    names = {g["name"] for g in gates}
    if len(names) != len(gates):
        return "duplicate sampler gates"
    values = c.get("values", {})
    if not isinstance(values, dict):
        return "malformed statistics"
    constant = "constant_real" in names
    if constant:
        # Constant Re(E_loc) does not imply constant log|psi| or vanishing Im(E_loc).
        spread, logs = values.get("local_energy_spread"), values.get("logabs_spread")
        if (c.get("sigma_total") != 0 or c.get("sigma_per_site") != 0 or values.get("variance_real") != 0
                or not finite_number(c.get("energy_total")) or not finite_number(spread)
                or not 0 <= spread <= 1e-10 * max(1., abs(c["energy_total"]))
                or not finite_number(logs) or logs < 0 or not finite_number(c.get("variance_total"))
                or c["variance_total"] < 0 or c["variance_total"] != values.get("imag_second_moment", 0.)
                or names.intersection(SPREAD_GATES - {"rhat"}) or "e_rhat" in values):
            return "inconsistent constant real energy statistics"
        if (logs > 0 or "logabs_rhat" in values) and "rhat" not in names:
            return "missing R-hat for varying log amplitude"
    elif not SPREAD_GATES <= names:
        return "missing gates on the statistics of the energy"
    if (c.get("imag_max") or values.get("imag_max") or values.get("imag_second_moment")) and "imaginary_mean" not in names:
        return "missing imaginary mean check"
    if gas:
        try:                                            # with a constant energy log psi can still vary
            want = stats.grades(finite_or_named(values, "/values/", c.get("nonfinite_fields")), c["n_chains"])
        except (AttributeError, KeyError, TypeError, ValueError):
            want = None
        said = {g["name"]: g["status"] for g in gates if g["name"] in stats.GRADED}
        if want is None or constant != ("e_rhat" not in values) or said != want:
            return "gates and numbers of the statistics don't agree"
    dot = inst["model"] == "QDot2D"
    atoms = I.in_space(inst)
    solid = inst["model"] in I.SOLID_MODELS
    if gas or dot or atoms or solid or MOL.is_continuum_hydrogen(inst):
        required = {"kinetic_paths", "kinetic_estimators", "continuity", "gradient", "compression", "antisymmetry"}
        required.update({"madelung", "twist", "repeat"} if gas else
                        {"coulomb", "twist", "repeat", "floor", "crowded_starts"} if solid else
                        {"potential", "decay", "floor"} if dot else {"coulomb", "decay", "floor"} if atoms else
                        {"coulomb", "decay"})
        checks = c.get("physics_gates")
        if not isinstance(checks, list) or not all(isinstance(g, dict) and isinstance(g.get("name"), str)
                                                   and g.get("pass") is True for g in checks):
            return "missing, malformed or failed physics gates"
        if atoms and (inst.get("params") or {}).get("variant"):
            required.add("pseudopotential")
        if not required.issubset(g["name"] for g in checks):
            return "incomplete continuum physics gates"
        if c.get("moves") != ("one" if c.get("variant") == "second" else "all"):
            return "moves inconsistent with sampler"
        if dot:
            if c.get("energy_total") != c.get("energy_per_site") or c.get("sigma_total") != c.get("sigma_per_site"):
                return "a quantum dot requires total energy and total uncertainty"
            if not finite_number(c.get("step_bohr")) or c["step_bohr"] <= 0:
                return "missing or invalid quantum dot step"
            if c.get("thin") != max(QD.QDOT["thin"], 8 * QD.dot_of(inst).n):
                return "nonstandard quantum dot thinning"
        if atoms:
            if c.get("energy_total") != c.get("energy_per_site") or c.get("sigma_total") != c.get("sigma_per_site"):
                return "an atom or molecule requires total energy and total uncertainty"
            if not finite_number(c.get("step_bohr")) or c["step_bohr"] <= 0:
                return "missing or invalid step"
            if c.get("thin") != AT.thin_of(AT.molecule_of(inst)):
                return "nonstandard thinning"
        if gas or solid:
            step = c.get("step_bohr")
            if not finite_number(step) or step <= 0:
                return "missing or invalid HEG step"
            if solid and c.get("thin") != max(CT.HEG["thin"], SO.solid_of(inst).n):
                return "nonstandard thinning of a hydrogen solid"
            if solid and (type(c.get("local_energy_workers")) is not int or c["local_energy_workers"] < 1):
                return "missing number of local-energy workers"
            if solid and not crowded_evidence(c):
                return "missing or inconsistent crowded-start evidence"
            cell = SO.solid_of(inst) if solid else CT.cell_from_instance(inst)
            paths = CT.HEG["burn_paths"] * (cell.n if c.get("variant") == "second" else 1)
            floor = burn_floor(inst, c.get("variant"))
            if type(c.get("n_burn")) is not int or c["n_burn"] < CT.burn_moves(cell, step, floor, paths):
                return "short adaptive HEG burn-in"
            if gas:
                return gas_protocol_problem(cell, c, floor)
        return None
    if (c.get("sigma_target_per_site") is not None or c.get("stop") == "target") and "precision" not in names:
        return "missing precision check"
    if c.get("variant") == "second" and "zero_mean" not in names:
        # Only the factorised Gaussian estimator has no connected-element control.
        from . import chem
        meta = c["research"] if isinstance(c.get("research"), dict) else {}
        if (inst["model"] not in I.MOLECULE_MODELS or "orbitals_sha256" in meta
                or chem.n_orbitals(inst) <= chem.MAX_ORBITALS):
            return "missing Hermitian sampler control"
    if inst["model"] in I.BOSON_MODELS:
        low = c.get("physics_gates")
        if not isinstance(low, list) or [g.get("name") for g in low if isinstance(g, dict) and g.get("pass") is True] != ["floor"]:
            return "missing or failed lower-bound check"
        from .bosons import MAX_OCC
        if type(c.get("max_occupation")) is not int or c["max_occupation"] != MAX_OCC:
            return "missing or other limit on the bosons of a site"
    checks = c.get("kernel_checks")
    block = SC.settings(inst)["block"]
    if (not isinstance(checks, list) or not checks or len(checks) * block != c.get("n_steps")
            or not all(isinstance(g, dict) and g.get("pass") is True
                       and g.get("when") == f"block {i}" for i, g in enumerate(checks))):
        return "missing, incomplete or failed block checks"
    if inst["model"] in I.MOLECULE_MODELS:
        from . import chem_large, chem_sampled
        meta = c.get("research") if isinstance(c.get("research"), dict) else {}
        submitted = meta.get("kernel_sha256")
        det = meta.get("framework") == "det"
        if submitted is not None and (det or not isinstance(submitted, str)
                                      or re.fullmatch("[0-9a-f]{64}", submitted) is None):
            return "invalid Gaussian kernel provenance"
        nc = None if "orbitals_sha256" in meta else chem_large.factorised_connections(inst)
        above = nc is not None and nc > chem_large.MAX_CHECK_CONN
        if submitted is not None and above:
            return "cannot check a submitted kernel at this connection count"
        drawn = nc is not None and not det and (submitted is None or c.get("variant") == "second")
        for i, g in enumerate(checks):
            if above and det:
                # Only our analytic determinant can omit the exponential sum.
                if (type(g.get("n")) is not int or g["n"] != 0 or g.get("rtol") != SC.KERNEL_CHECK["rtol"]
                        or g.get("skipped") != chem_large.skip_reason(nc)):
                    return "invalid determinant comparison exemption"
                continue
            expected = SC.KERNEL_CHECK["n" if i == 0 else "n_block"]
            if nc is not None:
                expected = chem_sampled.CHECKS if drawn else 1
                if g.get("estimator") != (chem_sampled.CHECKED if drawn else "chem_large.connected"):
                    return "wrong Gaussian local-energy estimator"
            if ("skipped" in g or type(g.get("n")) is not int or g["n"] != expected
                    or not finite_number(g.get("rtol")) or g["rtol"] != SC.KERNEL_CHECK["rtol"]
                    or not finite_number(g.get("max_rel")) or not 0 <= g["max_rel"] <= g["rtol"]
                    or not finite_number(g.get("max_abs_diff")) or g["max_abs_diff"] < 0):
                return "missing or invalid Gaussian local-energy comparison"
    if inst["model"] not in I.MOLECULE_MODELS:
        for i, g in enumerate(checks):
            expected = SC.KERNEL_CHECK["n" if i == 0 else "n_block"]
            if ("skipped" in g or type(g.get("n")) is not int or g["n"] != expected
                    or g.get("rtol") != SC.KERNEL_CHECK["rtol"]
                    or not finite_number(g.get("max_rel")) or not 0 <= g["max_rel"] <= g["rtol"]
                    or not finite_number(g.get("max_abs_diff")) or g["max_abs_diff"] < 0):
                return "missing or invalid local-energy comparison"
    batch = (c.get("research") or {}).get("spin_batch") if isinstance(c.get("research"), dict) else None
    if batch is not None or any("spin_batch" in g for g in checks):
        if not SC.is_spin(inst) or type(batch) is not int or batch < 1:
            return "invalid or missing spin batch size"
        for i, group in enumerate(checks):
            test = group.get("spin_batch")
            expected = SC.KERNEL_CHECK["n" if i == 0 else "n_block"]
            if (not isinstance(test, dict) or test.get("pass") is not True
                    or type(test.get("batch")) is not int or test["batch"] != batch
                    or type(test.get("n")) is not int or test["n"] != expected
                    or not finite_number(test.get("max_diff"))
                    or not 0 <= test["max_diff"] <= SC.REPEAT_CHECK["tol"]):
                return "missing or failed spin sampler probability check"
    repeat = c.get("repeat_check")
    expected = sum(min(i * SC.REPEAT_CHECK["n_block"], SC.REPEAT_CHECK["keep"]) for i in range(len(checks)))
    if (not isinstance(repeat, dict) or repeat.get("pass") is not True or expected <= 0
            or type(repeat.get("n")) is not int or repeat["n"] != expected
            or repeat.get("tol") != SC.REPEAT_CHECK["tol"] or not finite_number(repeat.get("max_diff"))
            or not 0 <= repeat["max_diff"] <= repeat["tol"]):
        return "missing or failed repeat check"
    return None


def _valid_paths(w, chains, r, sites, digest):
    """Common evidence for every batch of corrected determinant paths."""
    if not isinstance(w, dict) or w.get("guide_sha256") != digest:
        return False
    counters = ("sweeps", "sites", "replicas", "ordinary_extra", "reference_paths", "replays",
                "inner_attempts", "inner_accepted", "direct_attempts", "direct_accepted",
                "outer_accepted", "physical_changed", "physical_accepted", "min_physical_changes",
                "min_moves", "swaps", "swapped")
    if any(type(w.get(k)) is not int for k in counters):
        return False
    physical = chains * w["sweeps"]
    paths = physical * r
    # A changed endpoint needs at least one accepted inner exchange. A
    # physical change is also an outer acceptance. No change can occur
    # without an accepted outer proposal or direct exchange.
    return (w["replicas"] == r and w["sites"] == sites
            and w["sites"] in (8, 16, 64, 96, 108, 196)
            and w["reference_paths"] == w["sweeps"]
            and w["direct_attempts"] == paths and w["inner_attempts"] == paths * w["sites"]
            and 0 < w["direct_accepted"] <= paths
            and 0 < w["min_physical_changes"] * chains <= w["physical_changed"]
            and w["physical_changed"] <= w["inner_accepted"] <= w["inner_attempts"]
            and w["physical_changed"] <= w["physical_accepted"] <= physical
            and w["physical_accepted"] <= w["outer_accepted"] <= paths
            and (r > 1 or w["physical_accepted"] == w["outer_accepted"])
            and 0 < w["min_moves"] * chains * r <= w["outer_accepted"] + w["direct_accepted"]
            and w["swaps"] == (paths // 2 if r > 1 else 0)
            and (0 < w["swapped"] <= w["swaps"] if r > 1 else w["swapped"] == 0)
            and 0 <= w["replays"] <= paths
            and finite_number(w.get("max_drift")) and w["max_drift"] >= 0
            and (w["replays"] > 0 or w["max_drift"] == 0)
            and all(finite_number(w.get(k)) and 0 <= w[k] <= 1e-8
                    for k in ("max_final_error", "repeat_max")))


def valid_guide_report(inst, card, meta, *, production=False):
    """Cross-check workload and movement totals before accepting a guided score."""
    from .guided import EXTRA, PHYSICAL_REFRESH

    w = card.get("guided_production" if production else "guided_burn")
    chains = card.get("n_chains")
    digest = meta.get("spin_guide_sha256")
    if (inst.get("model") not in ("Heisenberg", "J1J2") or card.get("kind") == "mps"
            or not isinstance(w, dict) or type(chains) is not int or chains <= 0
            or not isinstance(digest, str) or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest) or w.get("guide_sha256") != digest):
        return False
    r = SC.SPIN["n_replicas"] if card.get("variant") == "first" else 1
    sites = inst.get("n_sites")
    if not _valid_paths(w, chains, r, sites, digest):
        return False
    physical = chains * w["sweeps"]
    if production:
        refresh = w.get("physical_refresh")
        if (not _valid_paths(refresh, chains, 1, sites, digest)
                or refresh["sweeps"] != PHYSICAL_REFRESH * w["sweeps"]
                or refresh["ordinary_extra"] != 0):
            return False
        if (card.get("variant") != "first" or w["ordinary_extra"] != 0
                or w["sweeps"] != card.get("n_steps") or w["sweeps"] <= 0
                or any(type(w.get(k)) is not int for k in
                       ("physical_attempts", "physical_exchanges", "min_physical_exchanges",
                        "physical_swaps", "checked_draws"))
                or w["physical_attempts"] != physical * w["sites"]
                or not 0 < w["min_physical_exchanges"] * chains <= w["physical_exchanges"] <= w["physical_attempts"]
                or not 0 <= w["physical_swaps"] <= min(physical, w["swapped"])
                or not physical == w["checked_draws"] == card.get("n_samples")
                or not finite_number(w.get("max_draw_error")) or not 0 <= w["max_draw_error"] <= 1e-8):
            return False
    elif ("physical_refresh" in w or w["sweeps"] < SC.SPIN["n_burn"] or w["ordinary_extra"] != EXTRA
          or card.get("n_burn") != w["sweeps"] + EXTRA):
        return False
    return True


def valid_hybrid(inst, card, meta):
    """The pair opts in together. Only the first measurement may change production."""
    if "spin_hybrid" not in meta:
        return "production_protocol" not in card and "guided_production" not in card
    from .guided import HYBRID
    if meta["spin_hybrid"] != HYBRID or "spin_guide_sha256" not in meta:
        return False
    if card.get("variant") == "second":
        return card.get("production_protocol") == "netket-exchange" and "guided_production" not in card
    return card.get("production_protocol") == HYBRID and valid_guide_report(inst, card, meta, production=True)


def valid_stops(inst, card):
    """Reject impossible or reversed restart histories. A second kill can repeat the same boundary."""
    stops = card.get("resumed_at")
    from .heg_resume import MODELS as HEG_CHECKPOINTS
    gas = inst["model"] in HEG_CHECKPOINTS
    if card.get("kind") == "mps" or not resume.keeps(inst) or not isinstance(stops, list):
        return False
    if not stops:
        return True
    total, steps = card.get("n_burn"), card.get("n_steps")
    if type(total) is not int or type(steps) is not int:
        return False
    if gas:
        block = CT.HEG["block"]
    else:
        block = MOL.MOLECULE["block"] if EX.continuous(inst) else SC.settings(inst)["block"]
    prev = (0, 0)
    for row in stops:
        if not isinstance(row, dict):
            return False
        burn, blocks = row.get("burn"), row.get("blocks")
        # an electron-gas score is also saved after its last block, before the closing checks
        if (type(burn) is not int or type(blocks) is not int or not 0 < burn <= total
                or (gas and burn % CT.BURN_BLOCK)
                or blocks < 0 or blocks * block > steps or (not gas and blocks * block == steps)
                or (blocks and burn != total)
                or (burn, blocks) < prev):
            return False
        prev = (burn, blocks)
    return True


def gas_protocol_problem(cell, c, floor):
    """Match a completed gas card to the same work and stopping rules as the live collector."""
    cfg, batch = CT.HEG, CT.BURN_BLOCK
    burn, step = c["n_burn"], c["step_bohr"]
    if (type(c.get("minimum_burn")) is not int or c["minimum_burn"] != floor
            or burn % batch or burn > ((10 * floor + batch - 1) // batch) * batch
            or c.get("burn_cap_reached") is not (burn >= 10 * floor)
            or step > CT.step_limit(cell) * (1 + 1e-12)):
        return "inconsistent gas burn-in or step limit"
    chains, steps, requested = c.get("n_chains"), c.get("n_steps"), c.get("budget_samples")
    if (any(type(v) is not int or v < 1 for v in (chains, steps, requested))
            or c.get("stop") != "budget" or steps % cfg["block"]
            or not (steps - cfg["block"]) * chains < requested <= steps * chains
            or type(c.get("thin")) is not int or c["thin"] != max(cfg["thin"], cell.n)):
        return "invalid gas sample spacing, block count or stop"
    meta = c.get("research")
    refresh = meta.get("refresh") if isinstance(meta, dict) else None
    if type(refresh) is not bool or refresh != ("burnin_refresh" in c):
        return "gas burn-in refresh differs from the plan"
    if refresh:
        record = c["burnin_refresh"]
        if (not isinstance(record, dict) or type(record.get("attempted")) is not int
                or record["attempted"] != chains * (burn // batch - 1)
                or type(record.get("accepted")) is not int or not 0 <= record["accepted"] <= record["attempted"]):
            return "inconsistent gas burn-in refresh counts"
    kernel, swaps = c.get("heg_kernel"), c.get("spin_swaps")
    desc = CT.sampler_description(c["moves"], chains, c["thin"], cfg["target_acc"], refresh,
                                  kernel.get("name") if isinstance(kernel, dict) else None,
                                  swaps.get("per_sample") if isinstance(swaps, dict) else None)
    if c.get("sampler") != desc:
        return "gas sampler description differs from the recorded protocol"
    repeat = c.get("repeat_check")
    gates = [g for g in c["physics_gates"] if g["name"] == "repeat"]
    if (not isinstance(repeat, dict) or repeat.get("pass") is not True
            or type(repeat.get("n")) is not int or repeat["n"] != SC.repeat_rows(steps // cfg["block"])
            or repeat.get("tol") != SC.REPEAT_CHECK["tol"] or not finite_number(repeat.get("max_diff"))
            or not 0 <= repeat["max_diff"] <= repeat["tol"] or len(gates) != 1
            or not finite_number(gates[0].get("value")) or gates[0]["value"] != repeat["max_diff"]):
        return "missing or inconsistent gas repeat check"
    return None


def spin_swaps_add_up(inst, c):
    """The exchanges of a finished score follow from its warm-up and its samples. All of them have to be there."""
    from .heg_spins import PROTOCOL, SWAPS, warm_up
    used = c["spin_swaps"]
    counts = [c.get(k) for k in ("n_burn", "n_steps", "n_chains", "n_samples")]
    if not isinstance(used, dict) or any(type(v) is not int or v < 1 for v in counts) or c.get("moves") not in ("all", "one"):
        return False
    burn, steps, chains, samples = counts
    whole = lambda mean: abs(mean * chains - round(mean * chains)) < 1e-6 * chains       # noqa: E731
    first, every = used.get("warm_up"), used.get("all")
    for w in (first, every):
        if not (isinstance(w, dict) and type(w.get("tried")) is int and type(w.get("accepted")) in (int, float)
                and 0 <= w["accepted"] <= w["tried"] and whole(w["accepted"])):       # a mean over the chains
            return False
    return bool(used.get("protocol") == PROTOCOL and used.get("per_sample") == SWAPS and steps * chains == samples
                and first["tried"] == warm_up(burn, int(inst["n_sites"]), c["moves"]) > 0
                and every["tried"] == first["tried"] + SWAPS * steps
                and 0 <= every["accepted"] - first["accepted"] <= SWAPS * steps)


def accelerated(card):
    """Did a compiled kernel take part? Such a card is never standard evidence."""
    used = card.get("speedups")
    used = used.get("heg_kernel") if isinstance(used, dict) else None
    return bool("heg_kernel" in card or (isinstance(used, dict) and used.get("used")))


def speedup_problem(inst, c):
    """The card must say which speed-ups its run used, in agreement with its plan."""
    meta = c.get("research") if isinstance(c.get("research"), dict) else {}
    plan, used = meta.get("speedups"), c.get("speedups")
    if inst["model"] not in I.HEG_MODELS:
        # Row packing and MPS variance compression have their own records.
        # Neither can authorize a compiled gas result.
        if plan is not None or accelerated(c):
            return "gas speed-ups outside the plan"
        if used is None:
            return None
        if used == "off":
            return None if meta.get("plain", True) is True else "speed-ups disabled outside the plan"
        if meta.get("plain") or not isinstance(used, dict):
            return "invalid local speed-up record"
        if c.get("kind") == "mps":
            item = used.get("variance_operator")
            if (set(used) == {"variance_operator"} and isinstance(item, dict)
                    and type(item.get("used")) is bool and isinstance(item.get("channels"), str)):
                return None
        else:
            item = used.get("energy_check")
            if (set(used) == {"energy_check"} and isinstance(item, dict) and item.get("used") is True
                    and type(item.get("rows_per_call")) is int and item["rows_per_call"] > 0
                    and isinstance(item.get("stopped_growing"), str)):
                return None
        return "invalid local speed-up record"
    if plan != "auto":
        return None if used is None and not accelerated(c) and plan in (None, "off") else "speed-ups outside the plan"
    k = used.get("heg_kernel") if isinstance(used, dict) else None
    if (inst["model"] not in I.HEG_MODELS or not isinstance(k, dict) or type(k.get("used")) is not bool
            or k["used"] != ("heg_kernel" in c) or not (k["used"] or (isinstance(k.get("why_not"), str) and k["why_not"]))
            or used.get("heg_workers") != c.get("heg_workers")):
        return "missing or inconsistent record of the speed-ups"
    return None


def kernel_problem(inst, c):
    """The comparison with the packaged state must be on the card, complete and passed."""
    from .heg_kernels import CHECK_ROWS, COMPARED, LOOSE, MAY_SPARE, SPARE, START_RTOL, TOL, own_digest
    k = c.get("heg_kernel")
    check = k.get("check") if isinstance(k, dict) else None
    if (inst["model"] not in I.HEG_MODELS or not isinstance(c.get("research"), dict) or c["research"].get("speedups") != "auto"
            or not isinstance(check, dict) or not all(isinstance(k.get(x), str) and k[x] for x in ("name", "form", "sources_sha256"))):
        return "missing or malformed kernel record"
    if k["sources_sha256"] != own_digest(k["name"]):
        return "a kernel with other sources than this version's"
    rows, worst, share, spared = (check.get(k) for k in ("rows", "worst", "share_of_limit", "spared"))
    from .molecule import KINETIC_PATHS_SAMPLES
    names, n = set(COMPARED), c.get("n_samples")
    if (check.get("pass") is not True or not isinstance(rows, dict) or not isinstance(worst, dict)
            or set(rows) != names or set(worst) != names or not all(type(n) is int and n > 0 for n in rows.values())
            or not all(finite_number(w) and w >= 0 for w in worst.values())
            or check.get("problem") is not None or type(n) is not int or rows["scored_log_abs"] != n
            or not rows["recorded_t_lap"] == rows["recorded_potential"] == min(n, KINETIC_PATHS_SAMPLES)):
        return "missing, incomplete or failed comparison with the packaged state"
    # The numbers have to say the same as the verdict, with the limits of this version
    if (check.get("tolerances") != TOL or check.get("loose") != LOOSE or check.get("start_rtol") != START_RTOL
            or not isinstance(share, dict) or set(share) != names or not isinstance(spared, dict) or not set(spared) <= set(MAY_SPARE)
            or not all(finite_number(s) and 0 <= s <= 1 for s in share.values())
            or not all(type(m) is int and 0 < m <= rows[k] // SPARE and worst[k] > TOL["atol"] for k, m in spared.items())
            or max(worst["log_abs"], worst["phase"]) > TOL["logpsi"]
            or worst["scored_log_abs"] > (LOOSE if "scored_log_abs" in spared else TOL["logpsi"])):
        return "comparison with the packaged state outside its limits"
    fixed = [k for k in ("log_abs", "phase", "scored_log_abs") if k not in spared]
    if any(abs(share[k] - worst[k] / TOL["logpsi"]) > 1e-9 for k in fixed) or any(
            share[k] > worst[k] / TOL["atol"] * (1 + 1e-9) for k in names) or (        # no limit is below atol
            share["scored_log_abs"] < worst["scored_log_abs"] / LOOSE * (1 - 1e-9)):   # nor this one above LOOSE
        return "largest differences and their share of the limits don't fit together"
    # log psi: all chains at the start and the rows of the repeat check. Energies: two at the start, or a hundred if one of them
    # failed, and eight in the first block, which has no more rows to ask
    chains, steps = c.get("n_chains"), c.get("n_steps")
    if type(chains) is not int or type(steps) is not int or chains < 1 or steps < 1 or steps % CT.HEG["block"]:
        return "missing chains or steps"
    energies = {start + CHECK_ROWS["first"] for start in (CHECK_ROWS["start"], SPARE)}
    if (rows["log_abs"] != rows["phase"] or rows["log_abs"] != chains + SC.repeat_rows(steps // CT.HEG["block"])
            or rows["energy"] not in energies or not rows["energy"] == rows["t_lap"] == rows["t_grad"]):
        return "another number of comparisons than a finished run makes"
    gates = c.get("physics_gates")
    if not isinstance(gates, list) or not any(isinstance(g, dict) and g.get("name") == "heg_kernel" and g.get("pass") is True
                                              for g in gates):
        return "missing or failed kernel gate"
    return None


def audit_card(inst, c, tag, *, digest=None, kernels=False):
    """Check the evidence from a single research measurement independently. kernels: judge an accelerated card
    by everything else. The caller must keep its verdict apart from the standard one."""
    errors = []
    digest = digest or source_digest()

    def require(ok, message):
        if not ok:
            errors.append(f"{tag}: {message}")

    meta = c.get("research")
    meta = meta if isinstance(meta, dict) else {}
    require(c.get("instance_id") == inst["instance_id"] and meta.get("instance_sha256") == fingerprint(inst),
            "wrong or missing instance, settings or references")
    require(c.get("hamiltonian_sha256") == hamiltonian_digest(inst), "wrong or missing Hamiltonian or units")
    if c.get("kind") != "mps" and meta.get("state_file_sha256"):
        params = c.get("parameter_hash")
        require(isinstance(params, str) and bool(params.strip())
                and c.get("state_hash") == state_identity(inst, meta, params),
                "inconsistent state implementation, entry point or parameters")
    require(c.get("verifier") == VERSION and meta.get("verifier_sha256") == digest,
            "different or missing verifier version or source")
    require(bool(meta.get("dependencies")), "missing dependency versions")
    if "heg_workers" in meta or "heg_workers" in c:
        count, used = meta.get("heg_workers"), c.get("heg_workers")
        require(inst["model"] in I.HEG_MODELS and c.get("kind") != "mps"
                and (count == "auto" or (type(count) is int and count > 0))
                and type(used) is int and used > 0 and (count == "auto" or used == count),
                "invalid or missing HEG worker count")
    if "orbitals_sha256" in meta or ("orbitals" in c and c.get("kind") != "mps"):
        from .chem import MAX_ORBITALS, is_chem, n_orbitals
        frame = c.get("orbitals")
        require(is_chem(inst) and c.get("kind") != "mps" and isinstance(frame, dict)
                and isinstance(meta.get("orbitals_sha256"), str) and re.fullmatch("[0-9a-f]{64}", meta["orbitals_sha256"]) is not None
                and frame.get("sha256") == meta["orbitals_sha256"]
                and type(frame.get("n")) is int and 0 < frame["n"] <= min(MAX_ORBITALS, n_orbitals(inst)), "missing or inconsistent orbital file")
    gas = inst["model"] in I.HEG_MODELS and c.get("kind") != "mps"
    if gas or "heg_crowding" in meta:
        from . import heg_crowding as HC
        result = c.get("heg_crowding")
        gates = c.get("physics_gates")
        reports = [g for g in gates if isinstance(g, dict) and g.get("name") == "crowded_starts"] if isinstance(gates, list) else []
        verdict = result.get("verdict") if isinstance(result, dict) else None
        status = "pass" if verdict == HC.CLEAR else "warn"
        require(gas and type(meta.get("heg_crowding")) is bool
                and verdict in (HC.CLEAR, HC.BORDERLINE, HC.NOT_RUN)
                and (meta["heg_crowding"] or verdict == HC.NOT_RUN)
                and len(reports) == 1 and reports[0].get("verdict") == verdict
                and reports[0].get("status") == status and reports[0].get("pass") is True,
                "missing or inconsistent crowded-start evidence")
    from . import chem_sampled
    problem = chem_sampled.evidence_problem(inst, c, meta)
    require(problem is None, problem)

    if gas or "heg_spin_order" in meta:
        from . import heg_spins as HS
        result, gates = c.get("heg_spin_order"), c.get("physics_gates")
        reports = [g for g in gates if isinstance(g, dict) and g.get("name") == "spin_order"] if isinstance(gates, list) else []
        verdict = result.get("verdict") if isinstance(result, dict) else None
        polarized = 0 in (inst["params"].get("N_up"), inst["params"].get("N_dn"))
        require(gas and meta.get("heg_spin_order") is True
                and verdict in ((HS.ONE_SPIN,) if polarized else (HS.SETTLED, HS.BORDERLINE, HS.UNDECIDED))
                and len(reports) == 1 and reports[0].get("verdict") == verdict and reports[0].get("pass") is True
                and reports[0].get("status") == ("pass" if verdict in (HS.SETTLED, HS.ONE_SPIN) else "warn")
                and HS.record_problem(result, inst["n_sites"], inst["params"].get("N_up", 0), c.get("n_chains")) is None,
                "missing or inconsistent spin-order evidence")
    if gas or "heg_spin_swaps" in meta or "spin_swaps" in c:
        both = gas and 0 not in (inst["params"].get("N_up"), inst["params"].get("N_dn"))
        planned = meta.get("heg_spin_swaps")                    # --plain switches them off with the compiled code
        ok = type(planned) is bool and planned == (meta.get("speedups") == "auto") and ("spin_swaps" in c) == (both and planned) and (
            "spin_swaps" not in c or spin_swaps_add_up(inst, c))
        require(ok, "spin exchanges outside the plan or without a record")
    problem = speedup_problem(inst, c)
    require(problem is None, problem)
    problem = shared_derivatives_problem(inst, c)
    require(problem is None, problem)
    groups = c.get("kernel_checks")
    if "spin_host_dedup" in meta or "spin_host_work" in c:
        require(SC.is_spin(inst) and c.get("kind") != "mps" and meta.get("framework") == "c"
                and meta.get("spin_host_dedup") is True and "spin_batch" not in meta,
                "invalid spin host deduplication protocol")
        if c.get("variant") == "first":
            w = c.get("spin_host_work")
            require(isinstance(w, dict) and type(c.get("n_samples")) is int and
                    all(type(w.get(k)) is int for k in ("calls", "requested", "evaluated"))
                    and 0 < w["calls"] <= w["evaluated"] <= w["requested"]
                    and w["requested"] >= c["n_samples"], "invalid spin host work counts")
        else:
            require("spin_host_work" not in c, "spin host deduplication on second sampler")
        if "spin_host_fallback" in c:
            w = c.get("spin_host_work")
            require(isinstance(c["spin_host_fallback"], str) and c["spin_host_fallback"] and isinstance(w, dict)
                    and w.get("evaluated") == w.get("requested"), "invalid record of the return to ordinary host calls")
    compact_checks = isinstance(groups, list) and any(
        isinstance(g, dict) and "control_check" in g for g in groups)
    tj_compact = inst["model"] == "tJ" and meta.get("plain") is False and c.get("kind") != "mps"
    if tj_compact or "spin_compact" in meta or "compact_work" in c or "compact_fallback" in c or compact_checks:
        require((tj_compact and "spin_compact" not in meta) or
                (SC.is_spin(inst) and c.get("kind") != "mps" and meta.get("spin_compact") is True),
                "invalid compact estimator protocol")
        if c.get("variant") == "first":
            require("compact_work" not in c and not compact_checks, "first sampler must keep its original estimator")
        elif "compact_fallback" in c:
            require(isinstance(c["compact_fallback"], str) and c["compact_fallback"] and "compact_work" not in c
                    and not compact_checks, "invalid record of the return to the ordinary estimator")
        else:
            w = c.get("compact_work")
            require(isinstance(w, dict) and all(type(w.get(k)) is int for k in
                    ("samples", "connections", "padding_skipped", "model_rows"))
                    and w["samples"] == c.get("n_samples") and w["connections"] >= w["samples"]
                    and (not tj_compact or (type(w.get("diagonal_reused")) is int and w["diagonal_reused"] == w["samples"]))
                    and 0 <= w["padding_skipped"] <= w["connections"] - (w["samples"] if tj_compact else 0)
                    and w["model_rows"] >= (0 if tj_compact else w["samples"]) + w["connections"] - w["padding_skipped"],
                    "missing or invalid compact estimator counts")
            for i, check in enumerate(groups if isinstance(groups, list) else []):
                ctrl = check.get("control_check") if isinstance(check, dict) else None
                n = SC.KERNEL_CHECK["n" if i == 0 else "n_block"]
                require(isinstance(ctrl, dict) and ctrl.get("pass") is True and ctrl.get("n") == n
                        and check.get("n") == n and finite_number(ctrl.get("max_rel"))
                        and 0 <= ctrl["max_rel"] <= SC.KERNEL_CHECK["rtol"],
                        "missing or failed compact control check")
    if "spin_guide_sha256" in meta or "guided_burn" in c:
        require(valid_guide_report(inst, c, meta), "missing, inconsistent or failed guided burn evidence")
    require(valid_hybrid(inst, c, meta), "missing, inconsistent or failed hybrid PT evidence")
    if "spin_batch" in meta:
        require(SC.is_spin(inst) and c.get("kind") != "mps" and meta.get("framework") in ("jax", "flax")
                and type(meta["spin_batch"]) is int and meta["spin_batch"] > 0,
                "invalid spin batch settings")
    if "resumed_at" in c:
        require(valid_stops(inst, c), "invalid record of stops")
    require(isinstance(c.get("state_hash"), str) and c.get("state_hash"), "missing state hash")
    require(type(c.get("seed")) is int and 0 <= c["seed"] < 2**32, "missing or invalid seed")
    require(c.get("qualified") is True and c.get("status") in ("pass", "warn"), "unqualified score")
    kernels = kernels and accelerated(c)
    problem = gaussian_problem(inst, c)
    require(problem is None, problem)
    require(c.get("full_budget") is True and full_budget(inst, c)
            and c.get("evidence") == ("accelerated" if kernels else "research"),
            "full budget not established")
    if c.get("kind") == "mps":
        require(mpo_gauge(inst, c), "missing or inconsistent MPS QR gauge or sampling cross-check")
        require(c.get("state_hash") == meta.get("checkpoint_sha256"), "MPS checksum mismatch")
        if inst["model"] in I.MOLECULE_MODELS:
            from .chem import MAX_ORBITALS, is_chem
            frame = c.get("orbitals")
            gates = c.get("gates")
            require(is_chem(inst) and isinstance(frame, dict)
                    and type(frame.get("n")) is int and type(frame.get("basis_functions")) is int
                    and 0 < frame["n"] <= min(MAX_ORBITALS, frame["basis_functions"])
                    and frame.get("kind") in ("Loewdin", "the file's own")
                    and isinstance(gates, list) and sum(isinstance(g, dict) and g.get("name") == "second cut"
                                                       for g in gates) == 1,
                    "missing or inconsistent hydrogen MPS orbitals or second cut")
        if inst["model"] == "Impurity":
            from . import impurity as IM
            require(meta.get("hamiltonian_sha256") == file_digest(IM.file_for(inst)),
                    "impurity Hamiltonian checksum mismatch")
            require(meta.get("impurity_mps") == "endpoint-v1", "missing impurity protocol")
            require(meta.get("variance") in ("auto", "yes", "no"), "missing variance setting")
        if needs_cross_check(inst):
            require(sampling_cross_check(c), "missing or invalid sampling cross-check")
    else:
        require(bool(meta.get("state_file_sha256")), "state source missing")
        require(c.get("variant") in ("first", "second"), "unknown sampler")
        # Q-04's accelerated cards carry the original scorer's name. Prefer
        # the stronger evidence in those cards over a version label.
        if kernels:
            problem = kernel_problem(inst, c)
            require(problem is None, problem)
        elif inst["model"] in I.HEG_MODELS:
            require(not accelerated(c) and "C++ kernel" not in str(c.get("evaluator", "")) and
                    "compression_kernel" not in c and "kernel_check" not in c,
                    "accelerated HEG card, keep separate from standard pairs")
        require(c.get("n_chains") in standard_chains(inst, c.get("variant")) and meta.get("spin_chains") is None,
                "diagnostic or nonstandard chain count")
        # Cards from before the field carry another source digest, which is refused above.
        want = (1 if meta.get("plain") else SC.SECOND_SWEEPS) if SC.is_spin(inst) and c.get("variant") == "second" else None
        require(type(c.get("sweeps_per_sample")) is type(want) and c.get("sweeps_per_sample") == want,
                "missing or nonstandard spacing of the second sampler's samples")
        require(type(c.get("n_burn")) is int and c["n_burn"] >= burn_floor(inst, c.get("variant")),
                "missing or short burn-in")
        require(all(type(c.get(k)) is int and c[k] > 0 for k in ("n_chains", "n_steps"))
                and c["n_chains"] * c["n_steps"] == c.get("n_samples"), "sample count mismatch")
    problem = gate_evidence(inst, c)
    if problem:
        errors.append(f"{tag}: {problem}")
    for key in ("gates", "physics_gates", "kernel_checks"):
        group = c.get(key, [])
        if not isinstance(group, list) or any(not isinstance(g, dict) or g.get("status") == "fail"
                                              or g.get("pass") is False for g in group):
            errors.append(f"{tag}: failed check in {key}")
    if not isinstance(c.get("repeat_check", {}), dict) or c.get("repeat_check", {}).get("pass") is False:
        errors.append(f"{tag}: failed repeat check")
    require(valid_estimate(c), "invalid energy or uncertainty")
    if valid_estimate(c):
        divisor = I.per_site_divisor(inst) or 1.0
        for field in ("energy", "sigma"):
            total, per_site = field + "_total", field + "_per_site"
            require(total in c and math.isclose(c[total] / divisor, c[per_site], rel_tol=1e-12),
                    f"missing or inconsistent {field} total and per-site value")
    return errors


def audit(inst, a, b, *, kernels=False):
    """Check both cards before a research verdict."""
    digest = source_digest()
    errors = (audit_card(inst, a, "A", digest=digest, kernels=kernels)
              + audit_card(inst, b, "B", digest=digest, kernels=kernels))
    if kernels and any(a["heg_kernel"].get(k) != b["heg_kernel"].get(k) for k in ("name", "form", "sources_sha256")
                       if isinstance(a.get("heg_kernel"), dict) and isinstance(b.get("heg_kernel"), dict)):
        errors.append("different kernels")
    if a.get("kind") != b.get("kind"):
        errors.append("mixed measurement types")
    elif a.get("kind") != "mps" and (a.get("variant"), b.get("variant")) not in (
            ("first", "second"), ("second", "first")):
        errors.append("a sampled research pair needs one first and one second measurement")
    if a.get("research") != b.get("research"):
        errors.append("different state files, checkpoints, verifier builds, dependencies or protocols")
    return errors
