"""Evidence checks for the research fork. These do not authenticate third-party cards."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
from numbers import Real
from pathlib import Path
import platform
import subprocess

from . import continuum as CT, instance as I, molecule as MOL, score as SC

VERSION = "research-stable 2.2 (based on QMBL v1.14.3)"
ROOT = Path(__file__).resolve().parent.parent


def fingerprint(inst):
    # Include the references too. A change of targets should be explicit.
    data = json.dumps(inst, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_digest():
    h = hashlib.sha256()
    files = [ROOT / "op_verify.py"]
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


def provenance(inst, args):
    """Capture the files before the measurement. Also retain the scorer's in-memory state_hash."""
    from .external import parse_spec
    meta = dict(instance_sha256=fingerprint(inst), verifier_sha256=source_digest(),
                verifier_commit=revision(), dependencies=versions())
    if args.cmd == "mps-score":
        return dict(meta, checkpoint_sha256=file_digest(args.mps))
    kind, spec = parse_spec(args.state)
    if kind in ("c", "julia", "det"):
        path, name = spec, None
    else:
        path, name = spec.rsplit(":", 1)
    return dict(meta, framework=kind, entry_point=name, state_file_sha256=file_digest(path),
                checkpoint_sha256=file_digest(args.params) if args.params else None,
                kernel_sha256=file_digest(args.kernel.rsplit(":", 1)[0]) if args.kernel else None,
                refresh=args.heg_burnin_refresh, spin_burn=getattr(args, "spin_burn", None),
                spin_chains=getattr(args, "spin_chains", None))


def budget(inst):
    if inst["model"] in I.HEG_MODELS:
        return CT.HEG["min_samples"]
    if MOL.is_continuum_hydrogen(inst):
        return MOL.MOLECULE["min_samples"]
    return (SC.SPIN if SC.is_spin(inst) else SC.FERMION)["min_samples"]


def full_budget(inst, card):
    if card.get("kind") == "mps":
        return (card.get("deterministic") is True and card.get("method") == "exact MPS contraction"
                and card.get("sigma_per_site") == 0)
    n, requested = card.get("n_samples"), card.get("budget_samples")
    return (type(n) is int and type(requested) is int and n >= requested >= budget(inst)
            and card.get("stop") in ("budget", "target"))


def burn_floor(inst, variant):
    if inst["model"] in I.HEG_MODELS:
        n = int(inst["n_sites"])
        return max(CT.HEG["n_burn"], 20 * n) * (n if variant == "second" else 1)
    if MOL.is_continuum_hydrogen(inst):
        return MOL.MOLECULE["n_burn"] * (int(inst["n_sites"]) if variant == "second" else 1)
    return (SC.SPIN if SC.is_spin(inst) else SC.FERMION)["n_burn"]


def standard_chains(inst, variant):
    if inst["model"] in I.HEG_MODELS:
        return (CT.HEG["n_chains"],)
    if MOL.is_continuum_hydrogen(inst):
        return tuple(MOL.CHAINS.values())
    if variant == "second":
        return (SC.SECOND["spin_chains" if SC.is_spin(inst) else "fermion_chains"],)
    return ((SC.SPIN if SC.is_spin(inst) else SC.FERMION)["n_chains"],)


def stamp(inst, card, meta):
    if card.get("qualified") and not valid_estimate(card):
        card.update(qualified=False, status="fail", beats_qmbl_bar=False, beats_project_bar=False)
        card.setdefault("gates", []).append(dict(name="estimate", status="fail",
                                                 detail="Invalid energy or uncertainty"))
    full = full_budget(inst, card) and (card.get("kind") == "mps" or
            (card.get("n_burn", 0) >= burn_floor(inst, card.get("variant")) and
             card.get("n_chains") in standard_chains(inst, card.get("variant")) and
             meta.get("spin_chains") is None))
    card.update(verifier=VERSION, research=meta, full_budget=full,
                evidence="research" if full else "screen")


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
    alpha = (card.get("values") or {}).get("alpha")
    return ((finite_number(alpha) and alpha < 2) or
            any(g.get("name") == "tails" and "sigma unreliable" in g.get("detail", "")
                for g in card.get("gates", [])))


def audit(inst, a, b):
    """Fail closed on incomplete, mixed, stale, or abbreviated runs before a research verdict."""
    errors = []
    digest = source_digest()
    for tag, c in (("A", a), ("B", b)):
        def require(ok, message):
            if not ok:
                errors.append(f"{tag}: {message}")

        meta = c.get("research")
        meta = meta if isinstance(meta, dict) else {}
        require(c.get("instance_id") == inst["instance_id"] and meta.get("instance_sha256") == fingerprint(inst),
                "wrong or missing instance, settings or references")
        require(c.get("verifier") == VERSION and meta.get("verifier_sha256") == digest,
                "different or missing verifier version or source")
        require(bool(meta.get("dependencies")), "missing dependency versions")
        require(isinstance(c.get("state_hash"), str) and c.get("state_hash"), "missing state hash")
        require(type(c.get("seed")) is int and 0 <= c["seed"] < 2**32, "missing or invalid seed")
        require(c.get("qualified") is True and c.get("status") in ("pass", "warn"), "unqualified score")
        require(c.get("full_budget") is True and c.get("evidence") == "research" and full_budget(inst, c),
                "full budget not established")
        if c.get("kind") == "mps":
            require(c.get("state_hash") == meta.get("checkpoint_sha256"), "MPS checksum mismatch")
        else:
            require(bool(meta.get("state_file_sha256")), "state source missing")
            require(c.get("variant") in ("first", "second"), "unknown sampler")
            # Q-04's accelerated cards carry the original scorer's name. Prefer
            # the stronger evidence in those cards over a version label.
            if inst["model"] in I.HEG_MODELS:
                require("C++ kernel" not in str(c.get("evaluator", "")) and
                        "compression_kernel" not in c and "kernel_check" not in c,
                        "accelerated HEG card, keep separate from standard pairs")
            require(c.get("n_chains") in standard_chains(inst, c.get("variant")) and meta.get("spin_chains") is None,
                    "diagnostic or nonstandard chain count")
            require(type(c.get("n_burn")) is int and c["n_burn"] >= burn_floor(inst, c.get("variant")),
                    "missing or short burn-in")
            require(all(type(c.get(k)) is int and c[k] > 0 for k in ("n_chains", "n_steps"))
                    and c["n_chains"] * c["n_steps"] == c.get("n_samples"), "sample count mismatch")
        require(valid_estimate(c), "invalid energy or uncertainty")
        for key in ("gates", "physics_gates", "kernel_checks"):
            if any(g.get("status") == "fail" or g.get("pass") is False for g in c.get(key, [])):
                errors.append(f"{tag}: failed check in {key}")
        if c.get("repeat_check", {}).get("pass") is False:
            errors.append(f"{tag}: failed repeat check")
    if a.get("kind") != b.get("kind"):
        errors.append("mixed measurement types")
    elif a.get("kind") != "mps" and (a.get("variant"), b.get("variant")) not in (
            ("first", "second"), ("second", "first")):
        errors.append("a sampled research pair needs one first and one second measurement")
    if a.get("research") != b.get("research"):
        errors.append("different state files, checkpoints, verifier builds, dependencies or protocols")
    return errors
