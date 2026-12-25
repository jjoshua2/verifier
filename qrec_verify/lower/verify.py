"""One certificate against one instance -> one machine-readable result (LOWER_BOUNDS.md, "Result")."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import platform
import time
from fractions import Fraction

from .. import instance as I
from . import certificate as C
from . import registry
from .certificate import Rejected

VERSION = "lower-check 1"
RESULT_SCHEMA = "qmbl-lower-result/1"
COMMON_SOURCES = ("lower/certificate.py", "lower/registry.py", "lower/verify.py", "instance.py")
CONFLICT_RTOL = Fraction(1, 10 ** 4)        # rows are printed to four digits and more


def _round_down(x: Fraction) -> float:
    f = float(x)
    return math.nextafter(f, -math.inf) if Fraction(f) > x else f


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sources(names) -> dict:
    root = pathlib.Path(__file__).resolve().parent.parent
    return {n: _sha((root / n).read_bytes()) for n in sorted(names)}


def binding(raw_instance: bytes, proof_type: str) -> dict:
    """The `problem` block and the proof's own binding fields for an instance: what an author copies in."""
    inst = C.read_instance(raw_instance)
    ch = _checker(inst, proof_type)
    return {"schema": C.SCHEMA, "problem": C.problem_of(inst, *ch.describe(inst)),
            "proof": {"type": proof_type, **ch.bind(inst)}}


def _checker(inst, name) -> registry.Checker:
    ch = registry.get(name)
    if not ch.supports(inst):
        raise Rejected("unsupported_problem", f"proof type {name!r} does not cover model {inst['model']!r}")
    return ch


def _shipped(inst: dict) -> str:
    """The instance against the copy in this repository, where there is one."""
    try:
        path = (I.INSTANCES / f"{inst['instance_id']}.json").resolve()
        if not path.is_relative_to(I.INSTANCES.resolve()) or not path.is_file():
            return "no copy in instances/"
    except (OSError, ValueError):
        return "no copy in instances/"
    own = C.read_instance(path.read_bytes())
    for k in C.DEFINING:
        if C._canonical(own.get(k)) != C._canonical(inst.get(k)):
            raise Rejected("problem_mismatch", f"the instance file differs from the verifier's copy in {k!r}")
    return "same problem as the copy in instances/"


def _compare(inst: dict, bound: Fraction, divisor: Fraction) -> dict:
    """The proved bound next to the instance's rows. An unflagged exact or variational energy below it means an error
    somewhere, in the row, the instance file or this verifier."""
    out = {"best_variational_total": None, "exact_total": None, "gap_to_lowest_per_site": None, "conflicts": []}
    known = []
    for r in inst["rows"]:
        if r.get("bound_type") not in ("exact", "variational") or r.get("defect"):
            continue
        e, s = Fraction(r["energy"]), Fraction(r.get("sigma") or 0)
        known.append(e)
        key = "exact_total" if r["bound_type"] == "exact" else "best_variational_total"
        if out[key] is None or e < out[key]:
            out[key] = e
        if e + 5 * s + CONFLICT_RTOL * abs(e) < bound:
            out["conflicts"].append({"energy_total": float(e), "sigma": float(s), "bound_type": r["bound_type"],
                                     "method": r.get("method")})
    if known:
        out["gap_to_lowest_per_site"] = float((min(known) - bound) / divisor)
    for k in ("best_variational_total", "exact_total"):
        out[k] = None if out[k] is None else float(out[k])
    return out


def verify(raw_instance: bytes, raw_certificate: bytes) -> dict:
    """The result of `op_verify.py lower-check`. `verified` is true only when every step ran and passed; any refusal,
    error or lack of memory leaves it false."""
    t0 = time.time()
    out = {"schema": RESULT_SCHEMA, "verifier": VERSION, "verified": False, "code": "internal_error", "reason": None,
           "quantity": "lower bound on the ground-state energy (not a variational energy)",
           "instance_id": None, "problem_sha256": None, "instance_file_sha256": _sha(raw_instance),
           "certificate_sha256": _sha(raw_certificate), "proof_type": None, "claim": None, "proved": None,
           "checker": None, "evidence": None, "comparison": None}
    try:
        inst = C.read_instance(raw_instance)
        out["instance_id"] = inst["instance_id"]
        cert = C.read_certificate(raw_certificate)
        name = cert["proof"]["type"]
        out["proof_type"] = name
        ch = _checker(inst, name)
        out["checker"] = {"name": name, "version": ch.version, "arithmetic": ch.arithmetic,
                          "source_sha256": _sources(COMMON_SOURCES + ch.sources)}
        out["instance_source"] = _shipped(inst)
        problem = C.problem_of(inst, *ch.describe(inst))
        out["problem_sha256"] = problem["sha256"]
        C.check_problem(cert["problem"], problem)
        divisor = C.per_site_divisor(inst)
        claim = C.check_claim(cert["claim"], divisor)
        out["claim"] = _energies(claim, divisor)
        bound, out["evidence"] = ch.check(inst, cert["proof"], claim)
        out["proved"] = _energies(bound, divisor)
        if claim > bound:
            raise Rejected("claim_not_proved", f"the claim {claim} is above the proved bound {bound}")
        out["comparison"] = _compare(inst, claim, divisor)
        if out["comparison"]["conflicts"]:
            raise Rejected("conflicts_with_known_energy",
                           "the instance lists an energy below this bound: an error to find, not a result")
        out.update(verified=True, code="verified", reason=None)
    except Rejected as exc:
        out.update(verified=False, code=exc.code, reason=exc.reason)
    except MemoryError:
        out.update(verified=False, code="resource_limit", reason="out of memory")
    except Exception as exc:  # noqa: BLE001  (fail closed: an error here is never a pass)
        out.update(verified=False, code="internal_error", reason=f"{type(exc).__name__}: {exc}")
    import numpy
    import scipy
    out["environment"] = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                          "machine": platform.machine()}
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def _energies(total: Fraction, divisor: Fraction) -> dict:
    """Exact strings, and floats rounded down so that they too are lower bounds."""
    return {"energy_total": str(total), "energy_per_site": str(total / divisor),
            "energy_total_float": _round_down(total), "energy_per_site_float": _round_down(total / divisor)}


def to_json(result: dict) -> str:
    return json.dumps(result, indent=1, allow_nan=False)
