"""The certificate file: strict reading, exact numbers and the binding to one instance (LOWER_BOUNDS.md, "Format").

Everything here is common to all proof types. A certificate is JSON with exactly these keys:

    schema   "qmbl-lower-certificate/1"
    problem  what is bounded: the output of `op_verify.py lower-bind`, compared field by field with the instance
    claim    {"energy_total": "p/q", "energy_per_site": "p/q"} in QMBL's storage units
    proof    {"type": NAME, ...}: the data of one checker of registry.py
    about    optional free text (authors, sources); ignored

Numbers that carry a proof are integers or strings "p/q"; JSON floats are refused in a certificate. The instance's
own decimals are read as the exact decimals written in the file.
"""

from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction

from .. import instance as I

SCHEMA = "qmbl-lower-certificate/1"
MAX_BYTES = 32 * 2 ** 20
_DECIMAL = re.compile(r"-?[0-9]{1,40}(\.[0-9]{1,40})?([eE][+-]?[0-9]{1,2})?")
_RATIONAL = re.compile(r"-?(0|[1-9][0-9]{0,59})(/[1-9][0-9]{0,59})?")

# An instance's top-level fields: those that define the problem, and those that only describe or report on it.
# A field in neither list is refused, because it could change the Hamiltonian.
# `cluster` is prose about the lattice; the geometry itself is bound by the checker's hash of the Hamiltonian.
DEFINING = ("instance_id", "model", "lattice", "boundary", "n_sites", "params", "n_electrons")
DESCRIPTIVE = {"cluster", "rows", "coverage", "qmbl_ed_cost", "corrections", "relabelled", "split", "not_printed", "spectrum"}


class Rejected(Exception):
    """The certificate is not accepted. `code` is stable and machine-readable (LOWER_BOUNDS.md, "Result")."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


def _object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise Rejected("malformed", f"duplicate key {k!r}")
        out[k] = v
    return out


def _no_constant(s):
    raise Rejected("malformed", f"{s} is not a number")


def _no_float(s):
    raise Rejected("malformed", f"floating-point number {s} in a certificate; write \"p/q\"")


def _decimal(s):
    if not _DECIMAL.fullmatch(s):
        raise Rejected("malformed", f"number {s[:60]} in the instance file")
    return Fraction(s)


def _parse(raw: bytes, what: str, parse_float) -> dict:
    if len(raw) > MAX_BYTES:
        raise Rejected("resource_limit", f"{what} is larger than {MAX_BYTES} bytes")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_float=parse_float,
                         parse_constant=_no_constant)
    except (ValueError, RecursionError) as exc:
        raise Rejected("malformed", f"{what} is not valid JSON: {exc}") from None
    if not isinstance(obj, dict):
        raise Rejected("malformed", f"{what} is not a JSON object")
    return obj


def read_instance(raw: bytes) -> dict:
    """A QMBL instance file with its decimals as exact fractions."""
    inst = _parse(raw, "instance file", _decimal)
    for k in ("instance_id", "model", "lattice", "n_sites", "params", "rows"):
        if k not in inst:
            raise Rejected("malformed", f"not a QMBL instance file (no {k!r})")
    unknown = set(inst) - set(DEFINING) - DESCRIPTIVE
    if unknown:
        raise Rejected("unsupported_problem", f"instance fields this version does not know: {sorted(unknown)}")
    if not isinstance(inst["params"], dict) or not is_int(inst["n_sites"]) or inst["n_sites"] < 1:
        raise Rejected("malformed", "instance file: params or n_sites")
    return inst


def read_certificate(raw: bytes) -> dict:
    cert = _parse(raw, "certificate", _no_float)
    if cert.get("schema") != SCHEMA:
        raise Rejected("unsupported_schema", f"schema {cert.get('schema')!r}; this version reads {SCHEMA!r}")
    keys(cert, "certificate", ("schema", "problem", "claim", "proof"), ("about",))
    keys(cert["claim"], "claim", ("energy_total", "energy_per_site"))
    if not isinstance(cert["proof"], dict) or not isinstance(cert["proof"].get("type"), str):
        raise Rejected("malformed", "proof needs a 'type' string")
    return cert


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def keys(obj, what: str, required, optional=()) -> None:
    """Exactly the keys a checker reads: a missing or an unknown one is refused, never ignored."""
    if not isinstance(obj, dict):
        raise Rejected("malformed", f"{what} is not an object")
    missing, unknown = set(required) - set(obj), set(obj) - set(required) - set(optional)
    if missing or unknown:
        raise Rejected("malformed", f"{what}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def rational(x, what: str) -> Fraction:
    if is_int(x):
        x = str(x) if abs(x) < 10 ** 60 else ""
    if not isinstance(x, str) or not _RATIONAL.fullmatch(x):
        raise Rejected("malformed", f"{what}: expected an integer or a string \"p/q\" of at most 60 digits each")
    return Fraction(x)


def _canonical(v):
    """Exact, order-free JSON value: 8, 8.0 and 8.00 are one number, written "8"."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, Fraction)):
        return str(Fraction(v))
    if isinstance(v, dict):
        return {k: _canonical(v[k]) for k in sorted(v)}
    if isinstance(v, list):
        return [_canonical(x) for x in v]
    raise Rejected("malformed", f"unexpected value of type {type(v).__name__}")


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def per_site_divisor(inst: dict) -> Fraction:
    d = I.per_site_divisor(inst)
    if d is None:
        raise Rejected("unsupported_problem", f"no per-site unit is defined for model {inst['model']!r}")
    return Fraction(d)


def problem_of(inst: dict, sector: dict, units: str) -> dict:
    """The `problem` block of a certificate for this instance. `sector` and `units` come from the checker, which
    knows the model; the hash covers all of it, and no row or note of the instance file."""
    p = {k: _canonical(inst[k]) for k in DEFINING if k in inst}
    p["sector"] = _canonical(sector)
    p["units"] = {"energy_total": units, "per_site_divisor": str(per_site_divisor(inst))}
    p["sha256"] = digest(p)
    return p


def check_problem(stated, actual: dict) -> None:
    """The certificate's problem block against the instance's own, field by field."""
    if not isinstance(stated, dict):
        raise Rejected("malformed", "problem is not an object")
    wrong = sorted(k for k in set(stated) | set(actual) if k != "sha256" and stated.get(k) != actual.get(k))
    if wrong:
        code = "units_mismatch" if wrong == ["units"] else "problem_mismatch"
        k = wrong[0]
        raise Rejected(code, f"the certificate is for another problem, fields {wrong}: "
                             f"{k} is {str(stated.get(k))[:120]!r}, the instance has {str(actual.get(k))[:120]!r}")
    if stated.get("sha256") != actual["sha256"]:
        raise Rejected("problem_mismatch", "problem.sha256 is not the hash of this problem")


def check_claim(claim: dict, divisor: Fraction) -> Fraction:
    """The claimed total, after checking that total and per-site value are the same energy in QMBL's units."""
    total = rational(claim["energy_total"], "claim.energy_total")
    site = rational(claim["energy_per_site"], "claim.energy_per_site")
    if site * divisor != total:
        raise Rejected("units_mismatch", f"claim: {site} per site times {divisor} is not the total {total}")
    return total
