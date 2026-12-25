"""The proof types this verifier accepts. A type is here because its checker is in this repository and was reviewed;
a certificate can only name one, never bring one. LOWER_BOUNDS.md, "Adding a checker", has the contract."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from . import lattice_cluster
from .certificate import Rejected


@dataclass(frozen=True)
class Checker:
    version: str                    # raised whenever a change could alter a verdict
    arithmetic: str                 # what the final inequality rests on
    supports: Callable[[dict], bool]
    describe: Callable[[dict], tuple[dict, str]]            # instance -> (sector, units) of the problem block
    bind: Callable[[dict], dict]                            # instance -> further fields the proof must repeat
    check: Callable[[dict, dict, Fraction], tuple[Fraction, dict]]  # instance, proof, claim -> (proved total, evidence)
    sources: tuple[str, ...]        # files of qrec_verify it relies on, hashed into the result


CHECKERS = {
    "lattice-cluster": Checker(
        version="1", arithmetic="exact integers and rationals (binary64 products only where proved exact)",
        supports=lattice_cluster.supports, describe=lattice_cluster.describe, bind=lattice_cluster.bind,
        check=lattice_cluster.check,
        sources=("lower/lattice_cluster.py", "lower/positivity.py", "hamiltonians.py")),
}


def get(name: str) -> Checker:
    if name not in CHECKERS:
        raise Rejected("unsupported_proof_type", f"no checker for proof type {name[:80]!r}; known: {sorted(CHECKERS)}")
    return CHECKERS[name]
