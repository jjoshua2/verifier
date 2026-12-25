"""Certified lower bounds: `op_verify.py lower-check` (LOWER_BOUNDS.md).

A variational entry is an upper bound on the ground-state energy E0 because of what a state is. A lower bound
needs a proof. This package checks proofs that are pure data: a certificate names a proof type, a checker of this
package (`registry.py`) reads its numbers, builds the Hamiltonian itself from the instance and decides with exact
arithmetic whether E_lower <= E0 follows. Nothing of a submission is ever executed or taken on trust.

It shares no code path with `score`, `mps-score` or `combine` and changes none of their results. It needs numpy
and scipy only.
"""

from .certificate import Rejected
from .verify import binding, to_json, verify

__all__ = ["Rejected", "binding", "to_json", "verify"]
