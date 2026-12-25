"""Block contraction (qrec_verify/mps_blocks.py) against the dense one (qrec_verify/mps.py).

    python tests/test_mps_blocks.py            random states with and without charges, <H> and <H^2>
    python tests/test_mps_blocks.py tJ         one model
"""

from __future__ import annotations

import sys

import numpy as np

from test_mps import MPS, fake_inst, random_sector_mps, row_order
from qrec_verify import mps_blocks as B

CASES = [("J1J2", 3, 4, "O", {"J1": 1.0, "J2": 0.5}, "spin-half", [6]),
         ("J1J2", 4, 3, "P", {"J1": 1.0, "J2": 0.5}, "spin-half", [6]),
         ("TFIsing", 3, 3, "O", {"h": 3.0}, "spin-half", None),
         ("Hubbard", 3, 3, "O", {"U": 8.0, "Nf": 4, "t2": -0.25}, "electron", [4, 4]),
         ("tJ", 3, 3, "O", {"J": 0.4, "nn_term": True, "N_up": 4, "N_dn": 3}, "electron", [4, 3])]


def dense_random(n, d, chi, rng, dtype):
    dims = [1] + [chi] * (n - 1) + [1]
    out = [rng.normal(size=(dims[k], d, dims[k + 1])) for k in range(n)]
    return [a + 1j * rng.normal(size=a.shape) for a in out] if dtype is complex else out


def scramble(ts, rng):
    """The same state with every bond permuted and rescaled, and dead states added."""
    out, perm, scale = [], np.zeros(1, int), np.ones(1)
    for k, A in enumerate(ts):
        A = A[perm] / scale[:, None, None]
        if k < len(ts) - 1:
            A = np.concatenate([A, np.zeros(A.shape[:2] + (2,))], 2)
            perm, scale = rng.permutation(A.shape[2]), rng.uniform(0.3, 3, A.shape[2])
            A = A[:, :, perm] * scale
            pad = np.zeros((2,) + ts[k + 1].shape[1:])
            ts[k + 1] = np.concatenate([ts[k + 1], pad], 0)
        out.append(A)
    return out


def compare(name, ts, mpo, basis):
    worst = 0.0
    for layers in (1, 2):
        ref = MPS.contract(ts, mpo, layers=layers)
        plan = B.Plan(lambda k: ts[k], len(ts), mpo.W, basis, layers)
        got = B.contract(plan)
        scale = max(1.0, abs(ref["value"]))
        dev = max(abs(ref["value"] - got["value"]) / scale, abs(ref["imag"] - got["imag"]) / scale,
                  abs(ref["log_norm"] - got["log_norm"]))
        worst = max(worst, dev)
    dense = MPS.cost_estimate([1] + [t.shape[2] for t in ts], mpo.bond_dims, ts[0].shape[1])["tflop_energy"]
    first = B.Plan(lambda k: ts[k], len(ts), mpo.W, basis)
    print(f"{name:52s} charges {str(first.names):20s} deviation {worst:.1e}  operations / {dense / first.cost()['tflop']:.1f}")
    assert worst < 1e-10, name
    return first.names


def main():
    only = sys.argv[1:]
    rng = np.random.default_rng(7)
    for model, lx, ly, bc, params, basis, target in CASES:
        if only and model not in only:
            continue
        inst = fake_inst(model, lx, ly, bc, **params)
        n, d = lx * ly, MPS.BASES[basis]
        for order in (np.arange(n), np.array(row_order(lx, ly)), rng.permutation(n)):
            mpo = MPS.build_mpo(inst, order)
            for dtype in (float, complex):
                tag = f"{model} {lx}x{ly} {bc} {dtype.__name__}"
                if target is not None:
                    ts = random_sector_mps(n, basis, target, 3, rng, dtype)
                    names = compare(tag + " one sector", ts, mpo, basis)
                    assert names == (["Sz"] if basis == "spin-half" else ["N_up", "N_dn"])
                    assert compare(tag + " permuted, dead states", scramble(list(ts), rng), mpo, basis) == names
                    ts[n // 2][0, :, 0] += 0.1       # breaks the charge: no block may be assumed
                    compare(tag + " charge broken at one site", ts, mpo, basis)
                if model == "TFIsing":
                    ts = random_sector_mps(n, basis, [4], 3, rng, dtype)         # charges along x, turned to z
                    ts = [np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], 1) for a in ts]
                    assert compare(tag + " flip parity", ts, mpo, basis) == ["flip parity"]
                compare(tag + " no charge", dense_random(n, d, 7, rng, dtype), mpo, basis)
    print("all equal")


if __name__ == "__main__":
    sys.exit(main())
