"""Block contraction (qrec_verify/mps_blocks.py) against the dense one (qrec_verify/mps.py).

    python tests/test_mps_blocks.py            random states with and without charges, <H> and <H^2>
    python tests/test_mps_blocks.py tJ         one model
"""

from __future__ import annotations

import sys

import numpy as np

from test_mps import MPS, write_mps, fake_inst, random_sector_mps, row_order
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


def first_plan(ts, mpo, basis):
    return B.Plan(lambda k: ts[k], len(ts), mpo.W, basis)


def check_sampler(name, ts, plan):
    """The same samples and amplitudes as the dense code: samples by their frequencies, amplitudes one by one."""
    s, (rc, _) = B.Sampler(plan), MPS.right_canonical(ts)
    idx = s.sample(4000, np.random.default_rng(1))
    a, b = s.amplitudes(idx), MPS.amplitudes(rc, idx)
    phase = b[0] / a[0]
    assert abs(abs(phase) - 1) < 1e-10 and np.max(np.abs(a * phase - b)) < 1e-11, name
    other = np.random.default_rng(2).integers(0, plan.d, idx.shape)              # mostly outside the sector
    assert np.max(np.abs(s.amplitudes(other) * phase - MPS.amplitudes(rc, other))) < 1e-11, name
    p = np.abs(b) ** 2
    codes, n = np.unique(idx, axis=0, return_counts=True)
    q = np.abs(s.amplitudes(codes)) ** 2 * len(idx)
    big = q > 10
    chi2, dof = np.sum((n[big] - q[big]) ** 2 / q[big]), max(int(big.sum()), 1)
    assert chi2 < dof + 6 * np.sqrt(2 * dof) and p.min() > 0, (name, chi2, dof)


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
    if first_plan(ts, mpo, basis).names and not first_plan(ts, mpo, basis).rotated:
        check_sampler(name, ts, first_plan(ts, mpo, basis))
    dense = MPS.cost_estimate([1] + [t.shape[2] for t in ts], mpo.bond_dims, ts[0].shape[1])["tflop_energy"]
    first = first_plan(ts, mpo, basis)
    print(f"{name:52s} charges {str(first.names):20s} deviation {worst:.1e}  operations / {dense / first.cost()['tflop']:.1f}")
    assert worst < 1e-10, name
    return first.names


def check_square(name, ts, mpo, basis):
    """H^2 with merged channels: the same value as the full operator, from the blocks of the energy's plan."""
    first = first_plan(ts, mpo, basis)
    full, small = first.squared(compact=False), first.squared()
    a, b = B.contract(full)["value"], B.contract(small)["value"]
    assert abs(a - b) <= 1e-12 * max(1.0, abs(a)), (name, a, b)
    D, D2 = max(full.Dl), max(small.Dl)
    assert D2 <= D and small.note == f"{D2} of {D} channels" and full.note == f"{D} channels"
    if basis == "electron":                             # O_a O_b = +- O_b O_a: about half the channels are left
        assert D2 < 0.65 * D, (name, D, D2)
    assert small.cost()["tflop"] <= full.cost()["tflop"] and small.cost()["gb"] <= full.cost()["gb"]
    # a merge that changes the operator is noticed, and the full one is used
    good = B.compress_square
    B.compress_square = lambda e, *a: (lambda r: ([(*x[:4], x[4] * (1 + 1e-6 * (k == 1))) for k, x in enumerate(r[0])],
                                                  *r[1:]))(good(e, *a))
    try:
        back = first.squared()
    finally:
        B.compress_square = good
    assert max(back.Dl) == D and "not merged" in back.note and not back.merged and small.merged
    print(f"{name:52s} H^2: {D} channels, {D2} after merging")


def test_evaluate_variance(tmp_path):
    """mps.evaluate: the merged and the full H^2 give one variance, and the card says which was used."""
    inst = fake_inst("Hubbard", 2, 3, "O", U=8.0, Nf=2, t2=-0.25)
    ts = random_sector_mps(6, "electron", [2, 2], 3, np.random.default_rng(3), float)
    path = write_mps(str(tmp_path / "s.h5"), ts, range(6), "electron")
    new, old = (MPS.evaluate(inst, path, n_samples=0, log=lambda *_: None, fast=f) for f in (True, False))
    assert abs(new["variance_total"] - old["variance_total"]) < 1e-10 * max(1.0, old["energy_total"] ** 2)
    assert " of " in new["cost"]["variance_operator"] and " of " not in old["cost"]["variance_operator"]
    assert new["speedups"]["variance_operator"]["used"] and old["speedups"] == "off"
    assert new["cost"]["gb_variance"] < new["cost"]["gb_variance_dense"] == old["cost"]["gb_variance"]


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
                    check_square(tag, ts, mpo, basis)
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
