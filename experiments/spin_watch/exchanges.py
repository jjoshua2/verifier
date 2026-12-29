"""One-step acceptance for the archived delayed-acceptance sampler, no state updates."""
import ctypes
import json
import os
from pathlib import Path
import sys

import numpy as np
import cells
import pair
import second


def compare(x, cell, tw, fn):
    n = cell.N
    up, down = np.nonzero(x[:, None] > x[None, :])
    ij = np.vstack(([0, 0], np.column_stack((up, down)))).astype(np.int32)
    v = np.empty((len(ij), 6))
    fn(n, len(cell.J), cell.bi, cell.bj, cell.J, cell.f, *second.near(cell, -1),
       tw, np.ascontiguousarray(x, np.int32), ij, len(ij), v)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite exchange data")
    r, g, f, quick, gq, fq = (v[1:] / v[0]).T
    # Check the two paths against a third reconstruction using LAPACK.
    def det(spins):
        return np.linalg.slogdet(cell.f[spins>0][:, spins<0])
    sign, logabs = det(x)
    independent = []
    for i, j in ij[1:]:
        y = x.copy()
        y[i], y[j] = y[j], y[i]
        sg, log = det(y)
        independent.append(sign * sg * (1-2*((i+j)%2)) * np.exp(log-logabs))
    def discrepancies(left, right):
        return dict(outside_tolerance=int((~np.isclose(left, right, atol=1e-6, rtol=2e-5)).sum()),
                    worst_scaled=float(np.max(abs(left-right)/np.maximum(abs(right), 1.))))
    independent = np.asarray(independent)
    # A bond is proposed with probability 0.8, an ordered pair with 0.2.
    # Same-spin proposals leave the configuration unchanged.
    bonds = np.zeros((n, n))
    bonds[cell.bi, cell.bj] = cell.J
    couplings = (bonds + bonds.T)[up, down]
    p = .8 * (couplings != 0) / len(cell.J) + .4 / n**2
    def accept(ratio):
        return np.minimum(1., np.square(ratio))
    staged = p @ (accept(r) * accept(g) * accept(f/g))
    direct = p @ accept(r*f)
    diag = (cell.J.sum() - 2*couplings.sum()) / 4
    return dict(staged_update=p @ (accept(quick) * accept(gq) * accept(fq/gq)),
                direct_update=p @ accept(quick*fq),
                dressed_update=(diag + .5 * (couplings @ (quick*fq))) / n,
                rebuilt_vs_lapack=discrepancies(r, independent),
                update_vs_lapack=discrepancies(quick, independent),
                update_vs_rebuilt=discrepancies(quick, r),
                exchanges=len(up), condition=np.linalg.cond(cell.f[x>0][:, x<0]),
                host=(diag + .5 * (couplings @ r)) / n,
                dressed=(diag + .5 * (couplings @ (r*f))) / n,
                guide_factor=v[0, 1], target_factor=v[0, 2],
                staged=float(staged), direct=float(direct), ratio=float(direct/staged))


if __name__ == "__main__":
    if float(os.environ["POLY"]) != .85:
        raise ValueError("use POLY=0.85")
    z = np.load(sys.argv[1], allow_pickle=False)
    L, M, b, J = cells.cell(str(z["name"]))
    c = pair.Cell(L*M, b, J, z["f"])
    draws = json.loads(Path(sys.argv[2]).read_text())["draws"]
    dll = ctypes.CDLL(str(Path(sys.argv[3]).resolve()))
    fn = dll.exchanges
    i, ip, dp = ctypes.c_int, pair.ip, pair.dp
    fn.argtypes = [i, i, ip, ip, dp, dp, ip, ip, dp, ip, ip, i, dp]
    fn.restype = None
    rows = {}
    for t, record in draws.items():
        if len(record["spins"]) != c.N or sorted(record["spins"]) != sorted("+-"*(c.N//2)):
            raise ValueError("invalid configuration")
        x = np.array([1 if a == "+" else -1 for a in record["spins"]])
        rows[t] = compare(x, c, z["tw"], fn)
    print(json.dumps(rows, allow_nan=False, indent=2))
