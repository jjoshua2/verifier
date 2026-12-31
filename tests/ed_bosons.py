"""Exact diagonalisation of small phonon and boson lattices, from Kronecker products of one-particle and one-oscillator
matrices. Written apart from qrec_verify/bosons.py: it takes no code from there but the instance's numbers and bonds.
Phonons are cut at a TOTAL number, a subspace of the instance, so every energy is an upper bound of the exact one."""
import itertools
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from qrec_verify import bosons as B


def compositions(n, total, exact=False):
    """All n-tuples of non-negative integers with sum <= total (or == total), in lexicographic order."""
    rows = np.zeros((1, 0), np.int64)
    for _ in range(n):
        left = total - rows.sum(axis=1)
        rows = np.concatenate([np.repeat(rows, left + 1, axis=0),
                               np.concatenate([np.arange(k + 1) for k in left])[:, None]], axis=1)
    return rows[rows.sum(axis=1) == total] if exact else rows


def key(rows, base):
    return rows @ (base ** np.arange(rows.shape[1] - 1, -1, -1, dtype=np.int64))


def raising(rows, base, i, total):
    """b+_i on the phonon configurations: matrix elements sqrt(m + 1)."""
    ok = np.flatnonzero(rows.sum(axis=1) < total)
    up = rows[ok].copy()
    up[:, i] += 1
    to = np.searchsorted(key(rows, base), key(up, base))
    return sparse.csr_matrix((np.sqrt(up[:, i]), (to, ok)), shape=(len(rows),) * 2)


def one_spin(n, k, bonds):
    """Configurations of k fermions on n sites and their hopping matrix, by moving one creation operator to its place."""
    conf = [c for c in itertools.combinations(range(n), k)]
    at = {c: a for a, c in enumerate(conf)}
    T = np.zeros((len(conf),) * 2)
    for c, a in at.items():
        for i, j, s in bonds:
            for p, q in ((i, j), (j, i)):
                if p in c and q not in c:
                    new = [q if v == p else v for v in c]                    # c+_q c_p replaces p in the product by q
                    order = np.argsort(new)
                    swaps = sum(order[u] > order[v] for u in range(k) for v in range(u + 1, k))
                    T[at[tuple(sorted(new))], a] -= s * (-1) ** swaps
    occ = np.array([[int(i in c) for i in range(n)] for c in conf])
    return occ, sparse.csr_matrix(T)


def matrix(inst, total=None):
    """(configurations as the verifier's rows, H). total: the largest total number of phonons."""
    p, n, bonds = B.params(inst), inst["n_sites"], B.bonds(inst)
    if inst["model"] == "BoseHubbard":
        nb = p["n_b"]
        rows = compositions(n, nb, exact=True)
        k = key(rows, nb + 1)
        H = sparse.diags(0.5 * p["U"] * (rows * (rows - 1)).sum(axis=1).astype(float)).tocsr()
        for i, j, s in bonds:
            ok = np.flatnonzero(rows[:, i] > 0)
            new = rows[ok].copy()
            new[:, i] -= 1
            new[:, j] += 1
            M = sparse.csr_matrix((-s * np.sqrt(rows[ok, i] * new[:, j]), (np.searchsorted(k, key(new, nb + 1)), ok)),
                                  shape=H.shape)
            H = H + M + M.T
        return rows, H
    dn, Tdn = one_spin(n, p["n_dn"], bonds)
    if p["n_up"] is None:
        el, T, occ, docc = dn, Tdn, dn, np.zeros(len(dn))
    else:
        up, Tup = one_spin(n, p["n_up"], bonds)
        el = np.array([np.concatenate([d, u]) for d in dn for u in up])
        T = sparse.kron(Tdn, sparse.identity(len(up))) + sparse.kron(sparse.identity(len(dn)), Tup)
        occ = el[:, :n] + el[:, n:]
        docc = (el[:, :n] * el[:, n:]).sum(axis=1)
    ph = compositions(n, total)
    one = sparse.identity(len(ph))
    H = sparse.kron(T + sparse.diags(p["U"] * docc.astype(float)), one)
    H = H + sparse.kron(sparse.identity(len(el)), sparse.diags(p["w"] * ph.sum(axis=1).astype(float)))
    for i in range(n):
        R = raising(ph, total + 2, i, total)
        H = H + p["g"] * sparse.kron(sparse.diags(occ[:, i].astype(float)), R + R.T)
    rows = np.concatenate([np.repeat(el, len(ph), axis=0), np.tile(ph, (len(el), 1))], axis=1)
    return rows, H.tocsr()


def ground(inst, total=None):
    rows, H = matrix(inst, total)
    if len(rows) < 400:
        e, v = np.linalg.eigh(H.toarray())
    else:
        e, v = eigsh(H, k=1, which="SA", tol=1e-13, v0=np.random.default_rng(1).standard_normal(len(rows)))
    return rows, H, float(e[0]), v[:, 0]


def save(path, rows, psi):
    """The state of tests/data/occupation_table.py: psi on the listed configurations and zero on all others."""
    base = int(rows.max()) + 1
    assert base ** rows.shape[1] < 2 ** 62 or math.prod(rows.max(axis=0).tolist()) < 2 ** 62
    width = rows.max(axis=0) + 1
    scale = np.concatenate([np.cumprod(width[::-1])[::-1][1:], [1]]).astype(np.int64)
    k = rows @ scale
    order = np.argsort(k)
    np.savez(path, keys=k[order], psi=psi[order], width=width.astype(np.int64), scale=scale)
