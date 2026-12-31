"""Exact energy of a matrix product state for hydrogen in a Gaussian basis (`op_verify.py mps-score`, MPS_FORMAT.md).

The Hamiltonian (chem.py) couples every four orbitals, so its matrix product operator has a bond dimension of order
n_orbitals^2 and is never written down here. The chain of orbitals is cut in the middle, and the sum

    H = E_nuc + sum_{pq, s} h_pq c+_ps c_qs + 1/2 sum_{pqrs, s t} (pq|rs) c+_ps c+_rt c_st c_qs

is taken by how many of the operators act left of the cut:

    4 | 0   the energy H_L of the left half on its own, built up site by site;
    3 | 1   sum_{a right} c+_as R_as + h.c. with R_as = sum_{q} h_aq c_qs + sum_{qrs left, t} (aq|rs) c+_rt c_st c_qs;
    2 | 2   products of the pairs c c and c+ c of both halves with the integrals between them;
    1 | 3 and 0 | 4   the same two with the halves exchanged.

`Half` holds the reduced matrices <a'| O |a> of these operators between the bond states of one half: the unit
operator, c_is, the pairs c_is c_jt and c+_is c_jt, R_as and H_L. The right half is the left half of the mirrored
chain: reversing the order of all modes (which also exchanges up and down within a site) multiplies a configuration
of N electrons by (-1)^(N (N - 1) / 2), and H is symmetric in the two spins.

Cost: 5 L^2 pairs per bond with L sites on its left, each multiplied by the site tensors: about 10 n^3 / 3 products of
bond-dimension matrices, i.e. of order n^3 chi^3 before the quantum numbers reduce it, and n^2 chi^2 numbers. The
state must carry definite (N_up, N_dn) on every bond, as every DMRG code with conserved particle numbers writes it;
`charges` reads them off the zeros of the tensors. That also proves the sector: nothing outside it can be stored.
No energy, integral or operator of the submitter enters.
"""

from __future__ import annotations

import time

import numpy as np

# local basis [empty, up, down, up+down], |up+down> = c+_up c+_dn |0>, matrices O[out, in]
CU = np.zeros((4, 4))
CU[0, 1] = CU[2, 3] = 1.0
CD = np.zeros((4, 4))
CD[0, 2] = 1.0
CD[1, 3] = -1.0
C = (CU, CD)
ID = np.eye(4)
NN = CU.T @ CU + CD.T @ CD
DQ = ((-1, 0), (0, -1))                              # charge of c_up, c_dn
SITE_Q = ((0, 0), (1, 0), (0, 1), (1, 1))


def _add(q, r):
    return (q[0] + r[0], q[1] + r[1])


def _neg(q):
    return (-q[0], -q[1])


# ------------------------------------------------------------------ quantum numbers

def charges(tensors: list, target: tuple) -> list:
    """(N_up, N_dn) to the left of every bond state, from the zeros of the tensors; one int array (chi, 2) per bond.
    Raises ValueError if a bond state mixes charges or the state's total differs from `target`. States that nothing
    reaches get the charge (-1, -1) and drop out."""
    out = [np.zeros((1, 2), dtype=np.int64)]
    sq = np.array(SITE_Q)
    for k, A in enumerate(tensors):
        ql, cr = out[-1], A.shape[2]
        lo = np.full((cr, 2), 1 << 30, dtype=np.int64)
        hi = np.full((cr, 2), -1, dtype=np.int64)
        for s in range(4):
            nz = (A[:, s, :] != 0) & (ql[:, :1] >= 0)
            for c in range(2):
                v = (ql[:, c] + sq[s, c])[:, None]
                lo[:, c] = np.minimum(lo[:, c], np.where(nz, v, 1 << 30).min(axis=0))
                hi[:, c] = np.maximum(hi[:, c], np.where(nz, v, -1).max(axis=0))
        reached = hi[:, 0] >= 0
        if np.any(lo[reached] != hi[reached]):
            b = int(np.nonzero(reached & np.any(lo != hi, axis=1))[0][0])
            raise ValueError(f"state {b} of the bond right of tensor {k} mixes particle numbers "
                             f"{tuple(lo[b].tolist())} and {tuple(hi[b].tolist())}: every bond state needs definite (N_up, N_dn), "
                             "with exact zeros elsewhere (DMRG with both particle numbers conserved writes this)")
        q = np.where(reached[:, None], hi, -1)
        out.append(q)
    end = tuple(int(v) for v in out[-1][0])
    if end != tuple(target):
        raise ValueError(f"the state has (N_up, N_dn) = {end}, the instance needs {tuple(target)}")
    return out


def blocks(tensors: list, qs: list) -> list:
    """Per site a dict {(ql, s): block} of the tensors, bond states grouped by charge."""
    out = []
    for k, A in enumerate(tensors):
        gl, gr = _groups(qs[k]), _groups(qs[k + 1])
        d = {}
        for ql, il in gl.items():
            for s in range(4):
                ir = gr.get(_add(ql, SITE_Q[s]))
                if ir is not None:
                    b = A[np.ix_(il, [s], ir)][:, 0, :]
                    if np.any(b):
                        d[ql, s] = np.ascontiguousarray(b)
        out.append(d)
    return out


def _groups(q: np.ndarray) -> dict:
    g = {}
    for i, (u, d) in enumerate(q.tolist()):
        if u >= 0:
            g.setdefault((u, d), []).append(i)
    return {k: np.array(v) for k, v in g.items()}


def mirrored(tensors: list) -> list:
    """The same state read from the right end, with up and down exchanged (module docstring)."""
    return [A.transpose(2, 1, 0)[:, [0, 2, 1, 3], :] for A in reversed(tensors)]


# ------------------------------------------------------------------ batches of operators on one half

class Ops:
    """n operators of one charge dq between the bond states: {ket charge q: array (n, D(q + dq), D(q))}."""
    __slots__ = ("n", "dq", "b")

    def __init__(self, n, dq, b=None):
        self.n, self.dq, self.b = n, dq, {} if b is None else b

    def dag(self):
        return Ops(self.n, _neg(self.dq), {_add(q, self.dq): x.conj().transpose(0, 2, 1) for q, x in self.b.items()})

    def mix(self, coef):
        """coef (m, n) times the n operators: m operators."""
        coef = np.asarray(coef)
        return Ops(coef.shape[0], self.dq,
                   {q: (coef @ x.reshape(self.n, -1)).reshape((coef.shape[0],) + x.shape[1:]) for q, x in self.b.items()}
                   if self.n else {})

    def parity(self):
        """O F, F = (-1)^N of the half (acting on the ket first)."""
        return Ops(self.n, self.dq, {q: (-x if sum(q) % 2 else x) for q, x in self.b.items()})

    def __neg__(self):
        return Ops(self.n, self.dq, {q: -x for q, x in self.b.items()})

    def iadd(self, o):
        if o.n != self.n or o.dq != self.dq:
            raise ValueError("operator batches do not match")
        for q, x in o.b.items():
            self.b[q] = self.b[q] + x if q in self.b else x
        return self


def cat(parts: list) -> Ops:
    """The batches one after the other (missing blocks are zero)."""
    n, dq = sum(p.n for p in parts), parts[0].dq
    out = {}
    for p in parts:
        if p.dq != dq:
            raise ValueError("operator batches do not match")
        for q, x in p.b.items():
            out.setdefault(q, x.shape[1:])
    b = {q: np.zeros((n,) + sh, dtype=np.result_type(*[p.b[q] for p in parts if q in p.b])) for q, sh in out.items()}
    a = 0
    for p in parts:
        for q, x in p.b.items():
            b[q][a:a + p.n] = x
        a += p.n
    return Ops(n, dq, b)


def grow(X: Ops, T: dict, o: np.ndarray) -> Ops:
    """X (on the half) times the site operator o[out, in]: the reduced matrices one site further. An odd o acts after
    the string of the half: pass X.parity()."""
    nz = [(int(a), int(b), float(o[a, b])) for a, b in zip(*np.nonzero(o))]
    a, b, _ = nz[0]
    do = _add(SITE_Q[a], _neg(SITE_Q[b]))
    out = Ops(X.n, _add(X.dq, do))
    for q, x in X.b.items():
        n, dl, dr = x.shape
        for t, s, v in nz:
            K, B = T.get((q, s)), T.get((_add(q, X.dq), t))
            if K is None or B is None:
                continue
            y = (x.reshape(n * dl, dr) @ K).reshape(n, dl, K.shape[1])
            y = np.matmul(B.conj().T, y) if n < 4 else np.tensordot(B.conj(), y, axes=(0, 1)).transpose(1, 0, 2)
            q2 = _add(q, SITE_Q[s])
            y = v * y if v != 1.0 else y
            if q2 in out.b:
                out.b[q2] += y
            else:
                out.b[q2] = np.ascontiguousarray(y)
    return out


# ------------------------------------------------------------------ one half

class Half:
    """The operators of the module docstring on the first L sites. h (n, n), g = (pq|rs) (n, n, n, n) in chain order.
    Pairs: cc[s, s] = c_is c_js for i < j; cc[0, 1] = c_iu c_jd for all i, j; cd[s, s] = c+_is c_js for i <= j (the rest
    are their adjoints); cd[0, 1] = c+_iu c_jd for all i, j."""

    def __init__(self, h, g, dtype=np.float64):
        self.h, self.g, self.n, self.L = h, g, h.shape[0], 0
        one = {(0, 0): np.ones((1, 1, 1), dtype=dtype)}
        zero = {(0, 0): np.zeros((1, 1, 1), dtype=dtype)}
        self.I, self.H = Ops(1, (0, 0), one), Ops(1, (0, 0), zero)
        self.c = [Ops(0, DQ[s]) for s in range(2)]
        self.R = [Ops(self.n, DQ[s]) for s in range(2)]                  # one per site a >= L
        self.cc = {(s, t): Ops(0, _add(DQ[s], DQ[t])) for s, t in ((0, 0), (1, 1), (0, 1))}
        self.cd = {(s, t): Ops(0, _add(_neg(DQ[s]), DQ[t])) for s, t in ((0, 0), (1, 1), (0, 1))}
        # (i, j) of the pairs, in the order they are stored
        self.lt = np.zeros((0, 2), dtype=int)                            # i < j
        self.le = np.zeros((0, 2), dtype=int)                            # i <= j
        self.al = np.zeros((0, 2), dtype=int)                            # all

    # sums over pairs with a coefficient array M (m, L, L); index order as named
    def sum_cc(self, M, s, t) -> Ops:
        """sum_ij M[:, i, j] c_is c_jt."""
        if s == t:
            i, j = self.lt.T
            return self.cc[s, s].mix(M[:, i, j] - M[:, j, i])
        i, j = self.al.T
        if (s, t) == (0, 1):
            return self.cc[0, 1].mix(M[:, i, j])
        return self.cc[0, 1].mix(-M[:, j, i])                            # c_id c_ju = - c_ju c_id

    def sum_cd(self, M, s, t) -> Ops:
        """sum_ij M[:, i, j] c+_is c_jt."""
        if s == t:
            i, j = self.le.T
            a = self.cd[s, s].mix(M[:, i, j])
            return a.iadd(self.cd[s, s].mix(np.where(i == j, 0.0, M[:, j, i])).dag())
        i, j = self.al.T
        if (s, t) == (0, 1):
            return self.cd[0, 1].mix(M[:, i, j])
        return self.cd[0, 1].mix(M[:, j, i]).dag()                       # c+_id c_ju = (c+_ju c_id)^+

    def step(self, T: dict):
        """Absorb site k = L with the tensor blocks T."""
        k, L, h, g = self.L, self.L, self.h, self.g
        rest = np.arange(k + 1, self.n)
        cdag = [C[s].T for s in range(2)]
        I, c = self.I, self.c
        IF = I.parity()
        cF = [x.parity() for x in c]
        cp = [x.dag() for x in c]                                        # c+_i on the half
        cpF = [x.parity() for x in cp]

        # --- H of the half
        H = grow(self.H, T, ID)
        H.iadd(grow(I, T, h[k, k] * NN + g[k, k, k, k] * (cdag[0] @ C[0] @ cdag[1] @ C[1])))
        for s in range(2):
            t = 1 - s
            # three on the half, one on the site: c+_ks R_ks + h.c. = -(R_ks F) x c+_ks + h.c.
            x = grow(-self.R[s].mix(np.eye(self.n)[k:k + 1]).parity(), T, cdag[s])
            # one on the half, three on the site: c+_as (ak|kk) n_kt c_ks + h.c.
            if L:
                x.iadd(grow(cpF[s].mix(g[None, :L, k, k, k]), T, cdag[t] @ C[t] @ C[s]))
            H.iadd(x).iadd(x.dag())
        if L:
            # two and two: both annihilated on the half, 1/2 sum (kq|ks) c+_ks c+_kt c_st c_qs + h.c., s != t: twice the
            # term with s = up, t = down
            x = grow(self.sum_cc(g[None, k, :L, k, :L].transpose(0, 2, 1), 1, 0), T, cdag[0] @ cdag[1])
            H.iadd(x).iadd(x.dag())
            M = g[None, :L, :L, k, k]
            K = -g[None, :L, k, k, :L]
            for s in range(2):
                H.iadd(grow(self.sum_cd(M, s, s), T, NN))
                for t in range(2):                                       # -(pk|ks) c+_ps c_st c+_kt c_ks
                    H.iadd(grow(self.sum_cd(K, s, t), T, cdag[t] @ C[s]))

        # --- R_a for the sites a > k
        R = []
        for s in range(2):
            t = 1 - s
            if not len(rest):
                R.append(Ops(self.n, DQ[s]))
                continue
            r = grow(self.R[s].mix(np.eye(self.n)[rest]), T, ID)
            r.iadd(grow(IF.mix(h[rest, k][:, None]), T, C[s]))
            r.iadd(grow(IF.mix(g[rest, k, k, k][:, None]), T, cdag[t] @ C[t] @ C[s]))
            if L:
                r.iadd(grow(c[s].mix(g[rest, :L, k, k]), T, NN))                      # c_qs n_k
                r.iadd(grow(cp[t].mix(g[rest, k, :L, k]), T, C[t] @ C[s]))            # c+_rt c_kt c_ks
                for u in range(2):
                    r.iadd(grow(-c[u].mix(g[rest, k, k, :L]), T, cdag[u] @ C[s]))     # -c_su c+_ku c_ks
                E = self.sum_cd(g[rest, k][:, :L, :L], 0, 0).iadd(self.sum_cd(g[rest, k][:, :L, :L], 1, 1))
                r.iadd(grow(E.parity(), T, C[s]))                                     # E_rs c_ks
                for u in range(2):
                    # -c+_ru c_qs c_ku (aq|rk) and c_su c_qs c+_ku (aq|ks)
                    r.iadd(grow(-self.sum_cd(g[rest, :L, :L, k].transpose(0, 2, 1), u, s).parity(), T, C[u]))
                    r.iadd(grow(self.sum_cc(g[rest, :L, k, :L].transpose(0, 2, 1), u, s).parity(), T, cdag[u]))
            full = Ops(self.n, DQ[s])
            sel = np.zeros((self.n, len(rest)))
            sel[rest, np.arange(len(rest))] = 1.0
            R.append(full.iadd(r.mix(sel)))
        self.R, self.H = R, H

        # --- pairs and single operators
        cc, cd = {}, {}
        for s in range(2):
            cc[s, s] = cat([grow(self.cc[s, s], T, ID), grow(cF[s], T, C[s])])
            cd[s, s] = cat([grow(self.cd[s, s], T, ID), grow(cpF[s], T, C[s]), grow(I, T, cdag[s] @ C[s])])
        # all pairs (i, j): the old ones, (i, k), (k, j), (k, k)
        cc[0, 1] = cat([grow(self.cc[0, 1], T, ID), grow(cF[0], T, C[1]), grow(-cF[1], T, C[0]), grow(I, T, C[0] @ C[1])])
        cd[0, 1] = cat([grow(self.cd[0, 1], T, ID), grow(cpF[0], T, C[1]), grow(-cF[1], T, cdag[0]),
                        grow(I, T, cdag[0] @ C[1])])
        old = np.arange(L)
        ik = np.stack([old, np.full(L, k)], 1)
        kk = np.array([[k, k]])
        self.lt = np.concatenate([self.lt, ik])
        self.le = np.concatenate([self.le, ik, kk])
        self.al = np.concatenate([self.al, ik, ik[:, ::-1], kk])
        self.cc, self.cd = cc, cd
        self.c = [cat([grow(c[s], T, ID), grow(IF, T, C[s])]) for s in range(2)]
        self.I = grow(I, T, ID)
        self.L += 1

    def nbytes(self) -> int:
        return sum(x.nbytes for o in [self.I, self.H, *self.c, *self.R, *self.cc.values(), *self.cd.values()]
                   for x in o.b.values())


# ------------------------------------------------------------------ the whole chain

def _join(X: Ops, Y: Ops, total: tuple, sign) -> complex:
    """sum_n <X_n (left half) x Y_n (right half, mirrored)>. The bond states of the two halves are the same ones: bond
    charge q on the left is total - q on the right, with up and down exchanged. sign(N) corrects Y's matrix elements
    from the mirrored to the chain's own mode order, N = electrons of the right ket."""
    e = 0.0
    for q, x in X.b.items():
        r = (total[1] - q[1], total[0] - q[0])
        y = Y.b.get(r)
        if y is not None:
            e = e + sign(sum(r)) * np.sum(x * y)
    return e


def energy(tensors: list, h: np.ndarray, g: np.ndarray, e_nuc: float, target: tuple, cut: int | None = None,
           log=None) -> dict:
    """<psi|H|psi> / <psi|psi> of an MPS in the electron basis of MPS_FORMAT.md, orbitals in chain order."""
    t0 = time.perf_counter()
    n = len(tensors)
    if h.shape != (n, n) or g.shape != (n,) * 4:
        raise ValueError(f"integrals of {h.shape[0]} orbitals for a chain of {n}")
    qs = charges(tensors, target)
    cut = n // 2 if cut is None else int(cut)
    dtype = np.result_type(*tensors)
    # scale the tensors so that no reduced matrix overflows; the ratio does not change
    T = blocks([A / max(float(np.max(np.abs(A))), 1e-300) for A in tensors], qs)
    halves, peak = [], 0
    rev = np.arange(n)[::-1]
    for side in range(2):
        if side == 0:
            H, sites, hh, gg = None, [T[k] for k in range(cut)], h, g
        else:
            # the mirrored tensors: block (ql, s) of site k becomes (total - qr, up and down exchanged)
            swap = (0, 2, 1, 3)
            sites = []
            for k in range(n - 1, cut - 1, -1):
                d = {}
                for (ql, s), b in T[k].items():
                    qr = _add(ql, SITE_Q[s])
                    d[(target[1] - qr[1], target[0] - qr[0]), swap[s]] = np.ascontiguousarray(b.T)
                sites.append(d)
            hh, gg = h[np.ix_(rev, rev)].copy(), g[::-1, ::-1, ::-1, ::-1]
            hh[:n - cut, n - cut:] = hh[n - cut:, :n - cut] = 0.0         # the left half's R_a carries the hops across
        H = Half(hh, gg, dtype)
        for i, t in enumerate(sites):
            H.step(t)
            s = max(float(np.max(np.abs(x))) for x in H.I.b.values()) if H.I.b else 0.0
            if not (s > 0 and np.isfinite(s)):
                raise FloatingPointError("the state is zero or not finite")
            for o in [H.I, H.H, *H.c, *H.R, *H.cc.values(), *H.cd.values()]:
                for x in o.b.values():
                    x /= s
            peak = max(peak, H.nbytes())
            if log and (i % 8 == 7 or i == len(sites) - 1):
                log(f"[mps] {'left' if side == 0 else 'right'} half: site {i + 1}/{len(sites)}, "
                    f"{H.nbytes() / 1e9:.2f} GB, {time.perf_counter() - t0:.1f} s")
        halves.append(H)
    A, B = halves
    tot = tuple(target)
    plus = lambda N: 1.0                                                  # noqa: E731
    odd = lambda N: -1.0 if (N - 1) % 2 else 1.0                          # noqa: E731  N -> N - 1
    odd_dag = lambda N: -1.0 if N % 2 else 1.0                            # noqa: E731  N -> N + 1
    minus = lambda N: -1.0                                                # noqa: E731  N -> N -+ 2
    J = lambda X, Y, f: _join(X, Y, tot, f)                           # noqa: E731
    norm = J(A.I, B.I, plus)
    parts = {"4|0": J(A.H, B.I, plus), "0|4": J(A.I, B.H, plus)}
    # 3|1: c+_as R_as + h.c. = -(R_as F) x c+_as + h.c., a on the right; site a of the chain is n - 1 - a in B
    nl, nr = cut, n - cut
    ra = n - 1 - np.arange(nr)                                            # chain site of B's site
    e = 0.0
    for s in range(2):
        X = A.R[s].mix(np.eye(n)[ra]).parity()
        e = e - J(X, B.c[1 - s].dag(), odd_dag)                           # B's spins are exchanged
    parts["3|1"] = 2.0 * np.real(e)
    # 1|3: c+_as R_as + h.c. with a on the left, R on the right: (c+_as F) x R_as
    e = 0.0
    la = n - 1 - np.arange(nl)                                            # B's label of the left sites
    for s in range(2):
        e = e + J(A.c[s].dag().parity(), B.R[1 - s].mix(np.eye(n)[la]), odd)
    parts["1|3"] = 2.0 * np.real(e)
    # 2|2: contract the integrals with the left pairs, then join
    e = 0.0
    G = g[np.ix_(np.arange(nl), ra, np.arange(nl), ra)]                   # (q p | s r): left q, s; right p, r (B's labels)
    # 1/2 sum (pq|rs) c+_ps c+_rt c_st c_qs, p r right: c_st c_qs on the left, c+_p c+_r on the right.
    # c+_ps c+_rt = (c_rt c_ps)^+
    for s in range(2):
        for t in range(2):
            S, U = 1 - s, 1 - t                                           # B's spins
            # the right pairs stored: c_rU c_pS
            if S == U:
                i, j = B.lt.T                                             # r = i, p = j with i < j; (r, p) -> (p, r) antisymmetric
                M = G[:, j, :, i] - G[:, i, :, j]
                Y = B.cc[S, S]
            elif (U, S) == (0, 1):
                i, j = B.al.T
                M, Y = G[:, j, :, i], B.cc[0, 1]
            else:
                i, j = B.al.T                                             # c_rd c_pu = -c_pu c_rd: stored (p, r) = (i, j)
                M, Y = -G[:, i, :, j], B.cc[0, 1]
            if Y.n:
                X = A.sum_cc(M.transpose(0, 2, 1), t, s)                 # M[pair, q, s] (numpy puts split indices first)
                e = e + 0.5 * J(X, Y.dag(), minus)
    parts["2|2 cc"] = 2.0 * np.real(e)
    e = 0.0
    D = g[np.ix_(np.arange(nl), np.arange(nl), ra, ra)]                   # (pq|rs), pq left, rs right
    i, j = B.le.T
    w = np.where(i == j, 0.5, 1.0)                                        # c+_j c_i = (c+_i c_j)^+: twice the real part
    for s in range(2):
        X = A.sum_cd((D[:, :, i, j] * w).transpose(2, 0, 1), 0, 0).iadd(A.sum_cd((D[:, :, i, j] * w).transpose(2, 0, 1), 1, 1))
        e = e + 2.0 * np.real(J(X, B.cd[s, s], plus))
    parts["2|2 J"] = e
    e = 0.0
    K = g[np.ix_(np.arange(nl), ra, ra, np.arange(nl))]                   # (pq|rs): p, s left; q, r right
    # -sum (pq|rs) (c+_ps c_st)_L (c+_rt c_qs)_R
    for s in range(2):                                                    # t = s
        X = A.sum_cd((K[:, j, i, :] * w[None, :, None]).transpose(1, 0, 2), s, s)      # r = i, q = j
        X2 = A.sum_cd((K[:, i, j, :] * w[None, :, None]).transpose(1, 0, 2), s, s)     # r = j, q = i: the adjoint
        Y = B.cd[1 - s, 1 - s]
        e = e - J(X, Y, plus) - J(X2, Y.dag(), plus)
    i, j = B.al.T
    # s = up, t = down: (c+_pu c_sd)_L (c+_rd c_qu)_R, B's spins exchanged: c+_r0 c_q1 = cd[0, 1]; s = down, t = up is its
    # adjoint
    X = A.sum_cd(K[:, j, i, :].transpose(1, 0, 2), 0, 1)
    e = np.real(e) - 2.0 * np.real(J(X, B.cd[0, 1], plus))
    parts["2|2 K"] = e
    tot_e = sum(parts.values())
    ratio = tot_e / norm
    return {"value": float(np.real(ratio)) + float(e_nuc), "imag": float(np.imag(ratio)), "wall_s": time.perf_counter() - t0,
            "peak_gb": peak / 1e9, "parts": {k: float(np.real(v / norm)) for k, v in parts.items()},
            "sector_dims": max(len(v) for q in qs for v in _groups(q).values()), "cut": cut}


def cost(qs: list, cut: int | None = None) -> dict:
    """Floating-point operations (1e12) and memory (GB, real numbers) of `energy`: the multiplications of the operators
    of `Half` by the site tensors, and the reduced matrices of both halves on their widest bonds."""
    n = len(qs) - 1
    cut = n // 2 if cut is None else cut
    dims = [{q: len(v) for q, v in _groups(x).items()} for x in qs]
    flop, held = 0.0, 0.0
    for side in range(2):
        widest = 0.0
        for L in range(cut if side == 0 else n - cut):
            ops = 4 * L * L + 6 * L + 2 * n + 2                            # pairs, single operators, R_a, I, H
            a, b = (dims[L], dims[L + 1]) if side == 0 else (dims[n - L], dims[n - L - 1])
            for q, dl in a.items():
                for s in SITE_Q:
                    dr = b.get(_add(q, s) if side == 0 else _add(q, _neg(s)), 0)
                    flop += 2.0 * ops * (dl * dl * dr + dl * dr * dr)
            widest = max(widest, (4 * (L + 1) ** 2 + 2 * n) * float(sum(d * d for d in b.values())) * 8)
        held += widest
    return {"tflop_energy": flop / 1e12, "gb_energy": (1.5 * held + 2 * 8.0 * n ** 4) / 1e9, "chi_max": max(len(q) for q in qs),
            "sector_max": max(max(d.values()) for d in dims),
            "scaling": "flop ~ 5 n^3 chi^3 / 3 before the charges; memory ~ n^2 chi^2 / 2 + 2 n^4"}


# ------------------------------------------------------------------ amplitudes and perfect samples by charge

def _tails(T: list) -> list:
    """Reduced norms <right part> of every bond: {q: (D, D)}, rescaled per bond."""
    n = len(T)
    out = [None] * (n + 1)
    out[n] = None
    for k in range(n - 1, -1, -1):
        e = {}
        for (q, s), b in T[k].items():
            r = np.eye(b.shape[1]) if k == n - 1 else out[k + 1].get(_add(q, SITE_Q[s]))
            if r is None:
                continue
            y = b @ r @ b.conj().T
            e[q] = e[q] + y if q in e else y
        m = max(float(np.max(np.abs(x))) for x in e.values())
        out[k] = {q: x / m for q, x in e.items()}
    return out


def _advance(v: np.ndarray, qk: np.ndarray, s: np.ndarray, Tk: dict, width: int) -> tuple:
    """Rows v (their first D(q) entries) times the block of (q, s) of each row."""
    new = np.zeros((len(v), width), dtype=np.result_type(v, *Tk.values()))
    q2 = qk + np.array(SITE_Q)[s]
    key = (qk[:, 0] * 1000 + qk[:, 1]) * 4 + s
    order = np.argsort(key, kind="stable")
    cuts = np.nonzero(np.diff(key[order]))[0] + 1
    for g in np.split(order, cuts):
        if len(g):
            b = Tk.get((tuple(int(a) for a in qk[g[0]]), int(s[g[0]])))
            if b is not None:
                new[g, :b.shape[1]] = v[g, :b.shape[0]] @ b
    return new, q2


def amplitudes(T: list, idx: np.ndarray) -> np.ndarray:
    """psi for configurations idx (n_configs, n) of local indices in chain order, T from `blocks`."""
    v = np.ones((len(idx), 1))
    q = np.zeros((len(idx), 2), dtype=np.int64)
    for k, Tk in enumerate(T):
        v, q = _advance(v, q, idx[:, k], Tk, max(b.shape[1] for b in Tk.values()))
    return v[:, 0]


def perfect_samples(T: list, m: int, rng) -> np.ndarray:
    """m independent configurations from |psi|^2."""
    tails = _tails(T)
    n = len(T)
    idx = np.zeros((m, n), dtype=np.int64)
    v, q = np.ones((m, 1)), np.zeros((m, 2), dtype=np.int64)
    for k in range(n):
        width = max(b.shape[1] for b in T[k].values())
        p, cand = np.zeros((m, 4)), []
        for s in range(4):
            w, q2 = _advance(v, q, np.full(m, s), T[k], width)
            for c in np.unique(q2, axis=0):
                g = np.nonzero(np.all(q2 == c, axis=1))[0]
                r = np.eye(1) if k == n - 1 else tails[k + 1].get(tuple(int(a) for a in c))
                if r is not None:
                    x = w[g][:, :r.shape[0]]
                    p[g, s] = np.real(np.sum((x @ r) * x.conj(), axis=1))
            cand.append((w, q2))
        p = np.maximum(p, 0.0)
        cum = np.cumsum(p / p.sum(1, keepdims=True), axis=1)
        s = np.minimum((rng.random(m)[:, None] > cum).sum(1), 3)
        # never a state of zero weight through rounding of the last cumulative sum
        s = np.where(p[np.arange(m), s] > 0, s, np.argmax(p, axis=1))
        idx[:, k] = s
        v = np.stack([c[0] for c in cand], 1)[np.arange(m), s]
        q = q + np.array(SITE_Q)[s]
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)
    return idx


MAX_CHECK_AMPLITUDES = 2.0e7   # connected configurations of all samples of the cross-check
MIN_CHECK_SAMPLES = 32
MAX_CHECK_ORBITALS = 80        # NetKet's operator holds several copies of the n^4 integrals


def sampling_check(inst: dict, T: list, order: np.ndarray, e_exact: float, n_samples: int, seed: int, log=None) -> dict:
    """mps.sampling_check for hydrogen: perfect samples, local energies with NetKet's molecular operator
    (chem.operator_from_integrals) and amplitudes in NetKet's basis. Fewer samples when each has many connected configurations."""
    import math
    from . import chem_large, hamiltonians as Hm
    from .mps import NetKetMap, _sample_moments
    t0 = time.perf_counter()
    system = Hm.build(inst)
    conn = chem_large.n_connected(system.n_sites, system.meta["n_dn"], system.meta["n_up"])
    n_samples = int(min(n_samples, MAX_CHECK_AMPLITUDES // conn))
    idx = perfect_samples(T, n_samples, np.random.default_rng(seed))
    nmap = NetKetMap(system, order, "electron")
    x = nmap.to_netket(idx, dtype=np.int8)
    e_loc = np.empty(n_samples, dtype=complex)
    psi0 = amplitudes(T, idx) * nmap.to_chain(x)[1]
    for a in range(n_samples):
        xp, mels = system.hamiltonian.get_conn_padded(x[a:a + 1])
        xp, mels = np.asarray(xp)[0], np.asarray(mels)[0]
        keep = mels != 0
        i1, s1 = nmap.to_chain(xp[keep])
        e_loc[a] = np.sum(mels[keep] * amplitudes(T, i1) * s1) / psi0[a]
    if not np.all(np.isfinite(e_loc)):
        raise FloatingPointError("nonfinite local energies in MPS sampling check")
    im_mean, im_sd = _sample_moments(np.imag(e_loc))     # as in mps.sampling_check: only the mean has to vanish
    mean, sd = _sample_moments(np.real(e_loc))
    se = sd / math.sqrt(n_samples)
    z = (mean - e_exact) / se if se > 1e-10 * max(1.0, abs(e_exact)) else 0.0 if abs(mean - e_exact) < 1e-8 else math.inf
    if log:
        log(f"[mps] sampling check: {n_samples} perfect samples, mean {mean:.8f} +- {se:.2g} vs exact {e_exact:.8f} (z {z:+.2f})")
    return {"n_samples": n_samples, "seed": seed, "mean_total": mean, "stderr_total": se,
            "sample_variance_total": sd ** 2, "z": z, "imag_mean": im_mean, "imag_stderr": im_sd / math.sqrt(n_samples),
            "imag_max": float(np.max(np.abs(np.imag(e_loc)))),
            "connected_per_sample": int(conn), "wall_s": time.perf_counter() - t0}


# ------------------------------------------------------------------ the scorecard's middle part

def score(inst: dict, mps, card: dict, gate, lim: dict, n_samples: int, seed: int, log=print) -> float | None:
    """The gates `size`, `real`, `sector`, `second cut` and `sampling` of one MPS file; returns the energy (total, with
    the nuclear repulsion) or None. mps.evaluate does the format, the stated energy and the scorecard around it."""
    import math
    from . import chem, chem_large
    p = chem.params(inst)
    target = (p["n_up"], p["n_dn"])
    if mps.orbitals is not None:
        inst = chem.attach_orbitals(inst, mps.orbitals)
    card["orbitals"] = {"n": mps.n_sites, "basis_functions": int(chem.molecule(inst).nao),
                        "kind": "Loewdin" if mps.orbitals is None else "the file's own"}
    tensors = mps.tensors()
    try:
        qs = charges(tensors, target)
    except ValueError as exc:
        gate("sector", "fail", str(exc))
        return None
    card["sector_deviation"] = 0.0
    gate("sector", "pass", f"every bond state has definite particle numbers and the total is {target}")
    c = cost(qs)
    c2 = cost(qs, mps.n_sites // 3)
    card["cost"] = dict(c, tflop_second_cut=c2["tflop_energy"])
    log(f"[mps] {inst['instance_id']}: {mps.n_sites} orbitals of {card['orbitals']['basis_functions']} basis functions; "
        f"chi_max {mps.chi_max} (largest charge sector {c['sector_max']}); <H> needs {c['tflop_energy']:.3g} Tflop, "
        f"{c['gb_energy']:.3g} GB")
    if c["gb_energy"] > lim["max_gb"] or c["tflop_energy"] > lim["max_tflop"]:
        gate("size", "fail", f"<H> needs {c['gb_energy']:.3g} GB and {c['tflop_energy']:.3g} Tflop; "
             f"limits {lim['max_gb']} GB, {lim['max_tflop']} Tflop (raise them with --max-gb / --max-tflop)")
        return None
    gate("size", "pass", f"{c['gb_energy']:.3g} GB, {c['tflop_energy']:.3g} Tflop")
    t0 = time.perf_counter()
    try:
        ints = chem.integrals(inst)
    except ValueError as exc:
        gate("integrals", "fail", str(exc))
        return None
    card["integral_checks"] = ints["integral_checks"]
    card["integrals_wall_s"] = time.perf_counter() - t0
    o = mps.order
    h, g = ints["h"][np.ix_(o, o)], ints["eri"][np.ix_(o, o, o, o)]
    e_nuc = ints["e_nuc"]
    del ints
    r = energy(tensors, h, g, e_nuc, target, log=log)
    E = r["value"]
    card.update({"contraction_wall_s": r["wall_s"], "peak_gb": r["peak_gb"], "parts": r["parts"], "cut": r["cut"]})
    gate("real", "pass" if abs(r["imag"]) <= 1e-10 * max(1.0, abs(E)) else "fail",
         f"Im <H>/<psi|psi> = {r['imag']:.2e}")
    if not math.isfinite(E):
        gate("finite", "fail", "the energy is not finite")
        return None
    if c2["gb_energy"] <= lim["max_gb"] and c2["tflop_energy"] <= lim["max_tflop"]:
        r2 = energy(tensors, h, g, e_nuc, target, cut=mps.n_sites // 3, log=log)
        card["second_cut"] = dict(cut=r2["cut"], energy_total=r2["value"])
        d = abs(r2["value"] - E)
        gate("second cut", "pass" if d <= 1e-9 * max(1.0, abs(E)) else "fail",
             f"the chain cut after {r2['cut']} orbitals instead of {r['cut']}, which moves terms between all parts of the "
             f"sum, gives {r2['value']:.12f}, difference {d:.1e}")
    else:
        gate("second cut", "warn", f"skipped: needs {c2['gb_energy']:.3g} GB, {c2['tflop_energy']:.3g} Tflop")
    del h, g
    T = blocks([A / max(float(np.max(np.abs(A))), 1e-300) for A in tensors], qs)
    conn = chem_large.n_connected(mps.n_sites, target[1], target[0])
    if n_samples <= 0:
        gate("sampling", "warn", "skipped (n_samples = 0)")
    elif mps.n_sites > MAX_CHECK_ORBITALS or MAX_CHECK_AMPLITUDES / conn < MIN_CHECK_SAMPLES:
        gate("sampling", "warn", f"skipped: {mps.n_sites} orbitals, {conn} connected configurations per sample")
    else:
        try:
            s = sampling_check(inst, T, o, E, n_samples, seed, log=log)
            card["sampling"] = s
            im_limit = max(1e-10 * max(1.0, abs(E)), 4.0 * s["imag_stderr"])
            ok = (abs(s["z"]) <= 4.0 and abs(s["imag_mean"]) <= im_limit
                  and math.isfinite(s["imag_stderr"]) and math.isfinite(s["stderr_total"]))
            gate("sampling", "pass" if ok else "fail",
                 f"{s['n_samples']} perfect samples, NetKet local energies: {s['mean_total']:.8f} +- "
                 f"{s['stderr_total']:.2g} vs exact {E:.8f}, z {s['z']:+.2f} (limit 4.0), "
                 f"imaginary mean {s['imag_mean']:+.2g} (limit {im_limit:.2g})")
        except FloatingPointError as exc:
            gate("sampling", "fail", str(exc))
        except ImportError as exc:
            gate("sampling", "warn", f"skipped: {exc}")
    return E
