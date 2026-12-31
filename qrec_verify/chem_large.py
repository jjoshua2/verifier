"""Hydrogen chains and sheets in large Gaussian bases (v1.10): more than chem.MAX_ORBITALS (128) orbitals.

The Hamiltonian is chem.py's (QMBL RULES.md 13.1-13.2 projected onto the basis, Loewdin orbitals of pyscf's atomic
orbitals, NetKet's configuration layout: the n down orbitals first, then the n up orbitals). Above 128 orbitals the
verifier does not store the n^4 two-electron integrals; it stores them factorised,

    (pq|rs) = sum_g L^g_pq L^g_rs          (pivoted Cholesky decomposition of the AO integrals, `cholesky_ao`,
                                             CD_TOL applies before transformation to the Loewdin orbitals)

with n_chol about 5 to 10 n vectors, and computes local energies with them:

- `det_local_energy`: a JAX kernel for Slater-determinant states (one determinant per spin, orbital matrices
  Phi_up (n, N_up) and Phi_dn (n, N_dn) in the Loewdin orbitals). With Theta = Phi (Phi[occ])^-1 (the mixed Green's
  function G_(o_k, p) = Theta_pk = <x| c+_o_k c_p |psi> / <x|psi>) and Wick's theorem for the mixed estimator,

      E_loc = E_nuc + sum_s sum_k (h Theta_s)_(o_k, k)
              + 1/2 sum_g [ (sum_s tr Y^g_s)^2 - sum_s tr(Y^g_s Y^g_s) ],      Y^g_s = L^g[occ_s, :] Theta_s,

  exact for a determinant; O(n_chol N^2 n) per sample.
- `det_energy`: the variational energy of a determinant from its density matrices (no sampling, sigma 0).
- `connected`: every configuration connected to x with its matrix element, from h and the Cholesky vectors (the
  generic estimator for any state, used by the gates; O(N^2 n^2) configurations per sample).

States: chem_sampled.py scores any state with random excitations. Without them the verifier scores determinant states (`--state det:FILE.npz`, arrays phi_up and phi_dn
in the Loewdin orbitals); a general state would need its amplitude on every connected configuration (about 10^6 per
sample for H10 in cc-pVTZ), which the verifier does not attempt.

Gates (tests/test_physics.py nk_chem_large): the Cholesky integrals reproduce pyscf's dense integrals up to 128
orbitals; the determinant kernel equals NetKet's generic estimator with the dense operator (chem.py) on the
verifier's own samples up to 128 orbitals, and `connected` equals NetKet's get_conn; above 128, pyscf's RHF energy is
reproduced by `det_energy` (sigma 0) and by Monte Carlo of the kernel, and <H> of a random CI vector in an active
space equals pyscf's `fci.direct_spin1` contraction with pyscf's own integrals.

Size: the Cholesky vectors take about 8 n^2 n_chol bytes. A score requires the full Loewdin transform to satisfy
chem.FRAME_NORM, then checks transformed integrals against independent direct AO contractions.
"""

from __future__ import annotations

import json
import math

import numpy as np

CD_TOL = 1e-10               # largest remaining diagonal (mu nu|mu nu) of the residual, hartree
KERNEL_GB = 1.0              # work space of one batch of the determinant kernel, which takes at least one configuration
MAX_GB = 64.0                # peak memory of the Cholesky vectors (AO and Loewdin copies, packed)


def estimate_gb(n: int, ratio: float = 13.0) -> float:
    """Peak memory of the Cholesky vectors: about ratio x n vectors (12.4 n for H10 cc-pVTZ, 13.2 n for cc-pVQZ) of
    n (n + 1) / 2 packed pairs, held twice (AO and Loewdin, or Loewdin and the kernel's copy)."""
    return 2 * 8.0 * ratio * n * n * (n + 1) / 2 / 1e9


def _diag_ao(mol, pair, ao_loc) -> np.ndarray:
    """(mu nu|mu nu) for mu >= nu, shell pair by shell pair."""
    D = np.empty(int(pair.max()) + 1)
    for i in range(mol.nbas):
        for j in range(i + 1):
            blk = mol.intor("int2e_sph", shls_slice=(i, i + 1, j, j + 1, i, i + 1, j, j + 1))
            for a in range(blk.shape[0]):
                for b in range(blk.shape[1]):
                    mu, nu = ao_loc[i] + a, ao_loc[j] + b
                    if mu >= nu:
                        D[pair[mu, nu]] = blk[a, b, a, b]
    return D


def cholesky_ao(mol, tol: float = CD_TOL, span: float = 1e-2, max_batch: int = 256, log=None) -> np.ndarray:
    """Pivoted Cholesky decomposition of pyscf's AO two-electron integrals as the matrix V over pairs mu >= nu:
    returns L (n_chol, n_pair) with |V - L^T L| below tol on the diagonal (hence everywhere, by Cauchy-Schwarz).

    Blocked (the two-step scheme of Aquilante et al.): each round takes the candidate pivots whose residual diagonal
    exceeds span x its maximum (at most max_batch), computes their columns from pyscf's integrals (shell pair by
    shell pair, mol.intor('int2e_sph', shls_slice=...)), removes the existing vectors' part with one matrix product
    and runs the pivoted Cholesky within the candidates."""
    if not (math.isfinite(tol) and tol > 0 and 0 <= span < 1 and type(max_batch) is int and max_batch >= 1):
        raise ValueError("expected positive finite CD tolerance, 0 <= span < 1, and positive batch size")
    n = int(mol.nao)
    ao_loc = mol.ao_loc_nr()
    shell_of = np.repeat(np.arange(mol.nbas), np.diff(ao_loc))
    iu = np.tril_indices(n)
    npair = len(iu[0])
    pair = np.full((n, n), -1, dtype=np.int64)
    pair[iu] = np.arange(npair)
    pair = np.maximum(pair, pair.T)
    D = _diag_ao(mol, pair, ao_loc)
    max_rank = int(MAX_GB * 1e9 // (16 * npair))   # packed AO and transformed copies
    cap = min(max(64, 4 * n), max_rank)
    L = np.empty((cap, npair))
    k = 0
    while True:
        dmax = float(D.max())
        if not np.isfinite(dmax):
            raise ValueError("non-finite Cholesky residual")
        if dmax <= tol:
            break
        thr = max(span * dmax, tol)
        cand = np.argsort(-D)[:max_batch]
        cand = cand[D[cand] > thr]
        # columns of the candidates, by shell pair
        V = np.empty((npair, len(cand)))
        groups: dict = {}
        for c, pp in enumerate(cand):
            mu, nu = iu[0][pp], iu[1][pp]
            si, sj = shell_of[mu], shell_of[nu]
            if si < sj:
                si, sj, mu, nu = sj, si, nu, mu
            groups.setdefault((si, sj), []).append((c, mu - ao_loc[si], nu - ao_loc[sj]))
        for (si, sj), items in groups.items():
            blk = mol.intor("int2e_sph", aosym="s2ij", shls_slice=(0, mol.nbas, 0, mol.nbas, si, si + 1, sj, sj + 1))
            for c, a, b in items:
                V[:, c] = blk[:, a, b]
        if k:
            V -= L[:k].T @ L[:k, cand]
        # Allocate once. Repacking all preceding vectors at every pivot
        # would copy a quadratic number of full pair rows per round.
        W = np.empty((len(cand), npair))
        added = 0
        Dc = D[cand].copy()
        while True:
            q = int(np.argmax(Dc))
            if Dc[q] <= thr:
                break
            col = V[:, q]
            if added:
                col = col - W[:added].T @ W[:added, cand[q]]
            if not col[cand[q]] > 0:
                raise ValueError("non-positive Cholesky pivot at requested tolerance")
            v = col / math.sqrt(col[cand[q]])
            W[added] = v
            added += 1
            D -= v * v
            D[cand[q]] = 0.0
            Dc = D[cand].copy()
            if added == len(cand):
                break
        if not added:
            raise ValueError("Cholesky decomposition made no progress")
        if k + added > max_rank:
            raise ValueError(f"Cholesky rank exceeds the {MAX_GB:g} GB limit for packed vectors")
        if k + added > cap:
            cap = min(max(2 * cap, k + added), max_rank)
            L2 = np.empty((cap, npair))
            L2[:k] = L[:k]
            L = L2
        L[k:k + added] = W[:added]
        k += added
        del V, W
        if log:
            log(f"[cholesky] {k} vectors, residual {D.max():.2e}")
    return L[:k].copy()


def to_orbitals(Lp: np.ndarray, X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """AO Cholesky vectors (n_chol, n_pair over mu >= nu) -> the same in the orbitals X (columns), packed again over
    p >= q: L'_pq = sum X_mu,p L_mu,nu X_nu,q."""
    n = X.shape[0]
    m = X.shape[1]
    iu = np.tril_indices(m)
    out = np.empty((Lp.shape[0], len(iu[0])))
    for i in range(0, Lp.shape[0], chunk):
        Lf = unpack(Lp[i:i + chunk], n)
        Lo = np.einsum("mp,kmn,nq->kpq", X, Lf, X, optimize=True)
        out[i:i + chunk] = Lo[:, iu[0], iu[1]]
    return out


def unpack(Lp: np.ndarray, n: int) -> np.ndarray:
    """(n_chol, n_pair) over mu >= nu -> (n_chol, n, n) symmetric."""
    iu = np.tril_indices(n)
    L = np.zeros((Lp.shape[0], n, n))
    L[:, iu[0], iu[1]] = Lp
    L[:, iu[1], iu[0]] = Lp
    return L


# ------------------------------------------------------------------ the factorised Hamiltonian

def pair_index(n: int) -> np.ndarray:
    """(n, n) index of the packed pair (p, q) (p >= q or q >= p)."""
    iu = np.tril_indices(n)
    pair = np.full((n, n), -1, dtype=np.int64)
    pair[iu] = np.arange(len(iu[0]))
    return np.maximum(pair, pair.T)


_CACHE: dict = {}


def factorised(inst: dict, log=None, tol: float = CD_TOL) -> dict:
    """E_nuc, h (n, n) and the Cholesky vectors Lp (n_chol, n_pair) in the Loewdin orbitals of chem.py (kept for
    the last instance, so a score builds them once)."""
    from . import chem
    if inst.get(chem.FRAME_KEY) is not None:
        raise ValueError("a determinant state (det:) is written in the Loewdin orbitals; it takes no --orbitals")
    key = (inst.get("model"), inst.get("lattice"), int(inst["n_sites"]), json.dumps(inst["params"], sort_keys=True), tol)
    if key in _CACHE:
        return _CACHE[key]
    _CACHE.clear()
    _CACHE[key] = _factorised(inst, log, tol)
    return _CACHE[key]


def preflight(inst: dict):
    """Check storage and overlap conditioning before constructing any two-electron integrals."""
    from . import chem
    mol = chem.molecule(inst)
    n = int(mol.nao)
    if estimate_gb(n) > MAX_GB:
        raise ValueError(f"{inst['instance_id']}: {n} orbitals; the Cholesky vectors would take about "
                         f"{estimate_gb(n):.0f} GB, above the verifier's bound of {MAX_GB:.0f} GB (chem_large.MAX_GB)")
    return mol, chem.loewdin(mol.intor("int1e_ovlp"), scoring=True)


def cd_tolerance(norm: float, tol: float = CD_TOL) -> float:
    """Scoring and import use the same limit on the AO residual."""
    return min(tol, 1e-13) if norm > 40 else tol


def _factorised(inst: dict, log, tol: float) -> dict:
    from . import chem
    mol, X = preflight(inst)
    n = int(mol.nao)
    # AO residuals can be amplified by four coefficient factors. Use
    # tighter pivots on sensitive bases and still check the transformed L.
    tol = cd_tolerance(np.linalg.norm(X, 2), tol)
    h = X.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ X
    h = 0.5 * (h + h.T)
    Lao = cholesky_ao(mol, tol=tol, log=log)
    Lp = to_orbitals(Lao, X)
    del Lao
    checks = chem.integral_checks(mol, X, h, Lp=Lp)
    checks.update(cd_tol=tol, cd_rank=int(Lp.shape[0]))
    return {"e_nuc": float(mol.energy_nuc()), "h": h, "Lp": Lp, "n_orb": n, "n_chol": int(Lp.shape[0]), "X": X,
            "mol": mol, "ao_labels": mol.ao_labels(), "cd_tol": tol, "integral_checks": checks}


def dense_eri(Lp: np.ndarray, n: int) -> np.ndarray:
    """(pq|rs) from the Cholesky vectors (gates only: n^4 numbers)."""
    L = unpack(Lp, n)
    return np.einsum("kpq,krs->pqrs", L, L)


def _occupied(phi: np.ndarray, n: int) -> np.ndarray:
    """Orthonormal basis for the occupied space. Empty spin sectors are valid."""
    phi = np.asarray(phi)
    if (phi.ndim != 2 or phi.shape[0] != n or phi.shape[1] > n or phi.dtype.kind not in "fiu"
            or not np.isfinite(phi).all()):
        raise ValueError(f"expected finite real determinant orbitals with shape ({n}, N), N <= {n}")
    q, r = np.linalg.qr(phi.astype(np.float64, copy=False), mode="reduced")
    if r.size and np.linalg.matrix_rank(r) != r.shape[0]:
        raise ValueError("rank-deficient determinant orbitals")
    return q


def det_energy(ints: dict, phi_dn: np.ndarray, phi_up: np.ndarray) -> float:
    """Variational energy using thin QR of each occupied space.

    P = QQ^T, so tr(LP) = tr(Q^T L Q) and tr(LPLP) = tr((Q^T L Q)^2).
    Work with the small projected matrices instead of forming LP.
    """
    n = ints["n_orb"]
    spins = [q for q in (_occupied(phi_dn, n), _occupied(phi_up, n)) if q.shape[1]]
    e = ints["e_nuc"] + sum(float(np.trace(q.T @ ints["h"] @ q)) for q in spins)
    vectors = ints["Lp"]
    for i in range(0, len(vectors), 32):
        L = unpack(vectors[i:i + 32], n)
        traces = np.zeros(len(L))
        exchange = 0.0
        for q in spins:
            y = q.T @ (L @ q)
            traces += np.trace(y, axis1=1, axis2=2)
            exchange += float(np.einsum("gij,gji->", y, y))
        e += 0.5 * (traces @ traces - exchange)
    return float(e)


class DeterminantKernel:
    """Marker for the verifier's analytic Slater kernel, constructed by the det: loader."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, variables, x):
        return self.fn(x)


def det_local_energy_fn(ints: dict, phi_dn, phi_up, n_dn: int, n_up: int):
    """JAX: configurations x (batch, 2n) (NetKet's layout, down orbitals first) -> E_loc of the determinant
    psi(x) = det Phi_dn[occ_dn] det Phi_up[occ_up] (module docstring)."""
    import jax
    import jax.numpy as jnp
    n = ints["n_orb"]
    h = jnp.asarray(ints["h"])
    Lp = jnp.asarray(ints["Lp"])
    pidx = jnp.asarray(pair_index(n))
    e_nuc = ints["e_nuc"]
    phis = (jnp.asarray(phi_dn), jnp.asarray(phi_up))
    counts = (n_dn, n_up)

    # Budget gathered rows, projections and scratch. Split even one sample
    # across vector tiles if the whole K x N x n gather would not fit.
    vectors = max(1, int(KERNEL_GB * 1e9 / (3 * 8 * max(1, n_dn + n_up) * n)))
    K = Lp.shape[0]
    batch = max(1, vectors // max(1, K))

    def one(x):
        spins, e1 = [], 0.0
        for s in range(2):
            if counts[s] == 0:
                continue
            occ = jnp.nonzero(x[s * n:(s + 1) * n] > 0.5, size=counts[s])[0]
            A = phis[s][occ]
            theta = jnp.linalg.solve(A.T, phis[s].T).T
            e1 = e1 + jnp.trace(h[occ] @ theta)
            spins.append((pidx[occ], theta))

        def contribution(rows):
            tr, exch = 0.0, 0.0
            for idx, theta in spins:
                Locc = Lp[:, idx] if rows is None else Lp[rows[:, None, None], idx[None, :, :]]
                Y = jnp.einsum("gkp,pl->gkl", Locc, theta)
                tr = tr + jnp.trace(Y, axis1=1, axis2=2)
                exch = exch + jnp.einsum("gkl,glk->", Y, Y)
            return jnp.sum(tr ** 2) - exch

        e = e_nuc + e1
        if vectors >= K:
            return e + 0.5 * contribution(None)

        def add_tile(i, total):
            return total + contribution(i * vectors + jnp.arange(vectors))

        total = jax.lax.fori_loop(0, K // vectors, add_tile, jnp.zeros((), dtype=Lp.dtype))
        if K % vectors:
            total += contribution(jnp.arange(K - K % vectors, K))
        return e + 0.5 * total

    def many(x):
        return jax.vmap(one)(x) if x.shape[0] <= batch else jax.lax.map(one, x, batch_size=batch)
    return many


def connected(x: np.ndarray, h: np.ndarray, Lp: np.ndarray, e_nuc: float = 0.0):
    """Every configuration connected to x (2n occupations, NetKet's layout: down orbitals 0..n-1, up n..2n-1) by
    H = e_nuc + sum h_pq c+_p c_q + 1/2 sum (pq|rs) c+_p c+_r c_s c_q (spin summed), with its matrix element: the
    verifier's own Slater-Condon rules from h and the Cholesky vectors (independent of NetKet). Fermion sign of
    c+_a c_i: (-1)^(occupied modes strictly between i and a) in the 2n-mode order. Returns (xs, mels)."""
    n = h.shape[0]
    pair = pair_index(n)
    x = np.asarray(x, dtype=np.int8)
    occ = [np.flatnonzero(x[s * n:(s + 1) * n]) for s in range(2)]
    vir = [np.flatnonzero(x[s * n:(s + 1) * n] == 0) for s in range(2)]
    allocc = [(s, i) for s in range(2) for i in occ[s]]
    nc = n_connected(n, len(occ[0]), len(occ[1]))
    xs = np.broadcast_to(x, (nc, 2 * n)).copy()
    mels = np.empty(nc)
    before = np.r_[0, np.cumsum(x)]

    def between(a, i):
        return before[np.maximum(a, i)] - before[np.minimum(a, i) + 1]

    def eri(p, q, r, u):
        return float(np.dot(Lp[:, pair[p, q]], Lp[:, pair[r, u]]))

    e = e_nuc + sum(h[i, i] for s, i in allocc)
    for s, i in allocc:
        for t, j in allocc:
            e += 0.5 * eri(i, i, j, j) - (0.5 * eri(i, j, j, i) if s == t else 0.0)
    mels[0] = e
    row = 1
    for s, i in allocc:
        for a in vir[s]:
            m = h[a, i] + sum(eri(a, i, j, j) for t, j in allocc) - sum(eri(a, j, j, i) for j in occ[s])
            source, target = s * n + i, s * n + a
            xs[row, source], xs[row, target] = 0, 1
            mels[row] = -m if between(target, source) % 2 else m
            row += 1

    # All double excitations of each occupied pair in one product of
    # packed columns. Equal-spin exchange transposes the virtual pair.
    for s in range(2):
        for t in range(s, 2):
            if s == t:
                u, v = np.triu_indices(len(vir[s]), 1)
            else:
                u, v = np.indices((len(vir[s]), len(vir[t]))).reshape(2, -1)
            if not len(u):
                continue
            a, b = s * n + vir[s][u], t * n + vir[t][v]
            for i in occ[s]:
                for j in occ[t]:
                    if s == t and j <= i:
                        continue
                    V = Lp[:, pair[vir[s], i]].T @ Lp[:, pair[vir[t], j]]
                    vals = V[u, v] - V[v, u] if s == t else V[u, v]
                    src, other = s * n + i, t * n + j
                    # Apply other -> b first. Each changed occupation
                    # inside the next hop flips the fermion parity.
                    lo, hi = np.minimum(a, src), np.maximum(a, src)
                    parity = between(b, other) + between(a, src)
                    parity += (lo < b) & (b < hi)
                    parity += (lo < other) & (other < hi)
                    rows = np.arange(row, row + len(a))
                    xs[rows, src], xs[rows, other] = 0, 0
                    xs[rows, a], xs[rows, b] = 1, 1
                    mels[rows] = np.where(parity % 2, -vals, vals)
                    row += len(a)
    if row != nc:
        raise RuntimeError("inconsistent number of Slater-Condon connections")
    return xs, mels


class FactorisedHamiltonian:
    """The Hamiltonian of a large-basis instance for the verifier's own estimators (not a NetKet operator):
    hilbert, the factorised integrals, `local_energy_det` (the determinant kernel) and `diagonal` (H_xx)."""
    factorised = True

    def __init__(self, hilbert, ints: dict):
        self.hilbert = hilbert
        self.ints = ints

    def __repr__(self):
        return (f"FactorisedHamiltonian(n_orb={self.ints['n_orb']}, n_chol={self.ints['n_chol']}, "
                f"cd_tol={self.ints['cd_tol']})")

    def diagonal(self, x: np.ndarray) -> float:
        """H_xx by the Slater-Condon rule (det_energy of the configuration's unit-vector determinant)."""
        n = self.ints["n_orb"]
        x = np.asarray(x)
        eye = np.eye(n)
        return det_energy(self.ints, eye[:, np.nonzero(x[:n])[0]], eye[:, np.nonzero(x[n:])[0]])

    def get_conn_padded(self, x):
        raise TypeError("a factorised Hamiltonian (more than chem.MAX_ORBITALS orbitals) has no NetKet get_conn; "
                        "it scores determinant states with the verifier's kernel (chem_large.det_local_energy_fn)")


def det_model(phi_dn: np.ndarray, phi_up: np.ndarray):
    """A determinant state as a flax module without parameters: log psi(x) = log det Phi_dn[occ_dn] + log det
    Phi_up[occ_up], NetKet's layout (down orbitals first), occupied orbitals in increasing order."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    n = phi_dn.shape[0]
    pd, pu = jnp.asarray(phi_dn), jnp.asarray(phi_up)
    nd, nu = phi_dn.shape[1], phi_up.shape[1]

    def one(x):
        out = jnp.zeros((), jnp.complex128)
        for P, k, lo in ((pd, nd, 0), (pu, nu, n)):
            if k:
                occ = jnp.nonzero(x[lo:lo + n] > 0.5, size=k)[0]
                s, la = jnp.linalg.slogdet(P[occ])
                out = out + la + jnp.log(s.astype(jnp.complex128))
        return out

    class Determinant(nn.Module):
        @nn.compact
        def __call__(self, x):
            lead = x.shape[:-1]
            return jax.vmap(one)(x.reshape(-1, x.shape[-1])).reshape(lead)

    return Determinant()


def load_det_state(path: str, inst: dict) -> dict:
    """A determinant state file (.npz: phi_dn (n, N_dn), phi_up (n, N_up), real, in the instance's Loewdin
    orbitals)."""
    with np.load(path, allow_pickle=False) as z:
        pd, pu = z["phi_dn"], z["phi_up"]
    from . import chem
    n = chem.n_orbitals(inst)
    _occupied(pd, n)
    _occupied(pu, n)
    return {"phi_dn": pd.astype(float), "phi_up": pu.astype(float)}


MAX_CHECK_CONN = 1_000_000   # connected configurations per sample for the kernel check above chem.MAX_ORBITALS


def n_connected(n: int, nd: int, nu: int) -> int:
    v = [n - nd, n - nu]
    o = [nd, nu]
    singles = o[0] * v[0] + o[1] * v[1]
    same = sum(math.comb(o[s], 2) * math.comb(v[s], 2) for s in range(2))
    return 1 + singles + same + o[0] * v[0] * o[1] * v[1]


def factorised_connections(inst: dict) -> int | None:
    """Connections per sample on the full factorised route, None for a dense or non-Gaussian operator."""
    from . import chem
    if not chem.is_chem(inst) or (n := chem.n_orbitals(inst)) <= chem.MAX_ORBITALS:
        return None
    p = chem.params(inst)
    return n_connected(n, p["n_dn"], p["n_up"])


def skip_reason(nc: int) -> str:
    return f"{nc} connected configurations per sample (> {MAX_CHECK_CONN})"


def kernel_check(system, model, variables, kernel, x, rtol: float, ek=None, batch=None) -> dict:
    """The kernel against the generic estimator sum_x' H_xx' psi(x') / psi(x) with `connected` (the verifier's own
    Slater-Condon rules) on the first sample, when it has at most MAX_CHECK_CONN connected configurations;
    otherwise reported as skipped (the kernel is gated against NetKet's operator up to 128 orbitals in the tests)."""
    import jax.numpy as jnp
    ints = system.hamiltonian.ints
    n = ints["n_orb"]
    nd, nu = system.meta["n_dn"], system.meta["n_up"]
    nc = n_connected(n, nd, nu)
    if nc > MAX_CHECK_CONN:
        return {"n": 0, "max_abs_diff": float("nan"), "max_rel": float("nan"), "rtol": rtol,
                "pass": isinstance(kernel, DeterminantKernel), "skipped": skip_reason(nc)}
    x = np.asarray(x)[:1]
    ek = np.asarray(kernel(variables, x)) if ek is None else np.asarray(ek)[:1]
    eg = []
    for xx in x:
        ys, ms = connected(xx, ints["h"], ints["Lp"], ints["e_nuc"])
        # The diagonal is first. Keep the connections packed as int8 and
        # cast only the current batch to the actual sampler dtype.
        def logpsi(part):
            return model.apply(variables, jnp.asarray(part, dtype=x.dtype))

        if batch is not None:
            lp = batch.map(logpsi, ys)
        else:
            lp = np.concatenate([np.asarray(logpsi(ys[i:i + 64])) for i in range(0, len(ys), 64)])
        if lp.shape != (len(ys),):
            raise ValueError("expected one log amplitude per connected configuration")
        live = ms != 0
        eg.append(np.sum(ms[live] * np.exp(lp[live] - lp[0])))
    eg = np.asarray(eg)
    d = np.abs(ek - eg)
    return {"n": int(len(x)), "max_abs_diff": float(d.max()), "max_rel": float((d / np.maximum(1.0, np.abs(eg))).max()),
            "rtol": rtol, "pass": bool(eg.shape == ek.shape == (1,) and np.isfinite(eg).all() and np.isfinite(ek).all()
                                          and np.all(d <= rtol * np.maximum(1.0, np.abs(eg)))),
            "estimator": "chem_large.connected"}
