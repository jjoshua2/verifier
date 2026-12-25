"""Checker `lattice-cluster`: an Anderson bound from finite clusters, in exact integer arithmetic.

The proof it checks. Let K_p be Hermitian operators on small open clusters, w_p > 0 rational weights and e the ways
cluster p is laid on the instance's lattice (injective maps of its sites). If

    sum_p w_p sum_e K_p(e) = H + r N        as operators (N the particle number; r = 0 for spins), and
    K_p - c_p >= 0                          on every state of the cluster,

then every state with N particles has <H> >= sum_p w_p (number of e) c_p - r N. The certificate holds K_p, c_p, w_p,
the maps, and optionally symmetries of K_p that split its matrix; `check` verifies the two conditions:

1. Identity. H is built here from the instance and the verifier's own bond lists (`hamiltonians.spin_lattice`,
   `hamiltonians.square_bonds`), as a table {(term, sites): rational}. The left side is summed into the same kind of
   table, over the explicit maps. The two must be equal entry by entry. No lattice symmetry or translation argument is
   used, so a wrong lattice, boundary or coupling cannot pass. Equal tables are equal operators whatever relations
   hold between the terms.
2. Positivity. K_p conserves the particle number of each spin and is a spin scalar (every term below is), so each of
   its eigenvalues appears at the smallest |S^z|: one S^z = 0 or 1/2 sector per particle number is enough, and all
   particle numbers of the cluster are checked. The matrix, multiplied by the common denominator, is integer. It is
   split by the cluster's stated symmetries, commuting involutions checked on the matrix itself, and the split is
   checked to be complete. `positivity.positive_definite` proves each block.

Terms (i < j sites of a cluster; every one Hermitian and a spin scalar):
    spins     ss  s_i . s_j with Pauli matrices (QMBL's storage units)
    fermions  hop   -sum_s (c+_is c_js + h.c.)          docc  n_i,up n_i,dn          n   n_i,up + n_i,dn
              nn    n_i n_j                              ss    4 S_i . S_j
              pair  P+_i P_j + h.c.,  P_i = c_i,dn c_i,up
Fermion maps may carry a sign +-1 per site, c_i -> sign c_i, a unitary change of the cluster's basis, which is how a
cluster crosses an antiperiodic seam. Even operators of disjoint site sets need no further ordering convention: a map
sends the cluster's canonical anticommutation relations to the lattice's.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from fractions import Fraction

import numpy as np
from scipy.sparse import coo_matrix

from .. import hamiltonians as Hm
from .. import instance as I
from .certificate import Rejected, digest, is_int, keys, rational
from .positivity import MAX_DIM, positive_definite

TERMS = {"spin": {"ss": 2}, "fermion": {"hop": 2, "nn": 2, "ss": 2, "pair": 2, "docc": 1, "n": 1}}
PARAMS = {"Heisenberg": set(), "J1J2": {"J2"}, "ShastrySutherland": {"J", "Jd"},
          "Hubbard": {"Nf", "U", "t1", "t2", "V1", "V2"}}
MAX_SITES = {"spin": 18, "fermion": 9}      # sectors of at most 48620 and 15876 states
MAX_CLUSTERS, MAX_MAPS, MAX_SYMMETRIES = 32, 100_000, 6
SPIN_UNITS = "total energy, H = sum J s_i.s_j in Pauli matrices (4 times S.S), J1 = 1"
HUBBARD_UNITS = "total energy, H = -t1 sum hop + U sum n_up n_dn + V1, V2 terms, no chemical potential"


def _bad(reason: str, code: str = "invalid_witness"):
    raise Rejected(code, reason)


# ---- the instance ----------------------------------------------------------------------------------------------------

def supports(inst: dict) -> bool:
    return inst["model"] in PARAMS


def describe(inst: dict) -> tuple[dict, str]:
    """(sector, units) of the problem block."""
    if inst["model"] == "Hubbard":
        n = _particles(inst)
        return {"n_up": n, "n_dn": n}, HUBBARD_UNITS
    return {"sz": "all"}, SPIN_UNITS


def _particles(inst: dict) -> int:
    n = inst["params"].get("Nf")
    if not is_int(n) or not 0 <= n <= inst["n_sites"]:
        _bad(f"Nf = {n!r}", "unsupported_problem")
    return n


def hamiltonian(inst: dict) -> tuple[str, dict]:
    """("spin" or "fermion", {(term, sites...): coefficient}) of the instance, from the verifier's bond lists."""
    model, p = inst["model"], inst["params"]
    if model not in PARAMS or set(p) - PARAMS[model]:
        _bad(f"model {model!r} with parameters {sorted(p)} has no exact Hamiltonian here", "unsupported_problem")
    if any(k != "Nf" and not isinstance(v, (int, Fraction)) or isinstance(v, bool) for k, v in p.items()):
        _bad("a coupling is not a number", "unsupported_problem")
    H = defaultdict(Fraction)
    try:
        if model != "Hubbard":
            lat = Hm.spin_lattice(inst)
            if model == "ShastrySutherland":
                J1, J2 = Fraction(p["J"]), Fraction(p["Jd"])
            else:
                J1, J2 = Fraction(1), Fraction(p["J2"]) if model == "J1J2" else Fraction(0)
            n, terms = lat["n"], [("ss", lat["nn"], J1), ("ss", lat["nnn"], J2)]
        else:
            if Fraction(p.get("t2", 0)):
                _bad("t2: its sign convention is still to be confirmed (hamiltonians.py)", "unsupported_problem")
            lx, ly = I.lattice_dims(inst)
            nn, nnn = Hm.square_bonds(lx, ly, I.boundary_axes(inst))
            n, t1 = lx * ly, Fraction(p.get("t1", 1))
            terms = [("hop", nn, t1), ("nn", [(i, j, 1) for i, j, _ in nn], Fraction(p.get("V1", 0))),
                     ("nn", [(i, j, 1) for i, j, _ in nnn], Fraction(p.get("V2", 0)))]
            for i in range(n):
                H["docc", i] += Fraction(p["U"])
    except (KeyError, ValueError) as exc:
        _bad(f"the verifier has no lattice for this instance: {exc}", "unsupported_problem")
    if n != inst["n_sites"]:
        _bad(f"the lattice has {n} sites, the instance {inst['n_sites']}", "unsupported_problem")
    for kind, bonds, J in terms:
        for i, j, sign in bonds:
            H[(kind, min(i, j), max(i, j))] += J * sign
    return ("fermion" if model == "Hubbard" else "spin"), {k: v for k, v in H.items() if v}


def hamiltonian_sha256(inst: dict) -> str:
    kind, H = hamiltonian(inst)
    return digest([kind, inst["n_sites"], sorted([*map(str, k), str(v)] for k, v in H.items())])


def bind(inst: dict) -> dict:
    """What this proof type binds beyond the problem block: the Hamiltonian, term by term."""
    return {"hamiltonian_sha256": hamiltonian_sha256(inst)}


# ---- the cluster's matrices -------------------------------------------------------------------------------------------

def _states(n: int, k: int) -> np.ndarray:
    """All n-bit masks with k bits set, ascending."""
    return np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(n), k)), dtype=np.int64)


def _bit(m, i):
    return (m >> i) & 1


def _between(m, i, j):
    """(-1)^(occupied sites strictly between i < j)."""
    return 1 - 2 * (np.bitwise_count(m & (((1 << j) - 1) ^ ((1 << (i + 1)) - 1))).astype(np.int64) & 1)


class SpinSector:
    """The S^z = 0 (n even) or 1/2 (n odd) states of n spins."""

    def __init__(self, n: int):
        self.n, self.up = n, _states(n, (n + 1) // 2)
        self.dim, self.balanced, self.label = len(self.up), n % 2 == 0, f"{n} spins"

    def index(self, up):
        return np.searchsorted(self.up, up)

    def term(self, kind, sites):
        i, j = sites
        differ = _bit(self.up, i) != _bit(self.up, j)
        src = np.flatnonzero(differ)
        yield np.arange(self.dim), np.arange(self.dim), 1 - 2 * differ.astype(np.int64)
        yield self.index(self.up[src] ^ ((1 << i) | (1 << j))), src, np.full(len(src), 2, dtype=np.int64)

    def permute(self, perm):
        """(ind, sign): state k goes to sign[k] times state ind[k] when site i moves to perm[i]."""
        out = np.zeros_like(self.up)
        for i, j in enumerate(perm):
            out |= _bit(self.up, i) << j
        return self.index(out), np.ones(self.dim, dtype=np.int64)

    def flip(self):
        return self.index(self.up ^ ((1 << self.n) - 1)), np.ones(self.dim, dtype=np.int64)


class FermionSector:
    """n_up = ceil(N/2), n_dn = floor(N/2) electrons on n sites: a state is c+_up... c+_dn... |0>, sites ascending."""

    def __init__(self, n: int, N: int):
        self.n, self.a, self.b = n, _states(n, (N + 1) // 2), _states(n, N // 2)
        self.na, self.nb = len(self.a), len(self.b)
        self.dim, self.balanced, self.label = self.na * self.nb, N % 2 == 0, f"{N} electrons"
        self.up, self.dn = np.repeat(self.a, self.nb), np.tile(self.b, self.na)

    def index(self, up, dn):
        return np.searchsorted(self.a, up) * self.nb + np.searchsorted(self.b, dn)

    def term(self, kind, sites):
        u, d, k = self.up, self.dn, np.arange(self.dim)
        i = sites[0]
        ui, di = _bit(u, i), _bit(d, i)
        if kind == "n":
            yield k, k, ui + di
            return
        if kind == "docc":
            yield k, k, ui * di
            return
        j = sites[1]
        uj, dj, both = _bit(u, j), _bit(d, j), (1 << i) | (1 << j)
        if kind == "nn":
            yield k, k, (ui + di) * (uj + dj)
        elif kind == "hop":             # c+_i c_j on ascending order: the sign of the electrons in between
            s = np.flatnonzero(ui != uj)
            yield self.index(u[s] ^ both, d[s]), s, -_between(u[s], i, j)
            s = np.flatnonzero(di != dj)
            yield self.index(u[s], d[s] ^ both), s, -_between(d[s], i, j)
        elif kind == "ss":              # 2 (S+_i S-_j + h.c.) = -2 (c+_i,up c_j,up)(c+_j,dn c_i,dn) + h.c.
            yield k, k, (ui - di) * (uj - dj)
            s = np.flatnonzero((ui != uj) & (di != dj) & (ui != di))
            yield self.index(u[s] ^ both, d[s] ^ both), s, -2 * _between(u[s], i, j) * _between(d[s], i, j)
        elif kind == "pair":            # P+_i P_j = (c+_i,up c_j,up)(c+_i,dn c_j,dn)
            s = np.flatnonzero((ui != uj) & (di != dj) & (ui == di))
            yield self.index(u[s] ^ both, d[s] ^ both), s, _between(u[s], i, j) * _between(d[s], i, j)

    def permute(self, perm):
        def one(masks):
            out, odd = np.zeros_like(masks), np.zeros_like(masks)
            for i, j in enumerate(perm):
                out |= _bit(masks, i) << j
                for k in range(i):
                    if perm[k] > j:
                        odd ^= _bit(masks, i) & _bit(masks, k)
            return out, 1 - 2 * odd
        (up, su), (dn, sd) = one(self.up), one(self.dn)
        return self.index(up, dn), su * sd

    def flip(self):
        """Up and down exchanged; at n_up = n_dn the reordering sign is the same for every state and is left out."""
        return self.index(self.dn, self.up), np.ones(self.dim, dtype=np.int64)


def sector_matrix(sector, terms: dict, c: int):
    """sum coefficient * term - c as a sparse int64 matrix, exactly. `terms` and c are integers here."""
    if sum(4 * abs(v) for v in terms.values()) + abs(c) >= 2 ** 52:
        _bad("the cluster's coefficients need more digits than exact int64 arithmetic has", "resource_limit")
    k = np.arange(sector.dim)
    rows, cols, vals = [k], [k], [np.full(sector.dim, -c, dtype=np.int64)]
    for (kind, *sites), v in terms.items():
        for r, s, x in sector.term(kind, sites):
            rows.append(r)
            cols.append(s)
            vals.append(x * v)
    M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(sector.dim,) * 2, dtype=np.int64).tocsr()
    if (M - M.T).count_nonzero():
        raise ArithmeticError("the cluster operator's matrix is not symmetric")
    return M


def blocks(sector, M, perms):
    """The blocks V^T M V of M, V an integer basis of each joint eigenspace of the symmetries, and the split's own
    proof: every symmetry is a signed permutation matrix that squares to 1 and commutes with M; every column of V is
    an eigenvector of all of them with the block's signs; columns have disjoint supports; and the dimensions of all
    blocks add up to the sector's. Eigenspaces of different signs are orthogonal, so M is the direct sum of the blocks."""
    k = np.arange(sector.dim)
    gens = [sector.permute(p) for p in perms] + ([sector.flip()] if sector.balanced else [])
    A = M.tocoo()
    for ind, sg in gens:
        if not (np.array_equal(np.sort(ind), k) and np.array_equal(ind[ind], k) and np.all(sg * sg[ind] == 1)):
            _bad(f"{sector.label}: a stated symmetry does not square to 1")
        moved = coo_matrix((A.data * sg[A.row] * sg[A.col], (ind[A.row], ind[A.col])), shape=M.shape).tocsr()
        if (moved - M).count_nonzero():
            _bad(f"{sector.label}: a stated symmetry does not commute with the cluster operator")
    group = [(k, np.ones(sector.dim, dtype=np.int64), ())]          # every product of the generators
    for j, (ind, sg) in enumerate(gens):
        group += [(ind[i0], s0 * sg[i0], which + (j,)) for i0, s0, which in group]
    first = np.min(np.stack([g[0] for g in group]), axis=0)          # the orbit's smallest state
    reps = np.flatnonzero(first == k)
    total = 0
    for signs in itertools.product((1, -1), repeat=len(gens)):
        amp = np.zeros(sector.dim, dtype=np.int64)                   # sum over the group applied to each orbit's first
        for ind, sg, which in group:
            np.add.at(amp, ind[reps], math.prod(signs[j] for j in which) * sg[reps])
        amp = np.sign(amp)
        keep = reps[amp[reps] != 0]
        if not len(keep):
            continue
        col = np.full(sector.dim, -1, dtype=np.int64)
        col[keep] = np.arange(len(keep))
        col = col[first]
        amp[col < 0] = 0
        for (ind, sg), s in zip(gens, signs):
            if not (np.array_equal(col[ind], col) and np.array_equal(amp[ind], s * sg * amp)):
                _bad(f"{sector.label}: the stated symmetries do not commute with each other")
        total += len(keep)
        if len(keep) > MAX_DIM:
            _bad(f"{sector.label}: a block of dimension {len(keep)} (limit {MAX_DIM}); state more symmetries",
                 "resource_limit")
        on = (col[A.row] >= 0) & (col[A.col] >= 0)
        r, s = A.row[on], A.col[on]
        yield signs, coo_matrix((amp[r] * amp[s] * A.data[on], (col[r], col[s])), shape=(len(keep),) * 2,
                                dtype=np.int64).toarray()
    if total != sector.dim:
        _bad(f"{sector.label}: the stated symmetries split {sector.dim} states into {total}")


# ---- the certificate ---------------------------------------------------------------------------------------------------

def _site_list(x, n: int, bound: int, what: str) -> tuple:
    if not isinstance(x, list) or len(x) != n or not all(is_int(i) and 0 <= i < bound for i in x) or len(set(x)) != n:
        _bad(f"{what}: expected {n} different sites below {bound}", "invalid_witness")
    return tuple(x)


def read_cluster(cl: dict, k: int, kind: str, n_lattice: int) -> dict:
    what = f"clusters[{k}]"
    keys(cl, what, ("n_sites", "weight", "lower", "terms", "maps"), ("symmetries", "signs"))
    n = cl["n_sites"]
    if not is_int(n) or not 1 <= n <= MAX_SITES[kind]:
        _bad(f"{what}: n_sites {n!r}, allowed 1 to {MAX_SITES[kind]}", "resource_limit")
    weight, lower = rational(cl["weight"], f"{what}.weight"), rational(cl["lower"], f"{what}.lower")
    if weight <= 0:
        _bad(f"{what}: the weight must be positive")
    if not all(isinstance(cl[f], list) for f in ("terms", "maps")) or not isinstance(cl.get("symmetries", []), list):
        _bad(f"{what}: terms, maps and symmetries are lists", "malformed")
    if len(cl.get("symmetries", [])) > MAX_SYMMETRIES or len(cl["maps"]) > MAX_MAPS:
        _bad(f"{what}: too many symmetries or maps", "resource_limit")
    terms = {}
    for t in cl["terms"]:
        if not isinstance(t, list) or len(t) < 2 or not isinstance(t[0], str) or t[0] not in TERMS[kind] or \
                len(t) != TERMS[kind][t[0]] + 2:
            _bad(f"{what}: unknown term {str(t)[:80]} for {kind}s; known: {TERMS[kind]}")
        key = (t[0], *sorted(_site_list(t[1:-1], len(t) - 2, n, f"{what}: term {t[0]}")))
        if key in terms:
            _bad(f"{what}: term {key} is listed twice")
        terms[key] = rational(t[-1], f"{what}: term {key}")
    maps = [_site_list(m, n, n_lattice, f"{what}: map") for m in cl["maps"]]
    signs = cl.get("signs", [[1] * n] * len(maps))
    if "signs" in cl and kind == "spin":
        _bad(f"{what}: signs are for fermions")
    if not isinstance(signs, list) or len(signs) != len(maps) or \
            not all(isinstance(s, list) and len(s) == n and all(is_int(x) and x in (1, -1) for x in s) for s in signs):
        _bad(f"{what}: signs must be +-1, one per site of every map")
    perms = [_site_list(p, n, n, f"{what}: symmetry") for p in cl.get("symmetries", [])]
    return {"n": n, "weight": weight, "lower": lower, "terms": terms, "maps": maps, "signs": signs, "perms": perms}


def check_identity(H: dict, clusters: list, n_lattice: int) -> Fraction:
    """r of  sum w K = H + r N,  or a refusal that names the first term that differs."""
    total = defaultdict(Fraction)
    for cl in clusters:
        for t, v in cl["terms"].items():
            v *= cl["weight"]
            count = defaultdict(int)
            for m, eps in zip(cl["maps"], cl["signs"]):
                sites = tuple(sorted(m[i] for i in t[1:]))
                count[(t[0], *sites)] += eps[t[1]] * eps[t[2]] if t[0] == "hop" else 1
            for key, c in count.items():
                total[key] += v * c
    for key, v in H.items():
        total[key] -= v
    r = total.get(("n", 0), Fraction(0))
    for key in sorted(set(total) | {("n", i) for i in range(n_lattice) if r}):
        v = total.get(key, Fraction(0))
        if v != (r if key[0] == "n" else 0):
            _bad(f"the clusters do not add up to the instance's Hamiltonian: {key[0]} on sites {key[1:]} is off by {v}"
                 + (f", while site 0 has {r}" if key[0] == "n" else ""))
    return r


def check(inst: dict, proof: dict, claim: Fraction) -> tuple[Fraction, dict]:
    """(proved lower bound on the total energy, evidence), or Rejected. A claim above what the certificate could prove
    is refused before the long part."""
    keys(proof, "proof", ("type", "hamiltonian_sha256", "clusters"))
    kind, H = hamiltonian(inst)
    n_lattice = inst["n_sites"]
    if proof["hamiltonian_sha256"] != hamiltonian_sha256(inst):
        _bad("proof.hamiltonian_sha256 is not the hash of this instance's Hamiltonian", "problem_mismatch")
    if not isinstance(proof["clusters"], list) or not 1 <= len(proof["clusters"]) <= MAX_CLUSTERS:
        _bad(f"clusters: expected a list of 1 to {MAX_CLUSTERS}", "malformed")
    clusters = [read_cluster(cl, k, kind, n_lattice) for k, cl in enumerate(proof["clusters"])]
    if sum(len(cl["maps"]) for cl in clusters) > MAX_MAPS:
        _bad("too many maps", "resource_limit")
    r = check_identity(H, clusters, n_lattice)
    n_particles = 2 * _particles(inst) if kind == "fermion" else 0
    bound = sum((cl["weight"] * len(cl["maps"]) * cl["lower"] for cl in clusters), Fraction(0)) - r * n_particles
    if claim > bound:
        _bad(f"the claim {claim} is above {bound}, the most this certificate could prove", "claim_not_proved")

    evidence = {"hamiltonian_terms": len(H), "particle_number_multiplier": str(r), "clusters": []}
    for k, cl in enumerate(clusters):
        q = math.lcm(cl["lower"].denominator, *(v.denominator for v in cl["terms"].values()))
        terms, c = {t: int(v * q) for t, v in cl["terms"].items()}, int(cl["lower"] * q)
        sectors = [SpinSector(cl["n"])] if kind == "spin" else [FermionSector(cl["n"], N) for N in range(2 * cl["n"] + 1)]
        dims = []
        for sector in sectors:
            M = sector_matrix(sector, terms, c)
            for signs, B in blocks(sector, M, cl["perms"]):
                ok, why = positive_definite(B)
                if not ok:
                    _bad(f"clusters[{k}], {sector.label}, symmetry signs {signs}, dimension {len(B)}: "
                         f"K - {cl['lower']} is not proved positive ({why})", "not_positive")
                dims.append(len(B))
        evidence["clusters"].append({"n_sites": cl["n"], "maps": len(cl["maps"]), "lower": str(cl["lower"]),
                                     "states": sum(s.dim for s in sectors), "blocks_proved_positive": len(dims),
                                     "largest_block": max(dims)})
    return bound, evidence
