"""Exact contraction of a matrix product state by symmetry blocks (same result as `mps.contract`).

Most submitted states conserve particle numbers or S^z, so most entries of their tensors are zero. The
charges are read from the zeros of the tensors, never from a label in the file: a bond state gets the charge
q(left state) + q(local state) of its non-zero entries, and a charge that is not unique for every bond state
is given up for the whole chain. The Hamiltonian's channels get theirs from the non-zero entries of the MPO
in the same way. Every product that is left out is therefore a product with an exact zero, for any file. A
state or a Hamiltonian without a charge is contracted as one dense block. numpy only.
"""

from __future__ import annotations

import math
import time

import numpy as np

# Groups of local charges, tried in order until one holds: (rotate, [(name, charge of every local state, modulus
# or 0)]). `rotate` turns the spins to the x axis first, where the spin flip of the transverse-field Ising model
# is a charge. The state and the MPO are turned together, so the energy cannot change.
CANDIDATES = {"spin-half": [(False, [("Sz", (0, 1), 0)]), (False, [("parity", (0, 1), 2)]),
                            (True, [("flip parity", (0, 1), 2)])],
              "electron": [(False, [("N_up", (0, 1, 0, 1), 0), ("N_dn", (0, 0, 1, 1), 0)]),
                           (False, [("N", (0, 1, 1, 2), 0), ("2 Sz", (0, 1, -1, 0), 0)]),
                           (False, [("parity", (0, 1, 1, 0), 2)])]}
UNREACHED = np.iinfo(np.int64).min


def _propagate(q: np.ndarray, step: np.ndarray, nonzero: tuple, right: int, mod: int):
    """Charges of the right index from those of the left one, or None if one of them is not unique.
    nonzero: (left, local, right) indices of the non-zero entries; step: charge added by each local index."""
    left, loc, col = nonzero
    live = q[left] != UNREACHED
    value = q[left][live] + step[loc][live]
    if mod:
        value %= mod
    low, high = np.full(right, np.iinfo(np.int64).max), np.full(right, UNREACHED)
    np.minimum.at(low, col[live], value)
    np.maximum.at(high, col[live], value)
    return None if np.any((high != UNREACHED) & (low != high)) else high


def _mpo_entries(W: np.ndarray):
    """Non-zero entries of an MPO tensor as arrays (w, w', out, in, value)."""
    idx = np.nonzero(W)
    return (*idx, W[idx])


def _each(entries, W: list) -> list:
    """entries(w) of every tensor, once for tensors that are the same object."""
    done = {id(w): entries(w) for w in {id(w): w for w in W}.values()}
    return [done[id(w)] for w in W]


def _square(W: np.ndarray):
    """Entries of the MPO of O^2 at one site; channel (w1, w2) has index w1 * D + w2."""
    a, b, out, mid, v = _mpo_entries(W)
    c, e, mid2, inn, u = _mpo_entries(W)
    Dl, Dr = W.shape[:2]
    merged: dict = {}
    for i in range(len(v)):
        for j in np.nonzero(mid2 == mid[i])[0]:
            key = (int(a[i]) * Dl + int(c[j]), int(b[i]) * Dr + int(e[j]), int(out[i]), int(inn[j]))
            merged[key] = merged.get(key, 0.0) + v[i] * u[j]
    items = [(k, x) for k, x in merged.items() if x != 0]
    keys = np.array([k for k, _ in items], dtype=np.int64).reshape(-1, 4)
    return (*keys.T, np.array([x for _, x in items]))


def _combine(keys: np.ndarray, values: np.ndarray):
    """Add up entries with the same (w, w', out, in); exact zeros drop out."""
    keys, where = np.unique(keys, axis=0, return_inverse=True)
    total = np.zeros(len(keys), dtype=values.dtype)
    np.add.at(total, where.reshape(-1), values)
    live = total != 0
    return keys[live], total[live]


def _merge(keys: np.ndarray, values: np.ndarray, side: int, size: int, fixed: tuple = ()):
    """Parallel channels of one bond, for the entries of the tensor on one side of it (side 1: its right channels,
    side 0: its left ones). Returns (new, factor, count): the operators of old channel w are factor[w] times those of
    new channel new[w]; a channel without entries gets new[w] = -1. Channels in `fixed` stay on their own.

    Two channels merge only if they have entries at the same places with one ratio, equal to 13 digits. That is the
    rounding of the products of a few couplings, so <H^2> changes by rounding and nothing is truncated."""
    rest = [c for c in range(4) if c != side]
    order = np.lexsort([keys[:, c] for c in rest[::-1]] + [keys[:, side]])
    keys, values = keys[order], values[order]
    cuts = np.nonzero(np.diff(keys[:, side]))[0] + 1
    new, factor, seen, count = np.full(size, -1), np.ones(size, dtype=values.dtype), {}, 0
    for part in np.split(np.arange(len(keys)), cuts) if len(keys) else []:
        w = int(keys[part[0], side])
        at, v = keys[part][:, rest].tobytes(), values[part]
        found = None if w in fixed else next(
            (j for j, u in seen.get(at, []) if np.all(np.abs(v * u[0] - u * v[0]) <= 1e-13 * np.abs(u * v[0]))), None)
        if found is None:
            new[w], count = count, count + 1
            if w not in fixed:
                seen.setdefault(at, []).append((new[w], v))
        else:
            new[w] = found
            factor[w] = v[0] / next(u[0] for j, u in seen[at] if j == found)
    return new, factor, count


def compress_square(entries: list, Dl: list, Dr: list, wanted: tuple):
    """The MPO of O^2 with parallel channels merged, exactly (Hubig, McCulloch and Schollwoeck, PRB 95, 035129, 2017,
    call this deparallelisation). O_a O_b and O_b O_a on separate sites are equal up to a sign, so the D^2 channels of a
    bond fall to about D^2 / 2, and the tensors stay as sparse as they were. `wanted`: right channels of the last bond that
    are read out. Returns entries, Dl, Dr and the new indices of `wanted`."""
    sites = [(np.stack(e[:4], 1).astype(np.int64), np.asarray(e[4])) for e in entries]
    Dl, Dr, n = list(Dl), list(Dr), len(sites)
    keys, values = sites[-1]                              # the other columns of the last tensor are never read
    live = np.isin(keys[:, 1], wanted)
    index = {w: i for i, w in enumerate(wanted)}
    keys = keys[live].copy()
    keys[:, 1] = [index[int(w)] for w in keys[:, 1]]
    sites[-1], Dr[-1] = (keys, values[live]), len(wanted)
    for side in (1, 0, 1, 0):                             # from the left, from the right, and once more
        for k in range(n - 1) if side == 1 else range(n - 1, 0, -1):
            j = k + 1 if side == 1 else k - 1             # the tensor that takes over the factors
            (keys, values), (other, theirs) = sites[k], sites[j]
            new, factor, count = _merge(keys, values, side, Dr[k] if side == 1 else Dl[k])
            first = np.full(count, -1)
            for w in range(len(new) - 1, -1, -1):
                if new[w] >= 0:
                    first[new[w]] = w
            mine = first[new[keys[:, side]]] == keys[:, side]
            keys, values = keys[mine].copy(), values[mine]
            keys[:, side] = new[keys[:, side]]
            linked = new[other[:, 1 - side]] >= 0
            other, theirs = other[linked].copy(), theirs[linked]
            theirs = theirs * factor[other[:, 1 - side]]
            other[:, 1 - side] = new[other[:, 1 - side]]
            sites[k], sites[j] = (keys, values), _combine(other, theirs)
            if side == 1:
                Dr[k] = Dl[j] = count
            else:
                Dl[k] = Dr[j] = count
    return [(*keys.T, values) for keys, values in sites], Dl, Dr, tuple(range(len(wanted)))


def _on_product_state(entries: list, Dr: list, read: tuple, dims: list) -> np.ndarray:
    """<a|O|b> at the channels `read` for fixed random product states a and b: equal operators give equal numbers."""
    rng, v = np.random.default_rng(0xB10C), np.ones(1)
    for (w, w2, o, i, x), size, d in zip(entries, Dr, dims):
        local = np.outer(rng.normal(size=d), rng.normal(size=d))
        new = np.zeros(size, dtype=np.result_type(v, x))
        np.add.at(new, w2, v[w] * local[o, i] * x)
        v = new
    return v[list(read)]


class Plan:
    """Charges of all bonds of a state and of an MPO, the blocks of the state, and the cost.

    `basis` names a list of CANDIDATES or is such a list, where the charges of a name may also be given site by site.
    `tensor(k)` returns site k. It is read once if the charges of the first attempt hold; the blocks stay in
    memory, which takes no more than the non-zero part of the file. Without a charge the state is one block, or
    with need_charge nothing is prepared and `names` stays empty."""

    def __init__(self, tensor, n: int, W: list, basis, layers: int = 1, need_charge: bool = False,
                 compact: bool = True, room: float = math.inf, dense=None):
        """room: GB for reading the state: its blocks, the entries of the operator, and one tensor at a time with the indices of its
        non-zero numbers. dense(k): GB for reading tensor k. MemoryError before an allocation that would pass it."""
        self.room, self.dense = room, dense
        self.n, self.layers, self.dims = n, layers, [w.shape[2] for w in W]
        self.d = max(self.dims)
        self.Dl, self.Dr = [w.shape[0] ** layers for w in W], [w.shape[1] ** layers for w in W]
        self.names = []
        for rotate, group in (CANDIDATES[basis] if isinstance(basis, str) else basis) + ([] if need_charge else [(False, [])]):
            R = np.array([[1.0, 1.0], [1.0, -1.0]]) if rotate else None
            Wr = [np.einsum("oa,wvab,bi->wvoi", R, w, R) / 2 for w in W] if rotate else W
            self.W, self.read, self.note, self.merged = Wr, (0, 1), None, False
            if layers == 1:
                self.entries = _each(_mpo_entries, Wr)
            else:
                self._square(compact)
            charges = [(name, [np.asarray(x, dtype=np.int64) for x in (q if np.ndim(q[0]) else [q] * n)], mod)
                       for name, q, mod in group]
            chan = [self._channel_charges(q, mod) for _, q, mod in charges]
            charges, chan = [c for c, x in zip(charges, chan) if x is not None], [x for x in chan if x is not None]
            while charges or not group:
                lost = self._read(tensor, R, charges, chan)
                if lost is None:
                    self.rotated, self.charges = rotate, charges
                    return
                charges.pop(lost), chan.pop(lost)
        self.names = []

    def _square(self, compact: bool):
        """The entries of the MPO of O^2, with parallel channels merged if compact."""
        plain = _each(_square, self.W)
        self.Dl, self.Dr = [w.shape[0] ** 2 for w in self.W], [w.shape[1] ** 2 for w in self.W]
        self.entries, self.read = plain, (0, self.W[-1].shape[1] + 1)
        self.note, self.merged = f"{max(self.Dl)} channels", False
        if not compact:
            return
        entries, Dl, Dr, read = compress_square(plain, self.Dl, self.Dr, self.read)
        a, b = _on_product_state(plain, self.Dr, self.read, self.dims), _on_product_state(entries, Dr, read, self.dims)
        if not np.all(np.abs(a - b) <= 1e-10 * np.max(np.abs(a))):
            self.note += ", not merged: the merged operator differs on a product state"
            return
        self.note, self.merged = f"{max(Dl)} of {max(self.Dl)} channels", True
        self.entries, self.Dl, self.Dr, self.read = entries, Dl, Dr, read

    def square_gb(self) -> float:
        """An upper estimate of the memory that `squared` takes to make its entries, from those of O alone. A product of two entries
        costs up to 450 bytes while the entries of one tensor are collected in a dictionary, and 5 numbers in each of 3 arrays
        while the channels of all tensors are merged."""
        pairs = _each(lambda e: float(np.bincount(e[2], minlength=self.d) @ np.bincount(e[3], minlength=self.d)), self.entries)
        return (450.0 * max(pairs) + 120.0 * sum(pairs)) / 1e9

    def entries_gb(self) -> float:
        """Memory of the operator's non-zero entries, each array counted once."""
        return sum(a.nbytes for a in {id(a): a for e in self.entries for a in e}.values()) / 1e9

    def squared(self, compact: bool = True):
        """The plan of <O^2> for the same state: its sectors and blocks are shared, nothing is read again."""
        if self.layers != 1:
            raise ValueError("expected the plan of <O>")
        new = object.__new__(Plan)
        new.__dict__.update(self.__dict__, layers=2)
        new._square(compact)
        return new._charged()

    def other(self, W: list):
        """The plan of another operator in the same local bases, with the sectors and blocks of the state shared."""
        if self.rotated or self.layers != 1:
            raise ValueError("expected the plan of <O> in the stored bases")
        new = object.__new__(Plan)
        new.__dict__.update(self.__dict__, W=W, read=(0, 1), Dl=[w.shape[0] for w in W], Dr=[w.shape[1] for w in W], entries=_each(_mpo_entries, W))
        return new._charged()

    def _charged(self):
        chan = [self._channel_charges(q, mod) for _, q, mod in self.charges]
        if any(c is None for c in chan):
            raise ValueError("the charges of the state's plan do not hold for this operator")
        D = self.Dl + [self.Dr[-1]]
        self.channels = [_group([c[k] for c in chan], D[k]) for k in range(self.n + 1)]
        return self

    def _fits(self, held: float, moment: float) -> None:
        if held + moment > 1e9 * self.room:
            raise MemoryError(f"reading the state takes more than {self.room:.3g} GB")

    def _read(self, tensor, R, charges, chan):
        """Group all bonds by charge and cut the tensors into blocks. Returns the first charge that fails."""
        self.names, self.mods = [c[0] for c in charges], [c[2] for c in charges]
        self.local = [[tuple(int(q[k][s]) for _, q, _ in charges) for s in range(d)] for k, d in enumerate(self.dims)]
        D = self.Dl + [self.Dr[-1]]
        self.channels = [_group([c[k] for c in chan], D[k]) for k in range(self.n + 1)]
        bond, held = [np.zeros(1, dtype=np.int64) for _ in charges], 1e9 * self.entries_gb() if self.dense else 0
        self.sectors, self.blocks, self.complex = [_group(bond, 1)], [], False
        for k in range(self.n):
            A = nz = block = None                                  # the tensor before must be gone when this one is read
            if self.dense:
                self._fits(held, 1e9 * self.dense(k))
            A = tensor(k)
            wide = 150.0 * A.shape[2]                      # charges of the right bond and their sorting, of which `sectors` stay
            if self.dense:                                 # indices of the non-zero numbers, and copies in _propagate
                self._fits(held, A.nbytes + wide + 80.0 * np.count_nonzero(A))
            if R is not None:
                A = np.stack([A[:, 0] + A[:, 1], A[:, 0] - A[:, 1]], 1) / 2       # exact zeros stay exact
            nz = np.nonzero(A) if charges else None
            for c, (_, q, mod) in enumerate(charges):
                bond[c] = _propagate(bond[c], q[k], nz, A.shape[2], mod)
                if bond[c] is None:
                    return c
            self.sectors.append(_group(bond, A.shape[2]))
            held += 8.0 * A.shape[2]
            self.complex |= np.iscomplexobj(A)
            cut = {}
            for q, ix in self.sectors[k].items():
                for s in range(self.dims[k]):
                    q2 = self.add(q, self.local[k][s])
                    if q2 in self.sectors[k + 1]:
                        to = self.sectors[k + 1][q2]
                        if self.dense:                     # the rows of the block, then the block
                            self._fits(held, A.nbytes + (24.0 * len(nz[0]) if charges else 0.0)
                                       + A.itemsize * len(ix) * (A.shape[2] + len(to)))
                        block = A[ix, s][:, to]
                        if block.any():
                            cut[q, s] = block
                            held += block.nbytes
            self.blocks.append(cut)
        return None

    def add(self, *charges):
        total = tuple(sum(x) for x in zip(*charges)) if self.names else ()
        return tuple(t % m if m else t for t, m in zip(total, self.mods))

    def _channel_charges(self, local, mod):
        """Channel w of L[bra, w, ket] carries q(bra) - q(ket)."""
        out = [np.zeros(1, dtype=np.int64)]
        for k in range(self.n):
            w, w2, o, i, _ = self.entries[k]
            steps = (local[k][:, None] - local[k][None, :]).reshape(-1)          # (out, in)
            q = _propagate(out[-1], steps, (w, o * self.dims[k] + i, w2), self.Dr[k], mod)
            if q is None:
                return None
            out.append(q)
        return out

    def cost(self) -> dict:
        """Operations and peak memory of the contraction, from the block sizes alone."""
        flops, peak, factor = 0.0, 0.0, (4.0 if self.complex else 1.0)
        item = 16 if self.complex else 8
        size = [{q: len(ix) for q, ix in s.items()} for s in self.sectors]
        env = {(q, c): 1 for q in size[0] for c in self.channels[0]}
        held = 1.0
        for k in range(self.n):
            routes = self.routes(k)
            new, step = set(), 0.0
            for qb in size[k]:
                for t in range(self.dims[k]):
                    qb2 = self.add(qb, self.local[k][t])
                    if qb2 not in size[k + 1]:
                        continue
                    for c, ws in self.channels[k].items():
                        qa = self.add(qb, c)
                        if (qb, c) in env and qa in size[k]:
                            flops += 2.0 * factor * size[k][qa] * len(ws) * size[k][qb] * size[k + 1][qb2]
            for qb2 in size[k + 1]:
                for s, c2 in routes:
                    qa2 = self.add(qb2, c2)
                    qa = self.add(qa2, tuple(-x for x in self.local[k][s]))
                    if qa2 in size[k + 1] and qa in size[k]:
                        block = size[k + 1][qa2] * len(self.channels[k + 1][c2]) * size[k + 1][qb2]
                        flops += 2.0 * factor * size[k][qa] * block
                        if (qb2, c2) not in new:
                            new.add((qb2, c2))
                            step += block
            peak = max(peak, held + step + 2.0 * self.dims[k] * max(size[k].values()) * self.Dr[k] * max(size[k + 1].values()))
            env, held = new, step
        return {"tflop": flops / 1e12, "gb": peak * item / 1e9 + self.stored_gb()}

    def stored_gb(self) -> float:
        return sum(b.nbytes for cut in self.blocks for b in cut.values()) / 1e9

    def routes(self, k):
        """(out, right channel charge) pairs that some MPO entry reaches."""
        label = {int(w): c for c, ws in self.channels[k + 1].items() for w in ws}
        _, w2, o, _, _ = self.entries[k]
        return {(int(s), label[int(b)]) for s, b in zip(o, w2) if int(b) in label}


def _group(charges: list, size: int) -> dict:
    """{charge tuple: indices} of one bond, without the unreached indices."""
    if not charges:
        return {(): np.arange(size)}
    q = np.stack(charges, 1)
    live = np.nonzero((q != UNREACHED).all(axis=1))[0]
    out: dict = {}
    for i in live:
        out.setdefault(tuple(int(x) for x in q[i]), []).append(i)
    return {key: np.array(ix) for key, ix in sorted(out.items())}


def _step(plan: Plan, k: int, env: dict) -> dict:
    """env[(q_ket, c)] = L[bra, channel, ket] restricted to one ket sector and one channel charge."""
    right, blocks = plan.sectors[k + 1], plan.blocks[k]
    neg = [tuple(-x for x in q) for q in plan.local[k]]
    chan = plan.channels[k]
    place = {int(w): (c, i) for c, ws in chan.items() for i, w in enumerate(ws)}
    place2 = {int(w): (c, i) for c, ws in plan.channels[k + 1].items() for i, w in enumerate(ws)}
    moves: dict = {}          # (in, left charge) -> {(out, right charge): [(i, i', value)]}
    for w, w2, o, t, v in zip(*plan.entries[k]):
        if int(w) in place and int(w2) in place2:
            (c, i), (c2, i2) = place[int(w)], place2[int(w2)]
            moves.setdefault((int(t), c), {}).setdefault((int(o), c2), []).append((i, i2, v))
    out: dict = {}
    dtype = np.complex128 if plan.complex or any(np.iscomplexobj(e[-1]) for e in plan.entries) else np.float64
    for qb2, kets in right.items():                 # one ket sector of the new bond at a time
        half: dict = {}                             # (out, c2) -> M[bra, channel', ket']
        for t in range(plan.dims[k]):
            qb = plan.add(qb2, neg[t])
            Ab = blocks.get((qb, t))
            if Ab is None:
                continue
            for c in chan:
                L = env.get((qb, c))
                goes = moves.get((t, c))
                if L is None or not goes:
                    continue
                qa = plan.add(qb, c)
                goes = {key: e for key, e in goes.items() if (qa, key[0]) in blocks}
                if not goes:
                    continue
                na, nw, nb = L.shape
                T = (L.reshape(na * nw, nb) @ Ab).reshape(na, nw, len(kets))
                for (s, c2), entries in goes.items():
                    M = half.get((s, c2))
                    if M is None:
                        M = half[s, c2] = np.zeros((na, len(plan.channels[k + 1][c2]), len(kets)), dtype=dtype)
                    for i, i2, v in entries:
                        M[:, i2] += v * T[:, i]
        for (s, c2), M in half.items():
            qa2 = plan.add(qb2, c2)
            Aa = blocks[plan.add(qa2, neg[s]), s]
            R = (Aa.conj().T @ M.reshape(M.shape[0], -1)).reshape(Aa.shape[1], M.shape[1], M.shape[2])
            if (qb2, c2) in out:
                out[qb2, c2] += R
            else:
                out[qb2, c2] = R
    return out


def contract(plan: Plan, log=None) -> dict:
    """<psi|O|psi> and <psi|psi>, or <psi|O O|psi> for a plan with layers = 2."""
    t0, logscale = time.perf_counter(), 0.0
    zero = next(iter(plan.sectors[0]))
    env = {(zero, c): np.ones((1, len(ws), 1)) for c, ws in plan.channels[0].items()}
    for k in range(plan.n):
        env = _step(plan, k, env)
        s = max((float(np.max(np.abs(x))) for x in env.values()), default=0.0)
        if s == 0 or not math.isfinite(s):
            raise FloatingPointError(f"environment is {s} at site {k}: the state is zero or not finite")
        for x in env.values():
            x /= s
        logscale += math.log(s)
        if log and (k % 8 == 7 or k == plan.n - 1):
            log(f"[mps] block contraction layers={plan.layers}: site {k + 1}/{plan.n}, {time.perf_counter() - t0:.1f} s")
    want = dict(zip(("norm", "value"), plan.read))
    got = dict.fromkeys(want, 0.0)
    for (q, c), x in env.items():
        ws = plan.channels[plan.n][c]
        for name, w in want.items():
            hit = np.nonzero(ws == w)[0]
            if len(hit):
                got[name] += x[0, hit[0], 0]
    norm, val = got["norm"], got["value"]
    e = val / norm
    return {"value": float(np.real(e)), "imag": float(np.imag(e)), "log_norm": float(math.log(abs(norm)) + logscale + (plan.n * math.log(2) if plan.rotated else 0.0)),
            "wall_s": time.perf_counter() - t0}


# ------------------------------------------------------------------ amplitudes and sampling

class Sampler:
    """Perfect samples and amplitudes of a state from its blocks (`mps.right_canonical`, `perfect_samples` and
    `amplitudes` do the same with dense tensors). Not for a rotated plan, whose local states are not the file's."""

    def __init__(self, plan: Plan):
        if plan.rotated:
            raise ValueError("the blocks hold rotated spins")
        self.plan, self.B = plan, [None] * plan.n
        self.log_norm_squared = 0.0
        carry = {q: np.eye(len(ix)) for q, ix in plan.sectors[plan.n].items()}
        for k in range(plan.n - 1, -1, -1):
            site, new = {}, {}
            for q, ix in plan.sectors[k].items():
                parts = {s: plan.blocks[k][q, s] @ carry[plan.add(q, plan.local[k][s])] for s in range(plan.dims[k])
                         if (q, s) in plan.blocks[k] and plan.add(q, plan.local[k][s]) in carry}
                if not parts:
                    continue
                u, r = np.linalg.qr(np.concatenate(list(parts.values()), axis=1).conj().T)
                new[q], u = r.conj().T, u.conj().T
                at = 0
                for s, part in parts.items():
                    site[q, s] = u[:, at:at + part.shape[1]]
                    at += part.shape[1]
            scale = math.sqrt(sum(float(np.sum(np.abs(x) ** 2)) for x in new.values()))
            if not math.isfinite(scale) or scale <= 0:
                raise FloatingPointError("invalid block canonicalization norm")
            self.log_norm_squared += 2 * math.log(scale)
            carry, self.B[k] = {q: x / scale for q, x in new.items()}, site
        (c,) = carry.values()                        # one state at the left end: a phase
        self.B[0] = {key: c[0, 0] * x for key, x in self.B[0].items()}

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n independent configurations from |psi|^2 as local indices in chain order."""
        out, groups = np.empty((n, self.plan.n), dtype=np.int64), {self._start(): (np.arange(n), np.ones((n, 1)))}
        for k, site in enumerate(self.B):
            draw, new = rng.random(n), {}
            for q, (who, v) in groups.items():
                w = {s: v @ site[q, s] for s in range(self.plan.dims[k]) if (q, s) in site}
                p = np.stack([np.sum(np.abs(x) ** 2, axis=1) for x in w.values()], axis=1)
                c = np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1)
                pick = np.minimum((draw[who][:, None] > c).sum(axis=1), len(w) - 1)
                for j, (s, x) in enumerate(w.items()):
                    m = pick == j
                    if m.any():
                        out[who[m], k] = s
                        x = x[m]
                        new.setdefault(self.plan.add(q, self.plan.local[k][s]), []).append(
                            (who[m], x / np.linalg.norm(x, axis=1, keepdims=True)))
            groups = {q: tuple(np.concatenate(y) for y in zip(*parts)) for q, parts in new.items()}
        return out

    def amplitudes(self, idx: np.ndarray) -> np.ndarray:
        """psi of configurations (n, N) of local indices in chain order; 0 where a charge does not fit."""
        idx = np.asarray(idx)
        groups = {self._start(): (np.arange(len(idx)), np.ones((len(idx), 1)))}
        for k, site in enumerate(self.B):
            new: dict = {}
            for q, (who, v) in groups.items():
                for s in range(self.plan.dims[k]):
                    m = idx[who, k] == s
                    if (q, s) in site and m.any():
                        new.setdefault(self.plan.add(q, self.plan.local[k][s]), []).append((who[m], v[m] @ site[q, s]))
            groups = {q: tuple(np.concatenate(y) for y in zip(*parts)) for q, parts in new.items()}
        out = np.zeros(len(idx), dtype=np.complex128 if self.plan.complex else np.float64)
        for who, v in groups.values():
            out[who] = v[:, 0]
        return out

    def _start(self):
        return next(iter(self.plan.sectors[0]))
