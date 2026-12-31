"""Kernel for electrons that move in rounds: HEG3D on the fcc cell, Gamma point, plane waves, one or both spins, with the
density waves of charge and spin and, optionally, the lifts of opposite-spin pairs (cq). Crystals and the terms with the
order of a lattice are refused.

Two programs share the work. fast.cpp evaluates log|psi| and the moves. engine.cpp, the trainer's engine as it was
published, takes the local energy, so every recorded energy comes with a second log|psi| of other code. Both are compiled
without -ffast-math: with it an earlier build of the engine was wrong on one compiler. Lengths are in units of rs."""
from __future__ import annotations

import ctypes

import numpy as np

from . import Kernel, build, pointer
from .. import continuum as CT

NAME = "rounds3d"
FLAGS = ("-O3", "-march=native", "-mprefer-vector-width=512", "-fno-math-errno", "-fno-strict-aliasing", "-fopenmp", "-shared",
         "-fPIC", "-fno-gnu-unique", "-std=c++17")
ENGINE = ("-O3", "-march=native", "-fno-math-errno", "-fno-strict-aliasing", "-fopenmp", "-shared", "-fPIC", "-fno-gnu-unique",
          "-DDIM=3", "-DREAL=double")
STEP, GR, LR = 0.5, 6, 3                        # distance of the radial functions, their number in the sums and in the tensors
LAW_B, LAW_S, LAW_TOP = (0.3, 0.6, 1.2), (0.0, 0.25, 1.0, 4.0), 8.0
EMPTY = {"f", "m", "star", "order"}             # terms with the order of a lattice: allowed if they hold no numbers
D = ctypes.c_double


def side(n):
    """of the cube with four lattice points, and the range of the pair function: half the shortest period"""
    L = (4 * n * 4 * np.pi / 3) ** (1 / 3)
    return L, L / 8 ** 0.5


def grid(w):
    """Integers of the reciprocal vectors of the fcc cell (all even or all odd), one of each pair, by length"""
    g = np.stack(np.meshgrid(*[np.arange(-w, w + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[((g - g[:, :1]) % 2 == 0).all(1)]
    g = g[(g[:, 0] > 0) | ((g[:, 0] == 0) & ((g[:, 1] > 0) | ((g[:, 1] == 0) & (g[:, 2] > 0))))]
    return g[np.lexsort((*g.T, (g ** 2).sum(1)))]


WAVES, ROUNDS = 32, 8           # the largest wave number and the most rounds the tables are made for


def waves(w, n, L):
    """The filled waves of one spin (integers, one of each pair) if the orbitals are 1, cos and sin of plane waves, and the
    sign of the order 1, cos, sin, cos, sin ... against 1, all cos, all sin"""
    if w.shape != (n, 1, 6) or n % 2 != 1 or not np.array_equal(w[:, 0, 4:], np.tile([1.0, 0.0], (n, 1))):
        return None
    g = w[:, 0, :3] * L / (2 * np.pi)
    k = np.round(g).astype(int)
    a, b = k[1::2], k[2::2]
    if abs(g).max() > WAVES or abs(g - k).max() > 1e-9 or k[0].any() or not np.array_equal(a, b) or w[0, 0, 3] != 0 or (w[1::2, 0, 3] != 0).any() \
            or abs(w[2::2, 0, 3] + np.pi / 2).max(initial=0) > 1e-12 or len({tuple(v) for v in [*a, *-a]}) != n - 1:
        return None
    h = len(a)
    return a, -1.0 if h * (h - 1) // 2 % 2 else 1.0


def shapes(p):
    rounds, C, K = len(p["top"]), *p["u0"].shape
    G, T = C * GR, C * LR
    tri = G * (G + 1) // 2
    out = dict(top=(rounds, 2), first=(), t=(3,), c=p["c"].shape, b=p["c"].shape)
    for s in range(rounds):
        one = dict(u=(C, K), h=(G,), H=(tri,), V=(tri,), W=(T * (T + 1) // 2,), e=(G,), E=(G, G), B=(T, G), C=(G, G), A=(G, G), L=(G, G))
        out.update({f"{k}{s}": v for k, v in one.items()})
    return out


def refuse(inst, p):
    q = inst["params"]
    nu, nd = int(q["N_up"]), int(q["N_dn"])
    n, (L, rc) = nu + nd, side(nu + nd)
    if inst["model"] != "HEG3D" or inst.get("lattice") != "fcc":
        return "written for HEG3D on the fcc cell"
    if q.get("twist", "Gamma") != "Gamma":
        return "Gamma point only"
    if not {"top", "u0", "e0", "c", "b", "wave", "first", "C0"} <= set(p) or p["u0"].ndim != 2 or p["top"].ndim != 2 or p["c"].ndim != 1:
        return "other names of numbers"
    if not 0 < len(p["top"]) <= ROUNDS or not 0 < p["u0"].shape[1] <= 64:
        return "other shapes of numbers"
    if {"lattice", "pull"} & set(p):
        return "liquids only"
    want = shapes(p)
    if not set(want) <= set(p) or any(p[k].shape != v for k, v in want.items()):
        return "other shapes of numbers"
    local = {f"{k}{s}" for s in range(len(p["top"])) for k in "qJNOxXY"}
    extra = set(p) - set(want) - {"wave", "reach", "wide", "cs", "bs", "cq"}
    if any(k not in EMPTY | local or p[k].size for k in extra):
        return "terms this kernel doesn't have: " + ", ".join(sorted(k for k in extra if k not in EMPTY | local or p[k].size)[:8])
    C, K = p["u0"].shape
    reach = float(p.get("reach", rc))
    if C not in (1, 2) or (C == 1) != (nd == 0) or n > 1000 or p["first"] != 1 or not 0 < reach <= min(4, rc) or 2 * rc > 15.99 or not (p["top"] > 0).all():
        return "other radial functions"
    if p["wave"].ndim != 4 or len(p["wave"]) != 1 + (nd > 0):
        return "other orbitals"
    w = [waves(v[:m], m, L) for v, m in zip(p["wave"], (nu, nd))]
    if None in w:
        return "the orbitals are not single plane waves"
    if not 0 < p["c"].size <= 8:
        return "other density waves"
    for k in ("cs", "bs"):
        if k in p and p[k].size and (p[k].shape != (2, p["c"].size) or not nd):
            return "other shapes of numbers"
    if p.get("cs", np.zeros(0)).size != p.get("bs", np.zeros(0)).size:
        return "other shapes of numbers"
    if "cq" in p and p["cq"].size and (p["cq"].shape != (len(LAW_B), len(LAW_S)) or not nd):
        return "other lifts"
    return None


def pieces(w, count):
    """Coefficients of 1, y, y^2, y^3 (rows) of sum_k w_k B(t - k), even in t, on the intervals t = i + y"""
    g = np.zeros(count + 8 + len(w))
    g[:len(w)] = w
    a, b, c, d = (g[np.abs(np.arange(count) + j)] for j in (-1, 0, 1, 2))
    return np.stack([(a + 4 * b + c) / 6, (c - a) / 2, (a - 2 * b + c) / 2, (d - a + 3 * (b - c)) / 6])


def lift_table(h, L):
    """For each spin with the filled waves h: the empty waves K (integers), and for each lift by at most LAW_TOP of energy the
    positions of K and of k in 0, +h, -h, of the transfer among Q, the sign of the transfer, the energy; and Q"""
    u, out, Q = (2 * np.pi / L) ** 2, [], []
    for a in h:
        k, top = np.concatenate([np.zeros((1, 3), int), a, -a]), u * (a ** 2).sum(1).max(initial=0) + LAW_TOP
        K = grid(int(np.sqrt(top / u)) + 1)
        K = K[(u * (K ** 2).sum(1) <= top) & ~(K[:, None] == a[None]).all(-1).any(1)]
        d = u * ((K ** 2).sum(1)[:, None] - (k ** 2).sum(1))
        i, j = np.nonzero(d <= LAW_TOP)
        q = K[i] - k[j]
        s = np.where((q[:, 0] > 0) | ((q[:, 0] == 0) & ((q[:, 1] > 0) | ((q[:, 1] == 0) & (q[:, 2] > 0)))), 1, -1)
        out.append(dict(K=K, a=i, k=j, s=s, d=d[i, j]))
        Q.append(q * s[:, None])
    q, j = np.unique(np.concatenate(Q), axis=0, return_inverse=True)
    for t, i in zip(out, np.split(j.ravel(), [len(Q[0])])):
        t["q"] = i
    return out, q


def ewald(n, L, rc):
    """The Ewald sum with nearest copies only, in units of 1 / rs: splitting, constant, weights and integers of the waves, their
    largest integers, and a table of erfc(kappa r)"""
    from scipy.special import erfc
    kap, vol = 5.1 / rc, L ** 3 / 4
    m = int(np.ceil(2 * kap * 5.1 * L / (2 * np.pi)))
    g = grid(m)
    k = np.sqrt((g ** 2).sum(1)) * 2 * np.pi / L
    g, k = g[k < 10.2 * kap], k[k < 10.2 * kap]
    w = 4 * np.pi / vol * np.exp(-(k / (2 * kap)) ** 2) / k ** 2
    nt = 40000
    step = (3 ** 0.5 * L + 1) / nt
    r = np.arange(nt + 1) * step
    e, d = erfc(kap * r), -2 * kap / np.sqrt(np.pi) * np.exp(-(kap * r) ** 2) * step
    tab = np.stack([e[:-1], d[:-1], 3 * (e[1:] - e[:-1]) - 2 * d[:-1] - d[1:], 2 * (e[:-1] - e[1:]) + d[:-1] + d[1:]], 1)
    return kap, -n * kap / np.sqrt(np.pi) - np.pi / (2 * vol * kap ** 2) * n ** 2, w, g, m, step, tab


def f8(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def i4(a):
    return np.ascontiguousarray(a, dtype=np.int32)


class Rounds3D(Kernel):
    name = NAME
    origin = ("jjoshua2/open-problems 6557bb4285584c02c34a9ba30fdd380e882273c3 qmbl-gas-rounds-spin/train/engine.cpp (energies, "
              "unchanged), fast.cpp written for this kernel")
    sources = ("rounds3d_cpp/fast.cpp", "rounds3d_cpp/engine.cpp", "rounds3d.py")
    flags = " ".join(FLAGS) + " | " + " ".join(ENGINE)

    def __init__(self, inst, p):
        self.cell = cell = CT.cell_from_instance(inst)
        n, nu, self.rs = cell.n, cell.n_up, float(inst["params"]["rs"])
        self.L, self.rc = side(n)
        self.sign, h = 1.0, []
        for v, m in zip(p["wave"], (nu, n - nu)):
            a, s = waves(v[:m], m, self.L)
            h.append(a)
            self.sign *= s
        parts = ["spin waves"] * bool(p.get("cs", np.zeros(0)).size) + ["law of lifts"] * bool(p.get("cq", np.zeros(0)).size)
        self.form = f"electrons that move in {len(p['top'])} rounds" + "".join(", " + s for s in parts) + ", fcc cell"
        self.fast = build(self.sources[:1], flags=FLAGS)
        self.slow = build(self.sources[1:2], flags=ENGINE)
        self.fast.rounds_new.restype = self.slow.net_new.restype = ctypes.c_void_p
        lifts = lift_table(h, self.L) if parts and "law of lifts" in parts else None
        self._fast(p, h, lifts)
        self._slow(p, h, lifts)

    def _fast(self, p, h, lifts):
        cell, L, rc, rs = self.cell, self.L, self.rc, self.rs
        n, rounds, C, G = cell.n, len(p["top"]), len(p["u0"]), len(p["u0"]) * GR
        rg = float(p.get("reach", rc))
        dw = grid(6)
        e = (dw ** 2).sum(1)
        shell = np.unique(e)[:p["c"].size]
        dw, k = dw[np.isin(e, shell)], np.searchsorted(shell, e[np.isin(e, shell)])

        def between(c, x):                      # weights of the density waves between two spins, from those of charge and spin
            u, y = (2 * x[0], x[1]) if x.size else (0 * c, 0 * c)
            return np.stack([c + u + y, c - y, c - y, c - u + y], 1)[k] / n
        none = np.zeros((2, 0))
        doubles = [[L, rc, rg, min(rg, rc), rs, rs / 4, rs / 2, 2.4 / rs ** 0.5, 1.5 / rs ** 0.5]]
        doubles += [pieces(np.eye(GR + 1)[j], 8) for j in range(1, GR + 1)]
        for s in range(rounds):
            doubles += [pieces(u, 16) for u in p[f"u{s}"]]
            doubles += [p[f"{a}{s}"] for a in ("H", "V", "W", "e", "E", "B", "C", "A", "L", "h")] + [p["top"][s]]
        doubles += [between(p["c"], p.get("cs", none)), between(p["b"], p.get("bs", none))]
        spins = [*h, np.zeros((0, 3), int)][:2]
        ints = [[n, cell.n_up, rounds, C, len(dw), 0, 0], dw] + [x for a in spins for x in ([len(a)], a)]
        most = max([abs(a).max(initial=1) for a in h])
        if lifts:
            t, Q = lifts
            for w, a in zip(t, spins):
                cls, c = np.unique(np.stack([w["d"], w["s"]], 1), axis=0, return_inverse=True)
                x = np.exp(-cls[:, :1] * np.array(LAW_B))
                doubles.append(np.pad(np.stack([x, x * cls[:, 1:]], 2).reshape(len(cls), 6), ((0, 0), (0, 2))))
                width = 2 * (2 * len(a) + 1)
                ints += [[len(w["K"]), len(w["a"]), len(cls)], w["K"], np.stack([w["a"] * width + 2 * w["k"], w["q"], c.ravel()], 1)]
                most = max(most, abs(w["K"]).max(initial=1))
            q2 = (2 * np.pi / L) ** 2 * (Q ** 2).sum(1)
            F = p["cq"] @ np.exp(-np.outer(LAW_S, q2)) * 8 / L ** 3
            doubles.append(np.pad(np.repeat(F.T, 2, 1), ((0, 0), (0, 2))))
            ints[0][6] = len(Q)
        ints[0][5] = most
        a, b = i4(np.concatenate([np.ravel(v) for v in ints])), f8(np.concatenate([np.ravel(v) for v in doubles]))
        self.net = ctypes.c_void_p(self.fast.rounds_new(pointer(a), pointer(b)))

    def _slow(self, p, h, lifts):
        """The trainer's engine, set up as its engine.py does it for a liquid"""
        cell, L, rc, rs = self.cell, self.L, self.rc, self.rs
        n, nu, rounds, (C, K) = cell.n, cell.n_up, len(p["top"]), p["u0"].shape
        dw = grid(6)
        e = (dw ** 2).sum(1)
        shell = np.unique(e)[:p["c"].size]
        dw, ks = dw[np.isin(e, shell)], np.searchsorted(shell, e[np.isin(e, shell)])
        u = 2 * np.pi / L
        orb = []
        for a in [*h, None][:2]:
            if a is None:
                orb += [np.zeros((0, 3)), np.zeros((0, 5))]
                continue
            rows = [[0, 0, 1.0, 0.0, 0.0]] + [r for i in range(len(a)) for r in ([1 + i, 1 + 2 * i, 1.0, 0.0, 0.0], [1 + i, 2 + 2 * i, 0.0, 1.0, 0.0])]
            orb += [u * np.concatenate([np.zeros((1, 3)), a]), np.array(rows)]
        kap, own, gw, gi, gmax, step, tab = ewald(n, L, rc)
        cs, bs, cq = (p.get(k, np.zeros(0)) for k in ("cs", "bs", "cq"))
        ints = [n, nu, rounds, C, K, 1, GR, LR, p["c"].size, 4, len(dw), 0, len(gw), len(tab), 0, len(orb[0]), len(orb[1]), len(orb[2]), len(orb[3]), 0]
        if lifts:
            t, Q = lifts
            law = []
            for w in t:
                law += [f8(u * w["K"]), i4(np.stack([w["a"], w["k"], w["q"], w["s"]], 1)), f8(np.exp(-w["d"][:, None] * np.array(LAW_B)))]
            ints += [len(Q)] + [len(w[k]) for w in t for k in ("K", "a")]
            law.append(f8(np.exp(-np.outer(LAW_S, u ** 2 * (Q ** 2).sum(1))) * 8 / L ** 3))
        else:
            ints, law = ints + [0] * 5, [np.zeros(1)] * 7
        ints.append(p["c"].size if cs.size else 0)
        points = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * L
        one = np.eye(3)
        keep = [i4(ints), f8([rc, rs, kap, own, step, 0.0, 1.0, float(p.get("reach", rc)), 1.0]), f8([L] * 3), f8(points), f8(u * dw), i4(ks),
                *map(f8, orb), f8(2 * np.pi * one), f8(one / (2 * np.pi)), np.ones(3), f8(np.concatenate([p[f"h{s}"] for s in range(rounds)])),
                f8(p["top"]), f8(gw), i4(gi), i4([gmax] * 3), f8(tab), np.zeros(4), np.zeros(1, np.int32), np.zeros(1), *law]
        self.engine = ctypes.c_void_p(self.slow.net_new(*map(pointer, keep)))
        flat = [p["t"], p["c"], p["b"], cs, bs, cq] + [p[f"{k}{s}"] for s in range(rounds) for k in ("u", "H", "V", "W", "e", "E", "B", "C", "A", "L")]
        self.flat = f8(np.concatenate([np.ravel(v) for v in flat]))
        if self.slow.net_size(self.engine) != self.flat.size:
            raise RuntimeError(f"the engine expects {self.slow.net_size(self.engine)} numbers, the state has {self.flat.size}")

    def __del__(self):
        if getattr(self, "net", None):
            self.fast.rounds_free(self.net)
        if getattr(self, "engine", None):
            self.slow.net_free(self.engine)

    def logpsi(self, x):
        x = f8(x)
        la, sign = np.empty(len(x)), np.empty(len(x))
        self.fast.rounds_logs(self.net, len(x), pointer(x), pointer(la), pointer(sign))
        return sign * self.sign, la

    def energy(self, x):
        x = f8(x)
        o = [np.empty(len(x)) for _ in range(5)]        # energy, log|psi|, sign, Laplacian and squared gradient of log|psi| over rs
        self.slow.net_energy(self.engine, pointer(self.flat), ctypes.c_long(len(x)), pointer(x), *map(pointer, o))
        u = 0.5 / self.rs ** 2
        return o[0], -u * (o[3] + o[4]), u * o[4], o[1]

    def moves(self, x, la, step, draws, one):
        x, la, accepted = np.array(x, dtype=np.float64, order="C"), np.array(la, dtype=np.float64), np.empty(len(x), dtype=np.int32)
        A = f8(self.cell.A)
        e = i4(draws[0]) if one else np.zeros(1, np.int32)
        d, u = f8(draws[-2]), f8(draws[-1])
        self.fast.rounds_moves(self.net, pointer(A), pointer(f8(np.linalg.inv(A))), len(x), pointer(x), pointer(la), len(u), D(step), int(one),
                               pointer(e), pointer(d), pointer(u), pointer(accepted))
        return x, la, accepted


make = Rounds3D
