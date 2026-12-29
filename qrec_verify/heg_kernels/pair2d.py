"""Kernel for iterated backflow with three-electron features and, optionally, correlated pair motion: HEG2D on the
square cell, Gamma point, closed shells. The optional parts are the spin density waves (sw, swb), the pair motion
(f0, f2, e0, e2), the lifts of opposite-spin pairs (cl) and their law (cq). Crystals (gk) are refused."""
from __future__ import annotations

import ctypes

import numpy as np

from . import Kernel, build, pointer
from .. import continuum as CT

NAME = "pair2d"
STAGE = "ws wv wt eta P Q Pt Qt X1 X2 X3 W b uh cv ct".split()
LAW_B, LAW_S, LAW_TOP = (0.3, 0.6, 1.2), (0.0, 0.25, 1.0, 4.0), 8.0     # units of rs, as in the packaged states
SPIN, PAIR = {"sw", "swb"}, {"f0", "f2", "e0", "e2"}


def closed(n):
    m2 = np.sort((grid(9) ** 2).sum(1))
    return n == 0 or m2[n] > m2[n - 1]


def expected(p):
    """The shapes that follow from the first few"""
    layers = sum(k.startswith("ws") for k in p)
    K, (Mv, Av), (Mt, At), Mx = p["u"].shape[1], p["P0"].shape, p["Pt0"].shape, p["X10"].shape[0]
    As, H, w = p["ws0"].shape[2], p["b0"].size, p["pw"].shape
    s = dict(u=(2, K), pw=w, pwb=w)
    for i in range(layers):
        nin = As + Mv + Mt + Mx + (H if i else 0)
        one = dict(ws=(2, K, As), wv=(2, K, Av), wt=(2, K, At), eta=(2, K), P=(Mv, Av), Q=(Mv, Av), Pt=(Mt, At),
                   Qt=(Mt, At), X1=(Mx, Av), X2=(Mx, Av), X3=(Mx, At), W=(H, nin), b=(H,), uh=(H,), cv=(Av, H),
                   ct=(Av, At), **({"u": (2, K)} if i else {}))
        s.update({f"{k}{i}": v for k, v in one.items()})
    s.update({k: w for k in SPIN & set(p)}, **{k: (K,) for k in PAIR & set(p)})
    s.update({k: (p[k].size,) for k in {"cl"} & set(p)}, **{k: (len(LAW_B), len(LAW_S)) for k in {"cq"} & set(p)})
    return s


def refuse(inst, p):
    q = inst["params"]
    nu, nd = int(q["N_up"]), int(q["N_dn"])
    if inst["model"] != "HEG2D" or inst.get("lattice") != "square":
        return "written for HEG2D on the square cell"
    if q.get("twist", "Gamma") != "Gamma":
        return "Gamma point only"
    if not {"u", "pw", "P0", "Pt0", "X10", "ws0", "b0"} <= set(p):
        return "other names of numbers"
    try:
        shapes = expected(p)
    except (IndexError, ValueError):
        return "other shapes of numbers"
    if set(p) != set(shapes):
        return "other names of numbers: " + ", ".join(sorted(set(p) ^ set(shapes))[:8])
    if any(p[k].shape != s for k, s in shapes.items()):
        return "other shapes of numbers"
    if not (closed(nu) and closed(nd)):
        return "closed shells only"
    if PAIR & set(p) and not PAIR <= set(p):
        return "pair motion needs f0, f2, e0 and e2"
    if {"cl", "cq"} & set(p) and not PAIR <= set(p):
        return "lifts need the pair motion"
    if (PAIR | SPIN) & set(p) and not nd:
        return "pair motion and spin waves need both spins"
    return None


def grid(w):
    return np.stack(np.meshgrid(np.arange(-w, w + 1), np.arange(-w, w + 1), indexing="ij"), -1).reshape(-1, 2)


def upper(m):
    """one of each pair of waves related by inversion"""
    return m[(m[:, 0] > 0) | ((m[:, 0] == 0) & (m[:, 1] > 0))]


def filled(n):
    """the waves of a closed shell, one of each pair, in the order of the packaged states"""
    m = grid(9)
    return upper(m[np.argsort((m ** 2).sum(1), kind="stable")][:n]) if n else np.zeros((0, 2), int)


def shells(count):
    m = grid(9)
    m2 = (m ** 2).sum(1)
    out = [upper(m[m2 == v]) for v in np.unique(m2)[1:count + 1]]
    return np.concatenate(out), np.repeat(np.arange(count), [len(a) for a in out])


def lift_table(nu, nd, count):
    """Pairs of electrons with opposite spins lifted from filled waves k, l to empty waves K, L = k + l - K, in classes by lift
    energy, transfer and shells. The first `count` classes: K, the empty waves of both spins; a, k and b, l, positions of K, k
    and L, l among the empty and the filled waves; c, the class."""
    m = grid(12)
    m = m[np.argsort((m ** 2).sum(1), kind="stable")]
    m2 = (m ** 2).sum(1)

    def sq(v):
        return (v ** 2).sum(-1)

    def occupied(n):                                            # in the order of 1, cos, sin
        h = upper(m[:n])
        return np.concatenate([m[:1], h, -h])
    k, l, top = occupied(nu), occupied(nd), (m2[nu - 1], m2[nd - 1])
    K = upper(m[(m2 > top[0]) & (m2 <= top[0] + 40)])
    L = k[:, None, None] + l[None, :, None] - K[None, None]
    e = sq(K) + sq(L) - sq(k)[:, None, None] - sq(l)[None, :, None]
    i, j, a = np.nonzero((sq(L) > top[1]) & (e <= 40))
    L = L[i, j, a]
    p, q = np.stack([sq(k[i]), sq(K[a])], 1), np.stack([sq(l[j]), sq(L)], 1)
    if nu == nd:
        swap = (q[:, 0] < p[:, 0]) | ((q[:, 0] == p[:, 0]) & (q[:, 1] < p[:, 1]))
        p, q = np.where(swap[:, None], q, p), np.where(swap[:, None], p, q)
    lab, c = np.unique(np.concatenate([e[i, j, a][:, None], sq(K[a] - k[i])[:, None], p, q], 1), axis=0,
                       return_inverse=True)
    if len(lab) < count:
        raise ValueError(f"only {len(lab)} classes of lifts at this size")
    use = c.ravel() < count
    i, j, a, L, c = i[use], j[use], a[use], L[use], c.ravel()[use]
    Ku, a = np.unique(K[a], axis=0, return_inverse=True)
    Kd, b = np.unique(L, axis=0, return_inverse=True)
    return dict(K=(Ku, Kd), a=a.ravel(), k=i, b=b.ravel(), l=j, c=c)


def law_table(nu, nd):
    """All lifts of one electron by at most LAW_TOP, for each spin, and the transfers Q common to both"""
    m = grid(14)
    m = m[np.argsort((m ** 2).sum(1), kind="stable")]
    top = int(LAW_TOP * (nu + nd) / (4 * np.pi))
    out, Q = [], []
    for n in (nu, nd):
        h = upper(m[:n])
        k, K = np.concatenate([m[:1], h, -h]), upper(m[n:])
        d = (K ** 2).sum(1)[:, None] - (k ** 2).sum(1)
        a, i = np.nonzero(d <= top)
        q = K[a] - k[i]
        s = np.where((q[:, 0] > 0) | ((q[:, 0] == 0) & (q[:, 1] > 0)), 1, -1)
        use, b = np.unique(a, return_inverse=True)
        out.append(dict(K=K[use], a=b.ravel(), k=i, s=s, d=d[a, i]))
        Q.append(q * s[:, None])
    q, j = np.unique(np.concatenate(Q), axis=0, return_inverse=True)
    for t, i in zip(out, np.split(j.ravel(), [len(Q[0])])):
        t["q"] = i
    return out, q


def ewald(L):
    """Ewald sum of 1/r in a square of side L: splitting, constants, half of the waves and their weights"""
    from scipy.special import erfc
    a, m = 2.6 * 1.9 / L, grid(14)
    g, r = 2 * np.pi / L * m, np.linalg.norm(m, axis=1) * L
    k, some = np.linalg.norm(g, axis=1), m.any(1)
    w = np.zeros(len(g))
    w[some] = 2 * np.pi / L ** 2 * erfc(k[some] / (2 * a)) / k[some]
    zero = 2 * np.sqrt(np.pi) / (a * L ** 2)
    madelung = (erfc(a * r[some]) / r[some]).sum() - 2 * a / np.sqrt(np.pi) + w.sum() - zero
    half = (w > 1e-16) & ((m[:, 0] > 0) | ((m[:, 0] == 0) & (m[:, 1] > 0)))
    return np.array([a, zero, madelung]), np.ascontiguousarray(g[half]), 2 * w[half]


class Pair2D(Kernel):
    name = NAME
    origin = ("jjoshua2/open-problems 6d7eb07f0cf95efee78fc71d1397a9fcdfdde990 "
              "research/heg2d-ladder/claude-pair-motion/train")
    sources = ("pair2d_cpp/engine.cpp", "pair2d_cpp/wave.hpp", "pair2d_cpp/energy.hpp", "pair2d_cpp/bracket.hpp",
               "pair2d.py")

    def __init__(self, inst, p):
        self.cell = cell = CT.cell_from_instance(inst)
        n, nu, rs = cell.n, cell.n_up, float(inst["params"]["rs"])
        L, layers = float(np.sqrt(np.pi * n)), sum(k.startswith("ws") for k in p)
        parts = ["spin waves"] * ("sw" in p) + ["pair motion"] * ("f0" in p) + ["lifts"] * ("cl" in p) + ["law"] * ("cq" in p)
        self.form = f"iterated backflow, {layers} stages" + "".join(", " + s for s in parts) + ", square cell"
        lib = self.lib = build(self.sources[:-1])
        lib.net_new.restype = ctypes.c_void_p
        lib.net_size.argtypes = [ctypes.c_void_p]
        names = ["u", "pw", "pwb", *(k for k in ("sw", "swb", "f0", "f2", "e0", "e2", "cl", "cq") if k in p)]
        for i in range(layers):
            names += ([f"u{i}"] if i else []) + [f"{k}{i}" for k in STAGE]
        self.flat = np.concatenate([p[k].ravel() for k in names])

        def ints(a):
            return np.ascontiguousarray(a, np.int32)
        G, gi = shells(p["pw"].size)
        lifts = p["cl"].size if "cl" in p else 0
        K, mem, first = (np.zeros((0, 2), int),) * 2, np.zeros((0, 4), np.int32), np.zeros(1, np.int32)
        if lifts:
            t = lift_table(nu, n - nu, lifts)
            o = np.argsort(t["c"], kind="stable")
            K, mem = t["K"], ints(np.stack([t[k][o] for k in "akbl"], 1))
            first = ints(np.searchsorted(t["c"][o], np.arange(lifts + 1)))
        if "cq" in p:                                           # the law of all lifts brings more empty waves
            law, Q = law_table(nu, n - nu)
            both = [np.unique(np.concatenate([a, w["K"]]), axis=0, return_inverse=True) for a, w in zip(K, law)]
            old = [i.ravel()[:len(a)] for a, (_, i) in zip(K, both)]
            new = [i.ravel()[len(a):][w["a"]] for a, (_, i), w in zip(K, both, law)]
            K = [b for b, _ in both]
            if lifts:
                mem[:, 0], mem[:, 2] = old[0][mem[:, 0]], old[1][mem[:, 2]]
        (Mv, Av), (Mt, At) = p["P0"].shape, p["Pt0"].shape
        dims = ints([n, nu, p["u"].shape[1], p["ws0"].shape[2], Av, At, Mv, Mt, p["X10"].shape[0], p["b0"].size, layers,
                     p["pw"].size, lifts if "f0" in p else -1, "sw" in p, len(G)])
        a = [dims, np.ascontiguousarray(2 * np.pi / L * G), ints(gi), ints(filled(nu)), ints(filled(n - nu)), ints(K[0]),
             ints(K[1]), mem, first]
        q = [pointer(v) for v in a]
        self.net = ctypes.c_void_p(lib.net_new(q[0], ctypes.c_double(L), ctypes.c_double(rs), q[1], q[2], q[3], q[4],
                                               len(K[0]), q[5], len(K[1]), q[6], len(mem), q[7], q[8]))
        if "cq" in p:
            u = 4 * np.pi / n
            e = ints(np.concatenate([np.stack([i, w["k"], w["q"], w["s"]], 1) for i, w in zip(new, law)]))
            w = np.ascontiguousarray(np.exp(-u * np.outer(np.concatenate([w["d"] for w in law]), LAW_B)))
            lq = np.ascontiguousarray(np.exp(-u * np.outer(LAW_S, (Q ** 2).sum(1))) * 2 / (np.pi * n))
            nr = ints([len(i) for i in new])
            lib.net_law(self.net, len(LAW_B), len(LAW_S), len(Q), *map(pointer, (nr, e, w, lq)))
        if lib.net_size(self.net) != self.flat.size:
            raise RuntimeError(f"the engine expects {lib.net_size(self.net)} numbers, the state has {self.flat.size}")
        self.ewald = ewald(L * rs)

    def logpsi(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        la, sign = np.empty(len(x)), np.empty(len(x))
        self.lib.net_run(self.net, pointer(self.flat), ctypes.c_long(len(x)), pointer(x), 0, pointer(la), pointer(sign), None, None)
        return sign, la

    def energy(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        (a, g, w), o = self.ewald, np.empty((len(x), 5))
        self.lib.net_energy(self.net, pointer(self.flat), ctypes.c_long(len(x)), pointer(x), pointer(a), len(w), pointer(g),
                            pointer(w), pointer(o))
        return o[:, 0], o[:, 3] + o[:, 4], -o[:, 4], o[:, 1]


make = Pair2D
