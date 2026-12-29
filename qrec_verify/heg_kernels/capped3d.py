"""Kernel for Slater-Jastrow-backflow with a capped three-electron term, HEG3D on the fcc cell, Gamma point."""
from __future__ import annotations

import ctypes
import glob
import os

import numpy as np

from . import Kernel, Unsupported, build, pointer
from .. import continuum as CT

NAME = "capped3d"
ORDERS = dict(u_same=(9,), u_opp=(9,), eta_same=(8,), eta_opp=(8,), T=(8, 8), cap=())
KEYS = {*ORDERS, "pc", "ps", "m_up", "m_dn"}
D = ctypes.c_double


def refuse(inst, p):
    q = inst["params"]
    if inst["model"] != "HEG3D" or inst.get("lattice") != "fcc":
        return "written for HEG3D on the fcc cell"
    if q.get("twist", "Gamma") != "Gamma":
        return "Gamma point only"
    if set(p) != KEYS:
        return "other names of numbers"
    if any(p[k].shape != s for k, s in ORDERS.items()) or p["pc"].ndim != 1 or p["pc"].shape != p["ps"].shape \
            or not 1 <= p["pc"].size <= 8:
        return "other shapes of numbers"
    for m, n in ((p["m_up"], int(q["N_up"])), (p["m_dn"], int(q["N_dn"]))):
        if m.ndim != 2 or m.shape[1] != 3 or 2 * len(m) + 1 != (n if n else 1) or not np.array_equal(m, np.round(m)):
            return "the waves do not fill one determinant for each spin"
    if not np.array_equal(p["T"], p["T"].T) or not p["cap"] > 0:
        return "the three-electron matrix must be symmetric and its cap positive"
    return None


def openblas():
    """The OpenBLAS of numpy's wheel, with 64-bit integers"""
    found = glob.glob(os.path.dirname(np.__file__) + ".libs/libscipy_openblas64_*")
    if not found:
        raise Unsupported("capped3d links the OpenBLAS of numpy's binary wheel, which is not here")
    return found[0]


class Capped3D(Kernel):
    name = NAME
    form = "Slater-Jastrow-backflow with a capped three-electron term, fcc cell"
    origin = "jjoshua2/open-problems 034411e89a73d0ed528ffcc14993ece79ec0237e research/heg3d-fcc/claude-q15/sjb.cpp"
    sources = ("capped3d.cpp", "capped3d.py")

    def __init__(self, inst, p):
        self.cell = cell = CT.cell_from_instance(inst)
        blas = openblas()
        self.lib = build(self.sources, link=(blas, "-Wl,-rpath," + os.path.dirname(blas)))
        A = np.ascontiguousarray(cell.A)
        side = 2 * float(np.max(np.abs(A)))                     # of the conventional cube
        B = 2 * np.pi * np.linalg.inv(A).T
        r = np.arange(-4, 5)
        m = np.array([(a, b, c) for a in r for b in r for c in r if (a, b, c) > (0, 0, 0)])
        G = m @ B
        e = np.round((G ** 2).sum(1) / (2 * np.pi / cell.volume ** (1 / 3)) ** 2, 9)
        shell = np.unique(e)[:p["pc"].size]
        keep = np.isin(e, shell)
        G, sh = np.ascontiguousarray(G[keep]), np.searchsorted(shell, e[keep]).astype(np.int32)
        k = [np.ascontiguousarray(p[name] @ B) for name in ("m_up", "m_dn")]
        self.args = (cell.n_up, cell.n - cell.n_up, A, np.ascontiguousarray(np.linalg.inv(A)), side, G, sh, k, p)
        self._set()

    def _set(self):
        """The library holds one state at a time."""
        nu, nd, A, Ainv, side, G, sh, k, p = self.args
        lc = side / 8 ** 0.5
        self.lib.setup(nu, nd, pointer(A), pointer(Ainv), 1, D(side), D(lc), p["pc"].size, len(G), pointer(G),
                       pointer(sh), len(k[0]), pointer(k[0]), len(k[1]) if nd else 0, pointer(k[1]), D(5.25 / lc))
        self.lib.setcap(D(float(p["cap"])))
        T = np.ascontiguousarray(p["T"])
        self.lib.setpar(*[pointer(a) for a in (np.r_[p["u_same"], p["u_opp"]], np.r_[p["eta_same"], p["eta_opp"]],
                                               p["pc"], p["ps"], T)])
        self.lib.owner = id(self)

    def _ready(self, x):
        if self.lib.owner != id(self):
            self._set()
        return np.array(x, dtype=np.float64, order="C")

    def logpsi(self, x):
        x = self._ready(x)
        la, sign = np.empty(len(x)), np.empty(len(x))
        self.lib.logs(len(x), pointer(x), pointer(la), pointer(sign))
        return sign, la

    def energy(self, x):
        x = self._ready(x)
        o = np.empty((len(x), 4))
        self.lib.energy(len(x), pointer(x), pointer(o))
        t_lap = -0.5 * (o[:, 1] + o[:, 2])
        return o[:, 0] + t_lap, t_lap, 0.5 * o[:, 2], o[:, 3]

    def moves(self, x, la, step, draws, one):
        x, la, accepted = self._ready(x), np.array(la, dtype=np.float64), np.empty(len(x), dtype=np.int32)
        e = np.ascontiguousarray(draws[0], dtype=np.int32) if one else np.zeros(1, np.int32)
        d, u = (np.ascontiguousarray(a, dtype=np.float64) for a in draws[-2:])
        self.lib.moves(len(x), pointer(x), pointer(la), len(u), D(step), int(one), pointer(e), pointer(d), pointer(u),
                       pointer(accepted))
        return x, la, accepted


make = Capped3D
