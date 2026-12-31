"""Matrix product states with phonons or bosons: `Holstein`, `HubbardHolstein` and `BoseHubbard` (file: MPS_FORMAT.md).

The Hamiltonians are those of `bosons.py`, from the same bond list and parameters. This module gives `mps.py` what differs
from sites with two or four states: the layouts, the operators of every chain position, the charges and the map to the rows
of the compiled operator. The contraction, the gates and the sampling check are the ones of the other lattices.

Local bases, with the number of electron states D_e = 2 ([empty, full]) or 4 ([empty, up, down, up+down]):

    boson                                         index = number of bosons
    fermion-phonon, electron-phonon               one tensor per site, index = electron state + D_e x (number of phonons)
    fermion-phonon-split, electron-phonon-split   two tensors per site, at any two places of the chain: site_order holds i for
                                                  the electrons of site i and L + i for its phonons

Every tensor has its own cutoff, given by its dimension, up to `bosons.MAX_OCC` bosons on a site.

Cutoff. The state is zero above its cutoff, so <psi|H|psi> needs nothing from there and is an upper bound. H psi is not zero
there: a truncated H gives <psi|(P H P)^2|psi>, which is too small by the weight of the step over the cutoff and makes a state with a low cutoff
look better than it is. Every tensor is therefore padded with one empty level (`pads`), which H psi can reach
and nothing else can, and <H^2> is that of the full Hamiltonian.
"""

from __future__ import annotations

import numpy as np

from . import bosons as BO

ELECTRONS = {"boson": 1, "fermion-phonon": 2, "electron-phonon": 4, "fermion-phonon-split": 2, "electron-phonon-split": 4}


def is_split(basis: str) -> bool:
    return basis.endswith("-split")


def bases_for(inst: dict) -> tuple:
    """The local bases an instance accepts."""
    if inst["model"] == "BoseHubbard":
        return ("boson",)
    name = "fermion-phonon" if BO.params(inst)["n_up"] is None else "electron-phonon"
    return (name, name + "-split")


def kinds(basis: str, order) -> list:
    """What each chain position holds: 'boson', 'both' (a whole site), 'electron' or 'phonon'."""
    if basis == "boson":
        return ["boson"] * len(order)
    if not is_split(basis):
        return ["both"] * len(order)
    if len(order) % 2:
        raise ValueError(f"{basis} needs two tensors per site, the file has {len(order)}")
    return ["electron" if i < len(order) // 2 else "phonon" for i in order]


def check_dims(basis: str, order, dims) -> None:
    """Refuse local dimensions that do not belong to the basis."""
    de = ELECTRONS[basis]
    for k, (kind, d) in enumerate(zip(kinds(basis, order), dims)):
        if kind == "electron":
            if d != de:
                raise ValueError(f"tensor {k}: physical dimension {d}, the electrons of a site need {de}")
            continue
        unit = de if kind == "both" else 1
        if d < 1 or d % unit or d // unit > BO.MAX_OCC + 1:
            raise ValueError(f"tensor {k}: physical dimension {d}, {basis} needs {unit} x (levels), at most {BO.MAX_OCC + 1} levels")


def pads(basis: str, order) -> list:
    """Empty local states added to every tensor: one boson level (module docstring)."""
    unit = {"boson": 1, "phonon": 1, "electron": 0, "both": ELECTRONS[basis]}
    return [unit[kind] for kind in kinds(basis, order)]


def chain_length(inst: dict, basis: str) -> int:
    return int(inst["n_sites"]) * (2 if is_split(basis) else 1)


def cutoffs(basis: str, order, dims) -> list:
    """Largest number of bosons on each site, in the lattice's order; dims as in the file."""
    out = [0] * (len(order) // (2 if is_split(basis) else 1))
    for i, kind, d in zip(order, kinds(basis, order), dims):
        if kind != "electron":
            out[int(i) % len(out)] = d // (ELECTRONS[basis] if kind == "both" else 1) - 1
    return out


# ------------------------------------------------------------------ operators

def _electron_ops(de: int) -> dict:
    if de == 4:
        from .mps import local_ops
        return local_ops("electron")
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    return {"I": np.eye(2), "F": np.diag([1.0, -1.0]), "a": a, "n": np.diag([0.0, 1.0])}


class OperatorTooLarge(ValueError):
    """The operators would not fit; raised before the array that crosses the limit is allocated."""


class Budget:
    """Memory of all dense operators of one score. `take` comes before an allocation: bytes that stay, and bytes in use for a moment."""

    def __init__(self, max_gb: float = np.inf):
        self.max_gb, self.held = max_gb, 0.0

    def take(self, stays: float, moment: float = 0.0) -> None:
        if self.held + stays + moment > 1e9 * self.max_gb:
            raise OperatorTooLarge(f"the operator needs more than {self.max_gb:.3g} GB: lower the largest number of bosons per site, split "
                                   "the sites, or put sites with a bond closer together in site_order")
        self.held += stays


class Site:
    """Operators of one chain position with d local states (padding included). An operator of the other half of a split
    site is absent."""

    def __init__(self, kind: str, basis: str, d: int):
        de = ELECTRONS[basis]
        self.I = np.eye(d)
        self.F, self.electron, self.boson, self.hops = self.I, {}, {}, []
        levels = d if kind in ("boson", "phonon") else d // de if kind == "both" else 1
        if kind != "electron":
            b = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
            n = np.arange(float(levels))
            wide = np.eye(de if kind == "both" else 1)
            self.boson = {name: np.kron(op, wide) for name, op in
                          (("b", b), ("x", b + b.T), ("m", np.diag(n)), ("pairs", np.diag(n * (n - 1))))}
        if kind in ("electron", "both"):
            ops, stack = _electron_ops(de), np.eye(levels)
            if de == 4:
                from .mps import _pair_channels
                hops = _pair_channels("electron", ops)["hop"]
            else:                                         # c+_p c_q = [a+]_p F .. F [a]_q and c+_q c_p = [a]_p F .. F [a+]_q
                hops = [("c+", ops["a"].T, ops["a"], 1.0, True), ("c-", ops["a"], ops["a"].T, 1.0, True)]
            self.hops = [(name, np.kron(stack, left), np.kron(stack, right), f, s) for name, left, right, f, s in hops]
            self.F = np.kron(stack, ops["F"])
            self.electron = {name: np.kron(stack, ops[name]) for name in ("n", "nn", "n_up", "n_dn") if name in ops}


MATRICES = {"boson": 5, "phonon": 5, "electron": 14, "both": 18}       # d x d matrices that a Site keeps, at most


def sites(basis: str, order, dims, budget: Budget | None = None) -> list:
    """`Site` of every chain position, dims with the padding. Equal positions share one object."""
    made: dict = {}
    for key in zip(kinds(basis, order), dims):
        if key not in made:
            if budget is not None:
                budget.take(8 * MATRICES[key[0]] * key[1] ** 2, 32 * key[1] ** 2)
            made[key] = Site(key[0], basis, key[1])
    return [made[key] for key in zip(kinds(basis, order), dims)]


def build_mpo(inst: dict, basis: str, order, at: list, budget: Budget | None = None) -> list:
    """Tensors of the Hamiltonian's MPO from the `sites` of the chain. Equal tensors are one object, made once."""
    from .mps import assemble
    p, L, budget = BO.params(inst), int(inst["n_sites"]), budget or Budget()
    pos = np.empty(len(order), dtype=np.int64)
    pos[np.asarray(order)] = np.arange(len(order))
    single: dict = {}                                                  # one-site terms: the same at equal positions
    for s in at:
        if id(s) not in single:
            d = len(s.I)
            budget.take(8 * d ** 2, 24 * d ** 2)
            h = single[id(s)] = np.zeros((d, d))
            if basis == "boson":
                h += 0.5 * p["U"] * s.boson["pairs"]
                continue
            if s.boson:
                h += p["w"] * s.boson["m"]
            if s.electron and p["U"]:
                h += p["U"] * s.electron["nn"]
            if s.electron and s.boson and p["g"]:
                h += p["g"] * s.electron["n"] @ s.boson["x"]
    onsite = [single[id(s)] for s in at]
    closing, left_op, string = {}, {}, {}

    def pair(p1, p2, name, left, right, coef, fermionic=False):
        key = (int(p1), name)
        closing.setdefault(key, []).append((int(p2), coef, right))
        left_op[key], string[key] = left, fermionic
    for i, j, sign in BO.bonds(inst):
        a, b = sorted((int(pos[i]), int(pos[j])))
        if basis == "boson":
            pair(a, b, "b+", at[a].boson["b"].T, at[b].boson["b"], -1.0 * sign)
            pair(a, b, "b", at[a].boson["b"], at[b].boson["b"].T, -1.0 * sign)
            continue
        for (name, left, _, f, fermionic), (_, _, right, _, _) in zip(at[a].hops, at[b].hops):
            pair(a, b, name, left, right, -sign * f, fermionic)
    for i in range(L if is_split(basis) and p["g"] else 0):
        e, m = int(pos[i]), int(pos[L + i])
        if e < m:
            pair(e, m, "n", at[e].electron["n"], at[m].boson["x"], p["g"])
        else:
            pair(m, e, "x", at[m].boson["x"], at[e].electron["n"], p["g"])
    return assemble(onsite, closing, left_op, string, [s.I for s in at], [s.F for s in at], budget.take)


def targets(inst: dict) -> dict:
    """The conserved numbers of the instance's sector."""
    p = BO.params(inst)
    if inst["model"] == "BoseHubbard":
        return {"n_bosons": p["n_b"]}
    return {"n": p["n_dn"]} if p["n_up"] is None else {"n_up": p["n_up"], "n_dn": p["n_dn"]}


def charge_operators(at: list, names, budget: Budget | None = None) -> list:
    """For every chain position the operators of the conserved numbers `names`; zero where the position holds none."""
    made: dict = {}
    for s in at:
        if id(s) in made:
            continue
        zero = None
        if "n_bosons" not in names and not s.electron:
            if budget is not None:
                budget.take(s.I.nbytes)
            zero = np.zeros_like(s.I)
        made[id(s)] = [s.boson["m"] if name == "n_bosons" else s.electron.get(name, zero) for name in names]
    return [made[id(s)] for s in at]


def charge_groups(basis: str, order, dims) -> list:
    """The charges `mps_blocks.Plan` tries, as one tuple of local charges per chain position."""
    de, at = ELECTRONS[basis], kinds(basis, order)

    def spread(q):
        return [(0,) * d if kind == "phonon" else tuple(q) * (d // de) for kind, d in zip(at, dims)]
    if basis == "boson":
        return [(False, [("N", [tuple(range(d)) for d in dims], 0)])]
    if de == 2:
        return [(False, [("N", spread((0, 1)), 0)]), (False, [("parity", spread((0, 1)), 2)])]
    from .mps_blocks import CANDIDATES
    return [(rotate, [(name, spread(q), mod) for name, q, mod in group]) for rotate, group in CANDIDATES["electron"]]


# ------------------------------------------------------------------ the rows of the compiled operator

class RowMap:
    """Chain configurations (local indices) to the rows of `bosons.py` and back, with the sign between the two
    orders of the electrons: psi_row(x) = psi_chain(idx) (-1)^inv, inv = pairs of electrons whose order differs. A row
    lists down before up, the chain goes site by site with up first."""

    def __init__(self, inst: dict, basis: str, order):
        self.basis, self.L, self.de = basis, int(inst["n_sites"]), ELECTRONS[basis]
        self.order, self.kinds = np.asarray(order), kinds(basis, order)
        self.blocks = {1: 0, 2: 1, 4: 2}[self.de]
        where = [int(i) for i, kind in zip(order, self.kinds) if kind in ("electron", "both")]
        key = np.array([[self.L + i, i] if self.blocks == 2 else [i] for i in where], dtype=np.int64).reshape(-1)
        a = np.arange(len(key))
        self.columns = key                                              # the row's column of each mode in chain order
        self.G = ((a[:, None] < a[None, :]) & (key[:, None] > key[None, :])).astype(np.float32)

    def to_chain(self, x) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x).astype(np.int64)
        electrons, phonons = np.zeros((len(x), self.L), np.int64), x[:, self.blocks * self.L:]
        if self.blocks:
            electrons = x[:, :self.L] if self.blocks == 1 else x[:, self.L:2 * self.L] + 2 * x[:, :self.L]
        idx = np.empty((len(x), len(self.order)), np.int64)
        for k, (i, kind) in enumerate(zip(self.order, self.kinds)):
            i = i % self.L
            idx[:, k] = (electrons[:, i] if kind == "electron" else phonons[:, i] if kind in ("phonon", "boson")
                         else electrons[:, i] + self.de * phonons[:, i])
        o = x[:, self.columns].astype(np.float32)                       # exact: far fewer than 2^24 pairs
        inv = np.sum((o @ self.G) * o, axis=1) if self.blocks else np.zeros(len(x))
        return idx, 1.0 - 2.0 * (np.rint(inv).astype(np.int64) % 2)

    def to_netket(self, idx, dtype=np.int8) -> np.ndarray:
        idx = np.asarray(idx)
        x = np.zeros((len(idx), (self.blocks + 1) * self.L), dtype=dtype)
        for k, (i, kind) in enumerate(zip(self.order, self.kinds)):
            i, v = i % self.L, idx[:, k]
            if kind != "electron":
                x[:, self.blocks * self.L + i] = v // self.de if kind == "both" else v
            if kind in ("electron", "both"):
                e = v % self.de
                x[:, i] = e // 2 if self.blocks == 2 else e
                if self.blocks == 2:
                    x[:, self.L + i] = e % 2
        return x
