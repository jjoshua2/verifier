"""Pseudopotentials for atoms.py: QMBL's Atom and Molecule rows with ccECP, BFD, Stuttgart or eCEPP potentials.

A core of electrons is replaced by a potential that acts differently on each angular momentum (RULES.md 13.2: Z_A is the valence
charge and each nucleus adds its potential):

    V = sum_i sum_A [ U_loc(r_iA) + sum_l U_l(r_iA) sum_m |l m><l m| ],      U(r) = sum_k c_k r^p_k exp(-a_k r^2)

with the tables that pyscf ships and the authors' tables of eCEPP (ecp_tables/tables.json, copied by ecp_tables/make.py; no pyscf is
needed to score). The
projector is an integral over the directions of one electron at fixed distance:

    (U_l |l><l| psi)(x) / psi(x) = (2 l + 1) U_l(r) / (4 pi) * integral P_l(cos angle) psi(x') / psi(x) dOmega'.

The verifier replaces it by a sum over the points of a rule turned at random: the average over all turns of any rule is the integral,
so the local energy has no error on average whatever psi is (no locality approximation; it is not used here). The turns come
from a hash of the configuration and the seed, so a repeated evaluation returns the same number. For one configuration a turn gives
one random estimate, not the integral. What is right is the mean over independent uniform turns, which the hash stands in for, so the
energy of a finite run is an estimate with an error bar like any other. The first measurement uses the 12 corners of an icosahedron,
the second the 26 points of an octahedral rule, with other turns. An electron and an atom with (2 l + 1) |U_l(r)| below 1e-10 hartree
for every l are left out; what they would add is that number times the mean of |psi(x') / psi(x)|.

eCEPP rows with core polarization add the energy of each core in the field of all other charges (Mueller, Flesch and Meyer 1984),
which couples the electrons in pairs. d_i is the vector from the core to electron i, D_B the one to another nucleus:

    V = -1/2 sum_A alpha_A |F_A|^2,    F_A = sum_i d_i / |d_i|^3 (1 - exp(-|d_i|^2 / w_A^2))^2 - sum_{B != A} Z_B D_B / |D_B|^3.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Callable

import numpy as np

from . import molecule as MOL

FILE = Path(__file__).parent / "ecp_tables" / "tables.json"
SETS = (("bfd", "BFD ECP (Burkatzki, Filippi and Dolg), from PySCF"), ("ccecp", "ccECP (Annaberdiyev et al.), from PySCF"),
        ("ccecp", "ccECP (Annaberdiyev et al.)"),
        ("stuttgart", "Stuttgart ECP (semi-empirical for Li, Be, Na, Mg; ab initio otherwise), core-polarization term omitted, "
                      "from PySCF"))
ECEPP = re.compile(r"eCEPP \(Trail and Needs\) (?:(?P<polar>with its core-polarization term, parameters from the SI of J\. Chem\. Phys\. 146, "
                   r"204107)|without its core-polarization term \(the paper's eCEPP\*\))(?:; on (?P<on>[A-Z][a-z]?) only, H all-electron)?")
SMALL = 1e-10


@dataclass(frozen=True)
class PseudoMolecule(MOL.Molecule):
    """A Molecule with valence charges; `potentials` holds (atom index, table) for each atom with a pseudopotential."""
    potentials: tuple = ()
    all_electron: tuple = ()          # element charges before the cores were taken off
    salt: int = 0
    second: bool = False


@lru_cache(maxsize=None)
def tables() -> dict:
    return json.loads(FILE.read_text())


def assignment(p: dict, elements: list) -> dict:
    """{element: table} of an instance's `variant`. Every wording QMBL uses is matched as a whole; any other is refused."""
    v, note = p["variant"], p.get("variant_note")
    present, name, on, polar = set(elements), None, None, True
    if v == "ccecp" and note == "ccECP on the second-row atoms (Na-Ar) only; first-row atoms and H all-electron":
        name, on = "ccecp", present & set("Na Mg Al Si P S Cl Ar".split())
        if present - on - set("H He Li Be B C N O F Ne".split()):
            on = None
    elif note is None and (m := re.fullmatch(r"ccecp \(([A-Z][a-z]?(?:, [A-Z][a-z]?)*); H all-electron\)", v)):
        name, on = "ccecp", set(m[1].split(", ")) & present
        if present - on - {"H"}:
            on = None
    elif note is None and (m := ECEPP.fullmatch(v)):
        name, polar = "ecepp", m["polar"] is not None
        on = present if m["on"] is None and len(present) == 1 else {m["on"]} if present == {m["on"], "H"} else None
    elif note is None:
        for key, words in SETS:
            rest = v[len(words):] if v.startswith(words) else None
            if rest == "" and len(present) == 1:
                name, on = key, present
            elif rest and (m := re.fullmatch(r"(?:;)? on ([A-Z][a-z]?) only(?: \(\[(?:He|Ne)\] core\))?, ([A-Z][a-z]?) all-electron", rest)):
                name, on = key, {m[1]} if present == {m[1], m[2]} else None
            elif rest and (m := re.fullmatch(r" on ([A-Z][a-z]?) \(\[Ne\] core\) and on ([A-Z][a-z]?) \(\[He\] core\)", rest)):
                name, on = key, {m[1], m[2]} if present == {m[1], m[2]} else None
            if name:
                break
    if not on:
        raise ValueError(f"pseudopotential {v!r}{'' if note is None else ' (' + str(note) + ')'} on {sorted(present)} is not known "
                         "to this verifier")
    missing = on - set(tables()[name])
    if missing:
        raise ValueError(f"no {name} table for {sorted(missing)}")
    return {e: {k: t for k, t in tables()[name][e].items() if polar or k != "polarization"} for e in on}


# ------------------------------------------------------------------ rules on the sphere

def rule(second: bool) -> tuple[np.ndarray, np.ndarray]:
    """(points, weights that sum to 1): the 12 corners of an icosahedron (exact to degree 5) or the octahedral rule with 26 points
    (degree 7)."""
    if not second:
        g = (1 + math.sqrt(5)) / 2
        q = np.array([np.roll([0.0, s, t * g], k) for k in range(3) for s in (-1, 1) for t in (-1, 1)])
        return q / np.linalg.norm(q, axis=1, keepdims=True), np.full(12, 1 / 12)
    grid = np.array(np.meshgrid(*([-1, 0, 1],) * 3, indexing="ij"), float).reshape(3, -1).T
    n = np.sum(np.abs(grid), axis=1)
    q, n = grid[n > 0], n[n > 0]
    return q / np.linalg.norm(q, axis=1, keepdims=True), np.choose(n.astype(int) - 1, [1 / 21, 4 / 105, 27 / 840])


def turns(mol: PseudoMolecule, x):
    """(batch, N, atoms with a potential, 3, 3) random rotations from a hash of the bits of each configuration and the seed."""
    import jax
    import jax.numpy as jnp
    bits = jax.lax.bitcast_convert_type(x.astype(jnp.float64), jnp.uint64)
    odd = jnp.asarray(np.random.default_rng([mol.salt, 0xEC9]).integers(0, 2 ** 63, x.shape[1], dtype=np.uint64) * 2 + 1)
    h = jnp.sum((bits ^ (bits >> jnp.uint64(29))) * odd, axis=1, dtype=jnp.uint64)
    q = jax.vmap(lambda k: jax.random.normal(jax.random.PRNGKey(k), (mol.n, len(mol.potentials), 4), jnp.float64))(
        (h ^ (h >> jnp.uint64(32))) & jnp.uint64(2 ** 62 - 1))
    a, b, c, d = jnp.moveaxis(q / jnp.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    rows = [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]]
    return jnp.stack([jnp.stack(r, -1) for r in rows], -2)


# ------------------------------------------------------------------ energies

def _radial(terms: list, r, xp):
    out = xp.zeros_like(r)
    for p, a, c in terms:
        out = out + c * r ** p * xp.exp(-a * r * r)
    return out


def channels(mol: PseudoMolecule) -> list:
    """The angular momenta that some potential singles out."""
    ls = sorted({int(l) for _, t in mol.potentials for l in t["channels"] if l != "local"})
    if ls and ls[-1] > 3:
        raise ValueError(f"a potential with a channel of angular momentum {ls[-1]}. This verifier projects up to 3")
    return ls


def local_fn(mol: PseudoMolecule) -> Callable:
    """Batched x -> sum of the local parts and of the core polarization."""
    import jax.numpy as jnp

    def f(x):
        r, e = x.reshape(-1, mol.n, 3), 0.0
        for a, t in mol.potentials:
            v = r - jnp.asarray(mol.atoms[a])
            d = jnp.linalg.norm(v, axis=-1)
            e = e + jnp.sum(_radial(t["channels"]["local"], d, jnp), axis=1)
            if "polarization" in t:
                alpha, w = t["polarization"]
                F = jnp.sum(v * (jnp.expm1(-(d / w) ** 2) ** 2 / d ** 3)[..., None], axis=1) - jnp.asarray(ion_field(mol, a))
                e = e - alpha / 2 * jnp.sum(F * F, axis=1)
        return e
    return f


def ion_field(mol: PseudoMolecule, a: int) -> np.ndarray:
    """sum over the other nuclei B of Z_B D_B / |D_B|^3 at nucleus a."""
    d = np.delete(mol.atoms, a, axis=0) - mol.atoms[a]
    return np.sum(np.delete(mol.charges, a)[:, None] * d / np.linalg.norm(d, axis=1, keepdims=True) ** 3, axis=0)


def nonlocal_fn(mol: PseudoMolecule, lp: Callable) -> Callable:
    """(x, rotations) -> the projector terms, complex. The (electron, atom) pairs of a batch are sorted by the size of their term
    and handled in blocks; blocks without a term above SMALL are skipped."""
    import jax
    import jax.numpy as jnp
    q, w = (jnp.asarray(v) for v in rule(mol.second))
    ls, K, A = channels(mol), len(q), len(mol.potentials)
    where = jnp.asarray(np.array([mol.atoms[a] for a, _ in mol.potentials]))

    def f(x, rot):
        B, n = x.shape[0], mol.n
        r = x.reshape(B, n, 3)
        d = r[:, :, None] - where                                              # (B, n, A, 3)
        s = jnp.linalg.norm(d, axis=-1)
        U = jnp.stack([jnp.stack([(2 * l + 1) * _radial(t["channels"].get(str(l), []), s[:, :, k], jnp)
                                  for k, (_, t) in enumerate(mol.potentials)], -1) for l in ls], -1)      # (B, n, A, channels)
        T = B * n * A
        size = jnp.max(jnp.abs(U), -1).reshape(T)
        order = jnp.argsort(-size)
        M = max(1, -(-T // 24))
        order = jnp.concatenate([order, jnp.full(-T % M, order[-1])]).reshape(-1, M)
        fresh = (jnp.arange(order.size) < T).reshape(-1, M)
        base = lp(x)

        def block(idx):
            b, i, a = idx // (n * A), (idx // A) % n, idx % A
            u = d[b, i, a] / s[b, i, a][:, None]
            v = jnp.einsum("tij,kj->tki", rot[b, i, a], q)                       # new directions (M, K, 3)
            new = where[a][:, None] + s[b, i, a][:, None, None] * v
            y = jnp.repeat(r[b][:, None], K, axis=1)                             # (M, K, n, 3)
            y = y.at[jnp.arange(M)[:, None], jnp.arange(K)[None], i[:, None]].set(new)
            ratio = jnp.exp(lp(y.reshape(M * K, -1)).reshape(M, K) - base[b][:, None])
            c = jnp.einsum("tki,ti->tk", v, u)
            P = jnp.stack([jnp.ones_like(c) if l == 0 else c if l == 1 else (3 * c * c - 1) / 2 if l == 2 else
                           (5 * c ** 3 - 3 * c) / 2 for l in ls], -1)
            return jnp.einsum("k,tk,tkl,tl->t", w, ratio, P, U[b, i, a]).astype(jnp.complex128)

        def step(e, at):
            idx, ok = at
            val = jax.lax.cond(size[idx[0]] > SMALL, block, lambda _: jnp.zeros(M, jnp.complex128), idx)
            return e.at[idx // (n * A)].add(jnp.where(ok & (size[idx] > SMALL), val, 0)), None
        e, _ = jax.lax.scan(step, jnp.zeros(B, jnp.complex128), (order, fresh))
        return e
    return f


def energy_fn(mol: PseudoMolecule, lp: Callable) -> Callable:
    """Batched x -> all pseudopotential terms, complex."""
    loc, non = local_fn(mol), nonlocal_fn(mol, lp)
    return lambda x: loc(x) + non(x, turns(mol, x))


def mismatch(a: complex, b: complex) -> float:
    """|a - b| relative to b, or infinity if the size of a, b or a - b is not a finite number: max(0, nan) is 0 in Python, and
    a finite number over a size that overflowed is 0."""
    with np.errstate(over="ignore", invalid="ignore"):
        ours, size, gap = (float(np.abs(np.complex128(v))) for v in (a, b, np.complex128(a) - b))
    return gap / max(1.0, size) if all(map(math.isfinite, (ours, size, gap))) else math.inf


def gate(mol: PseudoMolecule, lp: Callable, x: np.ndarray, rtol: float = 1e-8) -> dict:
    """The compiled terms against plain loops over electrons, atoms, points and channels, on the same turns."""
    import jax
    import jax.numpy as jnp
    x = np.asarray(x)[:4]
    rot = np.asarray(turns(mol, jnp.asarray(x)))
    ours = np.asarray(jax.jit(lambda y: energy_fn(mol, lp)(y))(jnp.asarray(x)))
    q, w = rule(mol.second)
    legendre = np.polynomial.legendre.legval
    worst = 0.0
    for b, y in enumerate(x):
        r, base = y.reshape(mol.n, 3), complex(np.asarray(lp(jnp.asarray(y[None])))[0])
        moved, weight, e = [], [], 0.0
        for a, t in mol.potentials:
            if "polarization" in t:                                            # pair by pair
                alpha, wide = t["polarization"]
                pulls = [(d := r[i] - mol.atoms[a]) * (1 - math.exp(-(d @ d) / wide ** 2)) ** 2 / (d @ d) ** 1.5 for i in range(mol.n)]
                pulls += [-z * (d := where - mol.atoms[a]) / (d @ d) ** 1.5 for k, (where, z) in enumerate(zip(mol.atoms, mol.charges)) if k != a]
                e -= alpha / 2 * sum(float(one @ two) for one in pulls for two in pulls)
        for i in range(mol.n):
            for k, (a, t) in enumerate(mol.potentials):
                d = r[i] - mol.atoms[a]
                s = float(np.linalg.norm(d))
                U = {l: sum(c * s ** p * math.exp(-z * s * s) for p, z, c in terms) for l, terms in t["channels"].items()}
                e += U.pop("local")
                if max((abs((2 * int(l) + 1) * u) for l, u in U.items()), default=0.0) <= SMALL:
                    continue
                for point, wk in zip(q, w):
                    v = rot[b, i, k] @ point
                    z = r.copy()
                    z[i] = mol.atoms[a] + s * v
                    moved.append(z.reshape(-1))
                    weight.append(wk * sum((2 * int(l) + 1) * u * legendre(v @ d / s, [0] * int(l) + [1]) for l, u in U.items()))
        if moved:
            y2 = np.array(moved)
            l2 = np.concatenate([np.asarray(lp(jnp.asarray(y2[j:j + 256]))) for j in range(0, len(y2), 256)])
            e = e + np.sum(np.array(weight) * np.exp(l2 - base))
        worst = max(worst, mismatch(ours[b], e))
    return {"name": "pseudopotential", "value": float(worst), "pass": bool(worst <= rtol),
            "detail": f"pseudopotential energy on {len(x)} samples vs plain loops over {len(q)} directions per electron and atom"}


# ------------------------------------------------------------------ floor

def atom_levels(charge: float, table: dict | None, n: int, share: float, fields: int = 1) -> float:
    """The sum of the n lowest levels of -1/2 lap + v / share for one atom's v, from three-point differences on 20,000 radii,
    lowered by 0.2 percent. The levels are numbers from a grid, not bounds from a proof: the margin is over 100 times their error
    on hydrogen's levels (below 1e-5). A core polarization counts `fields` times."""
    if n == 0:
        return 0.0
    from scipy.linalg import eigh_tridiagonal
    z = charge / share
    r = np.arange(1, 20001) * (120.0 / z / 20000)
    ch = table["channels"] if table else {"local": []}
    levels, polar = [], 0.0
    if table and "polarization" in table:
        alpha, w = table["polarization"]
        polar = -alpha / 2 * fields * (1 - np.exp(-(r / w) ** 2)) ** 4 / r ** 4
    for l in range(5):
        v = (-charge / r + polar + _radial(ch["local"], r, np) + _radial(ch.get(str(l), []), r, np)) / share + l * (l + 1) / (2 * r * r)
        h = r[0]
        e = eigh_tridiagonal(1 / h ** 2 + v, np.full(len(r) - 1, -0.5 / h ** 2), eigvals_only=True, select="i", select_range=(0, 5))
        levels += [min(x, 0.0) for x in e for _ in range(2 * l + 1)]
    s = float(np.sum(np.sort(levels)[:n]))
    return s - 2e-3 * abs(s)


def floor(mol: PseudoMolecule) -> float:
    """atoms.floor with pseudopotentials: independent electrons, whose Hamiltonian is the average, with weights Z_A / Z, of atoms
    with the whole potential v_A Z / Z_A. The sum of the lowest levels is concave, so the average of the atoms' sums is a bound.
    The core polarization couples the electrons. A sum of m fields has |F_1 + ... + F_m|^2 <= m (|F_1|^2 + ... + |F_m|^2), so m times
    the terms of single electrons and of the ions, with m = electrons + 1 (electrons in an atom), is below it."""
    total, tab, m = float(mol.charges.sum()), dict(mol.potentials), mol.n + (len(mol.charges) > 1)
    e = sum(z / total * atom_levels(z, tab.get(a), k, z / total, m) for a, z in enumerate(mol.charges) for k in (mol.n_up, mol.n_dn))
    e -= sum(t["polarization"][0] / 2 * m * float(np.sum(ion_field(mol, a) ** 2)) for a, t in tab.items() if "polarization" in t)
    return e + MOL.nuclear_repulsion(mol)
