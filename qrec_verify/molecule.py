"""Hydrogen chains and sheets in continuous space (v1.10): QMBL track 3 with `basis: none`.

Ported from qrec-verifier v2.1 (its molecule.py and molecular_score.py) into the public line's continuous-space
path, next to the electron gas (continuum.py), with the same state interface: a state is a function of the electron
positions, x of shape (batch, N * 3), Cartesian coordinates in bohr, the N_up spin-up electrons first; it returns
log psi (complex or real) or a pair (sign, log|psi|). The verifier builds everything else itself.

Hamiltonian (QMBL RULES.md 13.1-13.2; DATA.md: total energy in hartree, nuclear repulsion included, per atom = E / N):

    H = -1/2 sum_i lap_i - sum_{i, I} 1 / |r_i - R_I| + sum_{i < j} 1 / |r_i - r_j| + sum_{I < J} 1 / |R_I - R_J|

with point protons of charge 1 and no pseudopotential. Geometry as the Gaussian-basis instances (chem.atoms, DATA.md's
order): `chain` = N protons at (0, 0, I R), I = 0 .. N-1; `sheet` (model Hsheet, lattice square) = L x L protons at
(i R, j R, 0), atom I = i L + j. R in bohr (params.R). Neutral: N_up and N_dn from params (default ceil(N/2),
floor(N/2)). Open boundary only: every `basis: none` instance of QMBL is a finite molecule (boundary O); a periodic
cell would need the Ewald sum of continuum.py with protons, which no instance asks for yet, so it is refused.

Local energy: the potential by this module's own pair sums (JAX), the kinetic energy -1/2 (lap log psi +
(grad log psi)^2) by the forward Laplacian (continuum.py's vendored fwdlap), never by the submitter's code.

Sampler (qrec-verifier v2.1's settings): all-electron Gaussian Metropolis moves from the verifier's own starts (each
electron on a proton, spins alternating by sublattice, plus a Gaussian of width 0.5 bohr), the step tuned to an acceptance of
0.5 during the first 80 % of the burn-in and then frozen; 50 moves between recorded samples. Chains: 4096 on a GPU
(qrec-verifier v2.1's count), 512 on CPU (`CHAINS`); the card's sampler description and `device` say which ran.

Gates on every score (physics_gates on the card):
  - coulomb: the JAX potential on the verifier's own samples against pyscf's point-charge Coulomb sum
    (gto.mole.energy_nuc with the protons at +1 and the electrons at -1; an independent code), and the nuclear
    repulsion against pyscf's Mole.energy_nuc; numpy pair sums if pyscf is not installed (requirements-chem.txt);
  - kinetic_paths: the measurement's Laplacian against finite differences of psi on 256 samples spread over the
    measurement (v1.14: a state can define its own derivatives; up to v1.13 the forward Laplacian against
    jax.hessian on 8 samples): each sample within 1e-3 relative and the means within 0.1 of the error bar
    (v1.14.1; v1.14 asked 1e-5 on each sample, which finite differences near a node of psi miss);
  - kinetic_estimators: the mean of -1/2 (lap log psi + (grad log psi)^2) against the mean of 1/2 |grad log psi|^2
    (integration by parts; z < 3 passes, z >= 5 fails), on every sample;
  - antisymmetry: log psi after swapping two electrons of the same spin = log psi + i pi;
  - continuity (v1.11): psi has no jump along straight paths of one electron through the molecule (continuum.py's
    continuity_gates; a sign change where |psi| is not zero hides kinetic energy from every estimator);
  - gradient (v1.14): the slope of psi / max|psi| on those paths times 1 bohr stays below 1e3 (a smooth narrow step);
  - decay: log|psi| falls as one electron moves 20, 40, 80 bohr beyond the molecule (a normalisable state).
Exact references (tests/test_continuum.py, tests/test_physics.py): the hydrogen atom's 1s state has E_loc = -1/2 at
every point; H2 at R = 1.4 bohr has E = -1.1744757142204434 (K. Pachucki, PRA 82, 032509 (2010), Table 4), a floor no
state may go below; the two-electron FCI wave function of H2 in cc-pVDZ scores pyscf's FCI energy, and RHF
determinants of chains score pyscf's RHF energies (the known state, `rhf_check`).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

H_ATOM_EXACT = -0.5
H2_EXACT = {1.4: -1.1744757142204434}          # Pachucki 2010, Table 4 (Born-Oppenheimer, nuclear repulsion included)

MOLECULE = dict(n_chains=None, n_burn=4000, thin=50, block=16, min_samples=2 ** 20, target_acc=0.5,
                start_width=0.5, max_step=2.0)
CHAINS = {"gpu": 4096, "cpu": 512}  # n_chains=None: by JAX's default backend
KINETIC_PATHS_RTOL = 1e-8
KINETIC_Z_FAIL = 5.0


def default_chains() -> int:
    """The number of Markov chains when none is given: CHAINS by JAX's default backend."""
    import jax
    return CHAINS["gpu"] if jax.default_backend() == "gpu" else CHAINS["cpu"]


def is_continuum_hydrogen(inst: dict) -> bool:
    """A hydrogen chain or sheet in continuous space (basis 'none')."""
    return inst.get("model") in ("Hchain", "Hsheet") and \
        str((inst.get("params") or {}).get("basis", "none")).lower() == "none"


@dataclass(frozen=True)
class Molecule:
    atoms: np.ndarray          # (n_atoms, 3) bohr
    charges: np.ndarray        # (n_atoms,)
    n_up: int
    n_dn: int
    dim: int = 3

    @property
    def n(self) -> int:
        return self.n_up + self.n_dn


def atoms_of(model: str, lattice: str, n_atoms: int, R: float) -> np.ndarray:
    """DATA.md's geometry (the same as chem.atoms for the Gaussian-basis instances)."""
    if model == "Hchain" and lattice == "chain":
        return np.array([[0.0, 0.0, i * R] for i in range(n_atoms)])
    if model == "Hsheet" and lattice == "square":
        L = int(round(math.sqrt(n_atoms)))
        if L * L != n_atoms:
            raise ValueError(f"a square sheet needs N = L x L atoms, got {n_atoms}")
        return np.array([[i * R, j * R, 0.0] for i in range(L) for j in range(L)])
    raise ValueError(f"hydrogen geometry {model}/{lattice} is not supported")


def molecule_of(inst: dict) -> Molecule:
    if not is_continuum_hydrogen(inst):
        raise ValueError(f"{inst.get('instance_id')}: not a hydrogen chain or sheet in continuous space (basis none)")
    if inst.get("boundary", "O") != "O":
        raise ValueError(f"{inst.get('instance_id')}: periodic hydrogen cells in continuous space are not built by "
                         "this verifier (no QMBL instance has one; it would need the Ewald sum of continuum.py with "
                         "protons); only open chains and sheets are")
    p = inst["params"]
    n_at = int(inst["n_sites"])
    atoms = atoms_of(inst["model"], inst["lattice"], n_at, float(p["R"]))
    n_up = int(p.get("N_up", (n_at + 1) // 2))
    n_dn = int(p.get("N_dn", n_at // 2))
    if n_up + n_dn != n_at:
        raise ValueError(f"N_up + N_dn = {n_up + n_dn}, but the neutral molecule has {n_at} electrons")
    return Molecule(atoms, np.ones(n_at), n_up, n_dn)


def small_instance(spec: str) -> dict:
    """'h1' = the hydrogen atom (one up electron); 'h2:<R>' = H2 at R bohr; 'hN:<R>' = an N-atom chain."""
    import re
    m = re.fullmatch(r"h(\d+)(?::(\d+(?:\.\d+)?))?", spec)
    if not m:
        raise ValueError(f"unknown small molecule {spec!r} (h1, h2:<R>, hN:<R>)")
    n, R = int(m.group(1)), float(m.group(2) or 1.0)
    return {"instance_id": spec, "model": "Hchain", "lattice": "chain", "n_sites": n, "boundary": "O",
            "params": {"N_up": (n + 1) // 2, "N_dn": n // 2, "R": R, "basis": "none"}, "rows": []}


# ------------------------------------------------------------------ the potential

def nuclear_repulsion(mol: Molecule) -> float:
    e = 0.0
    for I in range(len(mol.atoms)):
        for J in range(I + 1, len(mol.atoms)):
            e += mol.charges[I] * mol.charges[J] / float(np.linalg.norm(mol.atoms[I] - mol.atoms[J]))
    return e


def potential_np(r: np.ndarray, mol: Molecule) -> float:
    """Coulomb energy of one configuration r (N, 3), term by term (numpy)."""
    e = nuclear_repulsion(mol)
    for i in range(len(r)):
        for I in range(len(mol.atoms)):
            e -= mol.charges[I] / float(np.linalg.norm(r[i] - mol.atoms[I]))
        for j in range(i + 1, len(r)):
            e += 1.0 / float(np.linalg.norm(r[i] - r[j]))
    return e


def potential_fn(mol: Molecule) -> Callable:
    """JAX: one configuration x (N * 3,) -> Coulomb energy (hartree), nuclear repulsion included."""
    import jax.numpy as jnp
    atoms, Z = jnp.asarray(mol.atoms), jnp.asarray(mol.charges)
    e_nn = nuclear_repulsion(mol)
    iu = np.triu_indices(mol.n, 1)

    def energy(x):
        r = x.reshape(mol.n, 3)
        ea = -jnp.sum(Z[None, :] / jnp.linalg.norm(r[:, None, :] - atoms[None, :, :], axis=-1))
        ee = jnp.sum(1.0 / jnp.linalg.norm(r[iu[0]] - r[iu[1]], axis=-1)) if len(iu[0]) else 0.0
        return ea + ee + e_nn
    return energy


def coulomb_gate(mol: Molecule, x: np.ndarray, rtol: float = 1e-10) -> dict:
    """The verifier's potential on configurations x (batch, N * 3) against pyscf's point-charge sum (protons +1,
    electrons -1), and the nuclear repulsion against pyscf's Mole.energy_nuc; numpy pair sums without pyscf."""
    import jax
    import jax.numpy as jnp
    v = np.asarray(jax.vmap(potential_fn(mol))(jnp.asarray(x)))
    e_nn = nuclear_repulsion(mol)
    try:
        from pyscf import gto
        pm = gto.M(atom=[("H", tuple(a)) for a in mol.atoms], unit="Bohr", basis="sto-3g",
                   spin=mol.n_up - mol.n_dn, verbose=0)
        ref_nn = float(pm.energy_nuc())
        charges = np.concatenate([mol.charges, -np.ones(mol.n)])
        ref = np.array([float(gto.mole.energy_nuc(pm, charges, np.concatenate([mol.atoms, xx.reshape(mol.n, 3)])))
                        for xx in np.asarray(x)])
        how = "pyscf point charges (gto.mole.energy_nuc)"
    except ImportError:
        ref_nn = e_nn
        ref = np.array([potential_np(xx.reshape(mol.n, 3), mol) for xx in np.asarray(x)])
        how = "numpy pair sums (pyscf not installed)"
    diff = max(float(np.max(np.abs(v - ref) / np.maximum(1.0, np.abs(ref)))), abs(e_nn - ref_nn) / max(1.0, ref_nn))
    return {"name": "coulomb", "value": diff, "pass": bool(diff <= rtol),
            "detail": f"potential on {len(ref)} samples and the nuclear repulsion {e_nn:.12f} vs {how}"}


# ------------------------------------------------------------------ the kinetic energy

def kinetic_parts_fn(logpsi_single: Callable, ncoord: int, method: str = "fwdlap") -> Callable:
    """One configuration -> (T_lap, T_grad): T_lap = -1/2 (lap log psi + (grad log psi)^2) (complex; its real part is
    the local kinetic energy) and T_grad = 1/2 |grad log psi|^2 (real). Forward Laplacian (continuum.py's fwdlap) or
    jax.hessian (method 'hessian', the cross-check)."""
    import jax
    import jax.numpy as jnp

    def reim(x):
        v = logpsi_single(x)
        return jnp.stack([jnp.real(v), jnp.imag(v)])

    if method == "fwdlap":
        from ._vendor import fwdlap

        def parts(x):
            eye = jnp.eye(ncoord, dtype=x.dtype)
            zero = fwdlap.zero_tangent_from_primal(x)
            _, jac, lap = fwdlap.lap(reim, (x,), (eye,), (zero,))
            g = jac[:, 0] + 1j * jac[:, 1]
            return -0.5 * (lap[0] + 1j * lap[1] + jnp.sum(g * g)), 0.5 * jnp.sum(jnp.abs(g) ** 2)
        return parts

    def parts(x):
        g = jax.jacfwd(reim)(x)
        h = jax.hessian(reim)(x)
        gc = g[0] + 1j * g[1]
        return -0.5 * (jnp.trace(h[0]) + 1j * jnp.trace(h[1]) + jnp.sum(gc * gc)), 0.5 * jnp.sum(jnp.abs(gc) ** 2)
    return parts


FD_STEP_BOHR = 1e-4                  # (v1.12) step of the finite-difference Laplacian (method 'fdpsi')


def kinetic_parts_batched(lp: Callable, ncoord: int, method: str = "fwdlap",
                          h: float | Callable = FD_STEP_BOHR) -> Callable:
    """Batched x (batch, ncoord) -> (T_lap complex, T_grad real) from a batched log psi lp(x) -> (batch,) complex.

    - 'fwdlap', 'hessian': forward mode per configuration (kinetic_parts_fn under vmap), for states the scorer
      traced itself (its own known states, QMBL_ISOLATE=0);
    - 'revrev' (v1.12): reverse over reverse, the trace of every row's Hessian column by column, from the gradient
      of the summed log psi (rows are independent). Exported states (isolate.py) have no forward mode and no vmap;
      this needs neither;
    - 'fdpsi' (v1.12): the second measurement's kinetic energy, -1/2 lap psi / psi by central differences of psi
      itself, step h: sum_j [psi(x + h e_j) + psi(x - h e_j) - 2 psi(x)] / (h^2 psi(x)), from log psi values alone
      (nothing shared with 'revrev'). psi is smooth through its nodes, where log psi is not, so the error, O(h^2)
      in psi's fourth derivative over psi, stays finite in the |psi|^2-weighted mean; T_grad from the exact
      reverse-mode gradient. h may be a function of x giving each configuration its own step (v1.15)."""
    import jax
    import jax.numpy as jnp
    if method in ("fwdlap", "hessian"):
        single = lambda x: lp(x[None])[0]                 # noqa: E731
        return jax.vmap(kinetic_parts_fn(single, ncoord, method))

    def grads(y):
        ones = jnp.ones(y.shape[0])
        _, pr = jax.vjp(lambda z: jnp.real(lp(z)), y)
        _, pi = jax.vjp(lambda z: jnp.imag(lp(z)), y)
        return pr(ones)[0], pi(ones)[0]

    def finish(gr, gi, lr, li):
        g = gr + 1j * gi
        return -0.5 * (lr + 1j * li + jnp.sum(g * g, -1)), 0.5 * jnp.sum(gr ** 2 + gi ** 2, -1)

    if method == "revrev" and getattr(lp, "laplacian", None) is not None:
        # The same trace from the state's second export, many directions at a time (isolate.SecondDerivatives)
        def parts(x):
            h, g = lp.laplacian(x)
            return finish(jnp.real(g), jnp.imag(g), jnp.real(h), jnp.imag(h))
        return parts
    if method == "revrev":
        def parts(x):
            (gr, gi), pull = jax.vjp(grads, x)
            z = jnp.zeros_like(x)

            def body(j, acc):
                e = z.at[:, j].set(1.0)
                return acc[0] + pull((e, z))[0][:, j], acc[1] + pull((z, e))[0][:, j]
            lr, li = jax.lax.fori_loop(0, ncoord, body, (jnp.zeros(x.shape[0]), jnp.zeros(x.shape[0])))
            return finish(gr, gi, lr, li)
        return parts
    if method == "fdpsi":
        def parts(x):
            gr, gi = grads(x)
            l0 = lp(x)
            step = h(x) if callable(h) else h

            def body(j, acc):
                dx = jnp.zeros_like(x).at[:, j].set(step)
                return acc + jnp.exp(lp(x + dx) - l0) + jnp.exp(lp(x - dx) - l0) - 2.0
            s = jax.lax.fori_loop(0, ncoord, body, jnp.zeros(x.shape[0], jnp.complex128))
            return -0.5 * s / step ** 2, 0.5 * jnp.sum(gr ** 2 + gi ** 2, -1)
        return parts
    raise ValueError(f"unknown kinetic method {method!r}")


def kinetic_methods(model, second: bool = False) -> tuple[str, str]:
    """(v1.12) The Laplacian of a measurement and its cross-check: exported states (isolate.py) 'revrev', the
    second measurement 'fdpsi'; states the scorer traced itself 'fwdlap', the second 'hessian'."""
    exported = bool(getattr(model, "exported", False))
    pair = ("revrev", "fdpsi") if exported else ("fwdlap", "hessian")
    return (pair[1], pair[0]) if second else pair


def local_energy_fn(model, variables, mol: Molecule, method: str = "fwdlap", h: float = FD_STEP_BOHR) -> Callable:
    """Batched x (batch, N * 3) -> (E_loc complex, T_lap complex, T_grad real)."""
    import jax
    from .continuum import logpsi_fn
    kin = kinetic_parts_batched(logpsi_fn(model, variables), mol.n * 3, method, h)
    pot = jax.vmap(potential_fn(mol))

    def f(x):
        tl, tg = kin(x)
        return tl + pot(x), tl, tg
    return f


# ------------------------------------------------------------------ state gates

def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def start_positions(rng: np.random.Generator, mol: Molecule, n_conf: int, width: float) -> np.ndarray:
    """Each electron on a proton, plus a Gaussian of the given width. The spins alternate on the chain or sheet (the
    up electrons on the protons of one sublattice, by i + j parity in nearest-neighbour units, the down electrons on
    the other), shuffled within each sublattice per configuration. A random permutation over all protons (v1.10 before
    2026-11-12) puts same-spin electrons on both atoms of a bond: |psi|^2 there is tiny, the Slater matrices of long
    chains reach condition numbers of 1e15 (H102), and chains of a short-step sampler stay there through the burn-in."""
    sites = np.repeat(np.arange(len(mol.atoms)), np.round(mol.charges).astype(int))
    if len(mol.atoms) > 1:
        d = np.linalg.norm(mol.atoms[:, None] - mol.atoms[None], axis=-1)
        nn = d[d > 1e-9].min()
        parity = np.round(mol.atoms.sum(axis=1) / nn).astype(int) % 2
    else:
        parity = np.zeros(1, int)
    out = np.empty((n_conf, mol.n, 3))
    for c in range(n_conf):
        p = rng.permutation(len(sites))
        p = np.r_[p[parity[sites[p]] == 0], p[parity[sites[p]] == 1]]   # sublattice A first: the up electrons
        out[c] = mol.atoms[sites[p[np.arange(mol.n) % len(sites)]]] + width * rng.standard_normal((mol.n, 3))
    return out.reshape(n_conf, -1)


def antisymmetry_gate(lp: Callable, n_up: int, n: int, dim: int, x: np.ndarray, base: np.ndarray, rng,
                      tol: float = 1e-6) -> dict:
    """log psi + i pi after swapping two electrons of the same spin: every adjacent pair and four random ones."""
    pairs = []
    for lo, hi in ((0, n_up), (n_up, n)):
        if hi - lo >= 2:
            pairs += [(i, i + 1) for i in range(lo, hi - 1)]
            pairs += [tuple(rng.choice(np.arange(lo, hi), 2, replace=False)) for _ in range(4)]
    worst = 0.0
    for i, j in pairs:
        y = x.reshape(len(x), n, dim).copy()
        y[:, [i, j]] = y[:, [j, i]]
        d = np.asarray(lp(y.reshape(len(x), -1))) - base
        worst = float(np.max([worst, np.max(np.abs(np.real(d))),
                              np.max(np.abs(_wrap_angle(np.imag(d) - np.pi)))]))
    return {"name": "antisymmetry", "value": worst, "pass": bool(np.isfinite(worst) and worst <= tol),
            "detail": f"log psi after swapping two electrons of the same spin = log psi + i pi ({len(pairs)} pairs)"}


def decay_gate(lp: Callable, n: int, dim: int, x: np.ndarray, base: np.ndarray, rng, *, centre: np.ndarray,
               reach: float, distances: tuple, detail: str) -> dict:
    """log|psi| falls strictly as one electron moves to the distances (bohr) beyond reach from the centre."""
    ok, worst_drop = True, float("inf")
    for c in range(min(8, len(x))):
        i = int(rng.integers(n))
        u = rng.standard_normal(dim)
        u /= np.linalg.norm(u)
        vals = [float(np.real(base[c]))]
        for dist in distances:
            y = x[c].reshape(n, dim).copy()
            y[i] = centre + (reach + dist) * u
            vals.append(float(np.real(np.asarray(lp(y.reshape(1, -1)))[0])))
        # strictly falling; -inf (psi underflows, e.g. Gaussian orbitals far out) counts as fallen
        ok &= bool(np.isfinite(vals[0]) and not any(np.isnan(v) or v == np.inf for v in vals) and
                   all(b < a or (a == -np.inf and b == -np.inf) for a, b in zip(vals[:-1], vals[1:])))
        fin = [v for v in vals if np.isfinite(v)]
        if len(fin) >= 2:
            worst_drop = min(worst_drop, float(-np.max(np.diff(fin))))
    return {"name": "decay", "value": worst_drop, "pass": bool(ok), "detail": detail}


def state_gates(lp: Callable, mol: Molecule, x: np.ndarray, seed: int = 0, tol: float = 1e-6) -> list[dict]:
    """Antisymmetry (every adjacent same-spin pair and random pairs) and decay far out, on configurations x."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    base = np.asarray(lp(x))
    centre = mol.atoms.mean(axis=0)
    reach = float(np.max(np.linalg.norm(mol.atoms - centre, axis=1)))
    return [antisymmetry_gate(lp, mol.n_up, mol.n, 3, x, base, rng, tol),
            decay_gate(lp, mol.n, 3, x, base, rng, centre=centre, reach=reach, distances=(20.0, 40.0, 80.0),
                       detail="log|psi| falls as one electron moves 20, 40, 80 bohr beyond the molecule (8 samples)")]


KINETIC_PATHS_RTOL_FD = 1e-3        # (v1.14.1; 1e-5 from v1.12) when one side is the finite-difference Laplacian
KINETIC_PATHS_SAMPLES = 256         # (v1.14) samples of the kinetic_paths gate, spread over the measurement
KINETIC_PATHS_MEAN = 0.1            # (v1.14.1) the two means may differ by this fraction of the measurement's error bar
KINETIC_PATHS_MEAN_FLOOR = 1e-6     # (v1.14.1) plus this, relative to max(1, |mean|): an error bar of 0 (exact states)
_METHOD_NAMES = {"fwdlap": "forward Laplacian", "hessian": "jax.hessian", "revrev": "reverse-over-reverse Hessian trace",
                 "fdpsi": "finite differences of psi"}


def kinetic_name(model, method: str) -> str:
    """What the card calls a kinetic method. An exported state's 'revrev' is another route with isolate.SecondDerivatives"""
    second = getattr(getattr(model, "fn", None), "second", None)
    if method == "revrev" and second is not None:
        return f"forward over reverse, {second.k} directions at a time"
    return _METHOD_NAMES.get(method, method)


def paths_methods(model, method: str) -> tuple[str, str]:
    """(v1.14) The measurement's Laplacian and the one the kinetic_paths gate checks it against: finite differences of
    psi, which use no derivative the state defines (a state can define its own with jax.custom_jvp, and an exported
    state carries them), or, when the measurement takes those, the automatic-differentiation one."""
    return (method, kinetic_methods(model)[0]) if method == "fdpsi" else (method, "fdpsi")


def auto_workers(eloc: Callable, chunk: int, ndof: int, rows: int):
    """The batched local energy eloc compiled for one chunk, and how many chunks to work out at a time: one per CPU core this process
    may use, at most what the rows need, and at most what fits in 60 % of the free memory by XLA's own count of the
    scratch space of a chunk. One where there is no CPU backend or no count. The energies don't depend on the number."""
    import os

    import jax
    import jax.numpy as jnp

    from .rowbatch import free_memory
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if jax.default_backend() != "cpu" or cores < 2 or rows <= chunk or not hasattr(eloc, "lower"):
        return eloc, 1
    compiled = eloc.lower(jax.ShapeDtypeStruct((chunk, ndof), jnp.float64)).compile()
    try:
        need = compiled.memory_analysis().temp_size_in_bytes + compiled.memory_analysis().output_size_in_bytes
        fit = int(0.6 * free_memory() / max(need, 1))
    except (AttributeError, NotImplementedError, OSError, TypeError, ValueError):
        fit = 1
    return (lambda x: compiled(x) if x.shape[0] == chunk else eloc(x)), max(1, min(cores, -(-rows // chunk), fit))


def kinetic_paths(parts_for: Callable, x: np.ndarray, methods: tuple, chunk: int = 64,
                  sigma: float = 0.0, *, unit: float = 1.0, primary: Callable | None = None,
                  recorded: np.ndarray | None = None, capture: dict | None = None,
                  workers: int | str = 1, names: tuple | None = None) -> dict:
    """T_lap of methods[0] and methods[1] on the samples x; parts_for(method) is the batched (E_loc, T_lap, T_grad).
    Two rules (v1.14.1): each sample within rtol (relative to max(1, |T_lap|)), and the two means within
    KINETIC_PATHS_MEAN of sigma, the measurement's error bar on the total energy. Finite differences of psi lose
    digits on samples near a node of psi (up to 2.4e-5 on Open Problems states, 2026-12-17), so the rule on each
    sample is loose; the rule on the mean catches a small shift on every sample, which at low density is many error
    bars below a total kinetic energy under 1 hartree. unit (v1.15): the energy that takes the place of the 1 hartree in
    max(1, |T|), for systems with a scale of their own (the quantum dots' omega)."""
    import jax
    import jax.numpy as jnp
    # Reuse only the compiled callable for immutable HEG exports. Keep
    # both full output signatures, even though this check reads only T_lap.
    # Dropping outputs can change rounding in finite differences.
    names = names or tuple(_METHOD_NAMES[m] for m in methods)
    fa = primary if primary is not None else jax.jit(parts_for(methods[0]))
    fb = jax.jit(parts_for(methods[1]))
    x = np.asarray(x)
    if workers != "auto" and (type(workers) is not int or workers < 1):
        raise ValueError("expected a positive worker count")
    if workers not in (1, "auto") and jax.default_backend() != "cpu":
        raise ValueError("parallel kinetic checks require CPU")

    widths = []

    def ordered(f):
        f, count = auto_workers(f, chunk, x.shape[1], len(x)) if workers == "auto" else (f, workers)

        def check(i):
            return np.asarray(f(jnp.asarray(x[i:i + chunk]))[1])

        starts = range(0, len(x), chunk)
        widths.append(min(count, len(starts)))
        if widths[-1] == 1:
            return np.concatenate([check(i) for i in starts])
        # Only independent packaged JAX calls. Keep chunks, outputs, reduction
        # order and all comparisons identical. A worker error aborts the gate.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=widths[-1]) as pool:
            return np.concatenate(list(pool.map(check, starts)))

    a, b = ordered(fa), ordered(fb)
    if a.shape != (len(x),) or b.shape != (len(x),):
        return {"name": "kinetic_paths", "value": float("inf"), "pass": False,
                "detail": "expected one kinetic energy per configuration"}
    if capture is not None:
        capture.update(fresh=a, independent=b)
    rel = np.abs(a - b) / np.maximum(unit, np.abs(b))
    worst = float(np.max(rel)) if np.all(np.isfinite(rel)) else float("inf")
    tol = KINETIC_PATHS_RTOL_FD if "fdpsi" in methods else KINETIC_PATHS_RTOL
    ma, mb = float(np.mean(np.real(a))), float(np.mean(np.real(b)))
    gap = abs(ma - mb) if np.isfinite(ma - mb) else float("inf")
    limit = KINETIC_PATHS_MEAN * sigma + KINETIC_PATHS_MEAN_FLOOR * max(unit, abs(mb))
    result = {"name": "kinetic_paths", "value": worst, "workers": max(widths), "pass": bool(worst <= tol and gap <= limit),
              "mean_gap": gap, "mean_limit": limit,
              "detail": f"{names[0]} vs {names[1]} on {len(x)} samples: each within "
                        f"rtol {tol:g} (largest {worst:.2e}); mean {ma:.8f} vs {mb:.8f}, gap {gap:.2e} "
                        f"(limit {limit:.2e}: {KINETIC_PATHS_MEAN:g} of the error bar {sigma:.2e})"}
    if recorded is not None:
        # A state can behave differently on the original chain-major batches.
        # Hold the values actually scored to both tests against the independent path.
        t = np.asarray(recorded)
        if t.shape != b.shape or not np.all(np.isfinite(t)):
            result.update({"pass": False, "detail": result["detail"] + "; invalid recorded kinetic energies"})
            return result
        drift = float(np.max(np.abs(t - b) / np.maximum(unit, np.abs(b))))
        bias = abs(float(np.mean(np.real(t))) - mb)
        ok = np.isfinite(drift) and np.isfinite(bias) and drift <= tol and bias <= limit
        result.update(recorded_max_diff=drift, recorded_mean_gap=bias)
        result["pass"] = bool(result["pass"] and ok)
        result["detail"] += f"; recorded vs independent path: largest {drift:.2e}, mean gap {bias:.2e}"
    return result


def kinetic_paths_gate(model, variables, mol: Molecule, x: np.ndarray, methods: tuple = ("fwdlap", "hessian"),
                       sigma: float = 0.0, chunk: int = 64, recorded: np.ndarray | None = None) -> dict:
    return kinetic_paths(lambda m: local_energy_fn(model, variables, mol, m), x, methods, chunk=chunk, sigma=sigma,
                         recorded=recorded, names=tuple(kinetic_name(model, m) for m in methods))


def kinetic_estimators_gate(t_lap: np.ndarray, t_grad: np.ndarray, one_sided: bool = False) -> dict:
    """<T_lap> = <T_grad> (integration by parts for a normalisable state); sigma of the difference by stats.

    one_sided (v1.15, the quantum dots): only <T_lap> below <T_grad> can fail; above it, the gate warns. A kink that
    hides kinetic energy puts <T_lap> below. Near a node T_grad ~ 1 / d^2 has an infinite variance (tail index 3/2),
    so a finite sample usually misses its largest values and <T_grad> comes out low, with too small an error bar:
    correct states reach z = 3 to 4.4 on that side (DESIGN.md)."""
    from . import stats as S
    d = np.real(t_lap) - t_grad
    if np.ptp(d) == 0:                      # the same value on every sample (a constant state): no spread to estimate
        sig = 0.0
    else:
        sig = S.sigma_estimates(d)["sigma"]
    z = float(abs(d.mean()) / sig) if sig > 0 else (0.0 if abs(d.mean()) < 1e-12 else float("inf"))
    status = "pass" if z < 3 else "warn" if z < KINETIC_Z_FAIL or (one_sided and d.mean() > 0) else "fail"
    return {"name": "kinetic_estimators", "value": z, "pass": status != "fail", "status": status,
            "detail": f"mean -1/2 (lap + grad^2) log psi {float(np.real(t_lap).mean()):.8f} vs mean 1/2 |grad log psi|^2 "
                      f"{float(t_grad.mean()):.8f} (difference {float(d.mean()):+.2e} +- {sig:.2e})"}


# ------------------------------------------------------------------ sampler and collection

def _displacement(key, shape, n: int, dim: int, moves: str):
    """(v1.12) A Gaussian displacement of every electron ('all'), or of one electron per chain chosen uniformly
    ('one', the second measurement's sampler); shape (chains, n * dim). Symmetric either way."""
    import jax
    import jax.numpy as jnp
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, shape)
    if moves == "all":
        return z
    i = jax.random.randint(k2, (shape[0],), 0, n)
    mask = jnp.repeat(jax.nn.one_hot(i, n, dtype=z.dtype), dim, axis=1)
    return z * mask


def collect(model, variables, mol: Molecule, *, seed: int, n_chains: int, n_burn: int, thin: int, block: int,
            min_samples: int, max_seconds: float, chunk: int = 64, method: str = "fwdlap",
            cfg: dict | None = None, log: Callable = print, moves: str = "all", local_energy: Callable | None = None,
            start: Callable | None = None, tag: str = "hydrogen", bounded: bool = True,
            propose: Callable | None = None, checkpoint=None) -> dict:
    """Chains from the verifier's starts; e_loc, t_lap, t_grad, logabs (n_chains, n_steps), the fraction of
    recorded samples that moved per chain and quarter block, the step and the gate samples.
    Another system with an open boundary (v1.15: quantum_dot.py) gives mol (n, dim), its local_energy (as
    local_energy_fn), its start (as start_positions) and the first step (cfg first_step). propose (atoms.py): another
    proposal, (key, x, step) -> (y, log q(x | y) - log q(y | x)), in place of the Gaussian step of `moves`.
    The legacy bounded argument is accepted for compatibility. Every run now limits energy batches, checks the
    deadline during burn-in and keeps just the columns used at the end.
    checkpoint (resume.py): saves the run while it goes on, and continues a stopped one with the same numbers."""
    import jax
    import jax.numpy as jnp
    from .continuum import logpsi_fn, _compression_columns, _energy_batches
    jax.config.update("jax_enable_x64", True)
    cfg = dict(MOLECULE, **(cfg or {}))
    n, dim = mol.n, mol.dim
    lp = jax.jit(logpsi_fn(model, variables))
    eloc = jax.jit((local_energy or local_energy_fn)(model, variables, mol, method))

    def logabs(x):
        return jnp.real(logpsi_fn(model, variables)(x))

    def run(key, x, la, step, k):
        def body(c, kk):
            x, la = c
            k1, k2 = jax.random.split(kk)
            if propose is None:
                y = x + step * _displacement(k1, x.shape, n, dim, moves)
                lb = logabs(y)
                acc = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la)
            else:
                y, ratio = propose(k1, x, step)
                lb = logabs(y)
                acc = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la) + ratio
            return (jnp.where(acc[:, None], y, x), jnp.where(acc, lb, la)), acc
        (x, la), a = jax.lax.scan(body, (x, la), jax.random.split(key, k))
        return x, la, a.mean(0)
    run = jax.jit(run, static_argnums=4)

    rng = np.random.default_rng(seed)
    x = jnp.asarray((start or start_positions)(rng, mol, n_chains, cfg["start_width"]))
    key = jax.random.PRNGKey(seed)
    la = logabs(x)
    step = cfg.get("first_step") or (0.3 if moves == "all" else 1.0)
    t0 = time.perf_counter()
    done = 0
    completed = 0

    def expired():
        return time.perf_counter() - t0 > max_seconds

    def incomplete(stop, stage, rows=0):
        return dict(incomplete=True, stop=stop, failed_stage=stage, n_samples=completed, n_burn=done,
                    n_chains=n_chains, n_steps=completed // n_chains, thin=thin, block=block, seed=seed,
                    partial_energy_rows=rows, wall_s=time.perf_counter() - t0)

    e_b, tl_b, tg_b, l_b, m_b = [], [], [], [], []
    # Only these columns enter the final checks. Incomplete runs never enter them.
    cols = _compression_columns(n_chains, block, min_samples)
    positions = np.empty((n_chains, len(cols), n * dim), dtype=x.dtype)
    prev = np.asarray(x)
    keep = None
    if checkpoint is not None:
        from .resume import Walkers
        keep = Walkers(checkpoint, lp, n_chains, block, n_burn, quarters=math.ceil(block / max(block // 4, 1)),
                       energies=lambda y: np.concatenate([np.asarray(eloc(jnp.asarray(y[i:i + chunk]))[0]) for i in range(0, len(y), chunk)]),
                       last=math.ceil(min_samples / (n_chains * block)) - 1,
                       kept=lambda b: int(np.searchsorted(cols, b * block)))
        saved = keep.load(x, la, key)
        if saved is not None:
            (x, la, key), old, arr = saved
            step, done, completed = old["step"], old["done"], old["b"] * n_chains * block
            t0 -= old["wall"]
            e_b, tl_b, tg_b, l_b, m_b, prev = (arr[k] for k in ("e_b", "tl_b", "tg_b", "l_b", "m_b", "prev"))
            have = int(np.searchsorted(cols, old["b"] * block))
            positions[:, :have] = arr["positions"]
            log(f"[{tag}] continued: {done} of {n_burn} burn-in moves and {completed} samples after {old['wall'] / 3600:.2f} h")

    def save():
        if keep is not None:
            keep.save(x, la, key, dict(step=step, done=done, b=len(e_b), wall=time.perf_counter() - t0), dict(
                e_b=e_b, tl_b=tl_b, tg_b=tg_b, l_b=l_b, m_b=m_b, comp=[], prev=prev,
                positions=positions[:, :int(np.searchsorted(cols, len(e_b) * block))]), log, tag)

    while done < n_burn:                     # step tuned in the first 80 % of the burn-in, then frozen
        if done and expired():                 # including time spent saving and resuming
            return incomplete("time", "burn")
        k = min(100, n_burn - done)
        key, kk = jax.random.split(key)
        x, la, acc = run(kk, x, la, step, k)
        a = float(np.mean(np.asarray(acc)))
        if done < 0.8 * n_burn:
            step = min(step * math.exp(1.5 * (a - cfg["target_acc"])), cfg["max_step"])
        done += k
        if expired():
            return incomplete("time", "burn")
        save()
    if not e_b:
        prev = np.asarray(x)
    log(f"[{tag}] burn-in {n_burn} moves, step {step:.4g} bohr, {time.perf_counter() - t0:.1f} s")

    while completed < min_samples:
        xs, ls = [], []
        for _ in range(block):
            if expired():
                return incomplete("time", "sampling")
            key, kk = jax.random.split(key)
            x, la, _ = run(kk, x, la, step, thin)
            xs.append(np.asarray(x))
            ls.append(np.asarray(la))
        xs = np.stack(xs, 1)
        moved = np.empty((n_chains, block), dtype=bool)
        moved[:, 0] = np.any(xs[:, 0] != prev, axis=-1)
        moved[:, 1:] = np.any(xs[:, 1:] != xs[:, :-1], axis=-1)
        q = max(block // 4, 1)
        m_b.extend(moved[:, i:i + q].mean(1) for i in range(0, block, q))
        prev = xs[:, -1].copy()
        if not np.isfinite(xs).all() or not np.isfinite(ls).all():
            return incomplete("nonfinite_sample", "sampling")
        first = completed // n_chains
        lo, hi = np.searchsorted(cols, [first, first + block])
        for dest in range(lo, hi):
            positions[:, dest] = xs[:, cols[dest] - first]
        energies, reason, rows = _energy_batches(xs.reshape(-1, n * dim), eloc, chunk, 1, expired)
        if reason:
            return incomplete(reason, "local_energy", rows)
        e, tl, tg = energies
        e_b.append(e.reshape(n_chains, block))
        tl_b.append(tl.reshape(n_chains, block))
        tg_b.append(tg.reshape(n_chains, block))
        l_b.append(np.stack(ls, 1))
        completed += n_chains * block
        from . import progress
        progress.report(completed, min_samples, time.perf_counter() - t0)
        if expired():
            return incomplete("time", "block")
        if completed < min_samples:
            save()
    e = np.concatenate(e_b, 1)
    tl = np.concatenate(tl_b, 1)
    tg, logs, acc = np.concatenate(tg_b, 1), np.concatenate(l_b, 1), np.stack(m_b, 1)
    wall = time.perf_counter() - t0
    if wall > max_seconds:
        return incomplete("time", "block")
    return {"e_loc": np.real(e), "e_loc_imag": np.imag(e), "t_lap": tl, "t_grad": tg, "logabs": logs, "acc": acc,
            "imag_max": float(np.max(np.abs(np.imag(e)))), "wall_s": wall, "step": step,
            "stop": "budget", "seed": seed, "n_burn": done, "thin": thin, "block": block,
            "gate_samples": prev[: min(16, n_chains)], "compression_samples": positions,
            "compression_t_lap": tl[:, cols, None], "logpsi": lp,
            "device": str(jax.devices()[0]), "jax": jax.__version__}


def evaluate(inst: dict, model, variables, *, seed: int, max_hours: float = 12.0, min_samples: int | None = None,
             method: str | None = None, state_id: str = "", log: Callable = print, second: bool = False,
             chunk: int = 64, checkpoint=None, **overrides) -> dict:
    """Score one hydrogen state in continuous space: the scorecard of measure.scorecard plus the physics gates.
    second (v1.12): the second measurement, with one-electron moves and the other Laplacian (kinetic_methods)."""
    from . import measure as Me
    mol = molecule_of(inst)
    cfg = dict(MOLECULE, **overrides)
    if cfg["n_chains"] is None:
        cfg["n_chains"] = default_chains()
    methods = kinetic_methods(model, second)
    method = method or methods[0]
    moves = "one" if second else "all"
    if moves == "one":          # a one-electron move moves 1/N of the electrons: N times the burn-in moves
        cfg["n_burn"] *= mol.n
    budget = min_samples or cfg["min_samples"]
    desc = (f"{'all-electron' if moves == 'all' else 'one-electron'} Gaussian Metropolis, {cfg['n_chains']} chains, "
            f"{cfg['thin']} moves per sample, step tuned "
            f"to acceptance {cfg['target_acc']} in the first 80 % of {cfg['n_burn']} burn-in moves")
    log(f"[hydrogen] {inst['instance_id']}: {desc}; budget {budget} samples; cap {max_hours} h; seed {seed}")
    ser = collect(model, variables, mol, seed=seed, n_chains=cfg["n_chains"], n_burn=cfg["n_burn"],
                  thin=cfg["thin"], block=cfg["block"], min_samples=budget, max_seconds=max_hours * 3600,
                  method=method, cfg=cfg, log=log, moves=moves, chunk=chunk, checkpoint=checkpoint)
    if ser.get("incomplete"):
        return dict(ser, instance_id=inst["instance_id"], state_hash=Me.state_hash(variables),
                    variant="second" if second else "first", moves=moves, budget_samples=budget,
                    gates=[dict(name=ser["stop"], status="fail", detail=ser["failed_stage"])],
                    energy_total=None, energy_per_site=None, sigma_total=None, sigma_per_site=None,
                    __METRIC__=None, qualified=False, status="fail")
    gx = ser["gate_samples"]
    from .continuum import compression_gate, continuity_gates, spread_pick
    reach = float(np.max(np.linalg.norm(mol.atoms - mol.atoms.mean(axis=0), axis=1)))

    def through(rng):                    # a random direction, long enough to cross the molecule from any electron
        u = rng.standard_normal(3)
        return 2 * (reach + 3.0) * u / np.linalg.norm(u)
    card = Me.scorecard(inst, ser, state_id=state_id or Me.state_hash(variables), sampler_desc=desc)
    gates = ([coulomb_gate(mol, gx),
              kinetic_paths_gate(model, variables, mol, spread_pick(ser["compression_samples"], KINETIC_PATHS_SAMPLES),
                                 paths_methods(model, method), sigma=card["sigma_total"], chunk=min(chunk, 64),
                                 recorded=spread_pick(ser["compression_t_lap"], KINETIC_PATHS_SAMPLES)[:, 0]),
              kinetic_estimators_gate(ser["t_lap"], ser["t_grad"]),
              *continuity_gates(ser["logpsi"], gx, mol.n, 3, through, length=1.0, seed=seed,
                                what=" through the molecule"),
              compression_gate(ser["logpsi"], ser["compression_samples"], mol.n, 3, centre=mol.atoms.mean(axis=0),
                               seed=seed, anchors=mol.atoms, n_up=mol.n_up, what=" (towards the centre of the nuclei)")]
             + state_gates(ser["logpsi"], mol, gx, seed=seed))
    card["state_hash"] = Me.state_hash(variables)
    card["physics_gates"] = gates
    card["stop"] = ser["stop"]
    card["step_bohr"] = ser["step"]
    card["local_energy"] = f"verifier Coulomb pair sums + kinetic by {method} ({kinetic_name(model, method)})"
    card["variant"] = "second" if second else "first"
    card["moves"] = moves
    card["budget_samples"] = budget
    floor = H2_EXACT.get(float(inst["params"]["R"])) if int(inst["n_sites"]) == 2 else None
    if floor is not None and card["energy_total"] < floor - 3 * card["sigma_total"]:
        card["plausibility"] = f"BELOW the exact H2 energy {floor}: bug until shown otherwise"
        card["status"] = "fail"
    if not all(g["pass"] for g in gates):
        card["status"] = "fail"
    elif card["status"] == "pass" and any(g.get("status") == "warn" for g in gates):
        card["status"] = "warn"
    card["qualified"] = bool(card["status"] != "fail" and card["stop"] == "budget")
    card["__METRIC__"] = card["energy_per_site"]
    card["scorer"] = "qrec_verify.molecule v1.14.3"
    return card


# ------------------------------------------------------------------ Gaussian orbitals: the known states

SPH_NORM = {0: 1.0 / math.sqrt(4 * math.pi), 1: math.sqrt(3.0 / (4 * math.pi))}


def basis_shells(pmol) -> list[dict]:
    """The shells of a pyscf Mole (s and p only, as hydrogen in cc-pVDZ): centre, l, exponents and pyscf's
    contraction coefficients (radial normalisation included); AO order as pyscf's (p: x, y, z)."""
    shells = []
    for i in range(pmol.nbas):
        l = int(pmol.bas_angular(i))
        if l > 1:
            raise ValueError("only s and p shells are supported")
        shells.append({"center": np.asarray(pmol.bas_coord(i), float), "l": l,
                       "exps": np.asarray(pmol.bas_exp(i), float),
                       "coeffs": np.asarray(pmol._libcint_ctr_coeff(i), float)})
    return shells


def ao_fn(shells: list[dict]) -> Callable:
    """JAX: r (3,) -> AO values (n_ao,) in pyscf's order (the verifier's own evaluation)."""
    import jax.numpy as jnp

    def f(r):
        out = []
        for s in shells:
            d = r - jnp.asarray(s["center"])
            rad = jnp.exp(-jnp.asarray(s["exps"])[:, None] * jnp.sum(d * d)) * jnp.asarray(s["coeffs"])
            rad = jnp.sum(rad, axis=0) * SPH_NORM[s["l"]]
            out.append(rad if s["l"] == 0 else (rad[:, None] * d[None, :]).reshape(-1))
        return jnp.concatenate(out)
    return f


def _pyscf_mol(mol: Molecule, basis: str):
    from pyscf import gto
    return gto.M(atom=[("H", tuple(a)) for a in mol.atoms], unit="Bohr", basis=basis, spin=mol.n_up - mol.n_dn,
                 verbose=0)


def rhf_model(inst: dict, basis: str = "cc-pvdz"):
    """pyscf's RHF (ROHF for odd N) determinant of the instance as a flax module without parameters, evaluated by
    the verifier's own Gaussian-orbital code; returns (module, variables, e_rhf, info)."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from pyscf import lo, scf
    mol = molecule_of(inst)
    pm = _pyscf_mol(mol, basis)
    mf = scf.RHF(pm) if mol.n_up == mol.n_dn else scf.ROHF(pm)
    mf.conv_tol = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        mf = scf.newton(mf)
        mf.kernel()
    # Localized occupied orbitals (pivoted Cholesky of the density matrix): the same determinant up to a constant,
    # but its Slater matrices stay well conditioned on long chains. With the canonical (delocalized) orbitals H102's
    # matrices reach condition numbers of 1e15, and the Laplacian of log det through them is noise (1e13 hartree).
    occ = lambda c: lo.cholesky_mos(c) if c.shape[1] else c                      # noqa: E731
    cu = jnp.asarray(occ(mf.mo_coeff[:, mf.mo_occ > 0][:, :mol.n_up]))
    cd = jnp.asarray(occ(mf.mo_coeff[:, mf.mo_occ > 1.5][:, :mol.n_dn]))
    aos = jax.vmap(jax.vmap(ao_fn(basis_shells(pm))))
    n_up = mol.n_up

    class RHFDeterminant(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = x.reshape(x.shape[0], -1, 3)
            phi = aos(r)                                            # (batch, N, n_ao)

            def logdet(p, C):
                if C.shape[1] == 0:
                    return jnp.zeros(r.shape[0], jnp.complex128)
                s, la = jnp.linalg.slogdet(p @ C)
                return la + jnp.log(s.astype(jnp.complex128))
            return logdet(phi[:, :n_up], cu) + logdet(phi[:, n_up:], cd)

    return RHFDeterminant(), {}, float(mf.e_tot), {"basis": basis, "converged": bool(mf.converged),
                                                   "n_ao": int(pm.nao)}


def h2_fci_model(R: float, basis: str = "cc-pvdz"):
    """The two-electron FCI ground state of H2 at R bohr in a Gaussian basis (pyscf), psi(r_up, r_dn) =
    sum_ij C_ij phi_i(r_up) phi_j(r_dn) in pyscf's MOs, as a flax module; returns (module, variables, e_fci)."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from pyscf import fci, scf
    mol = molecule_of(small_instance(f"h2:{R}"))
    pm = _pyscf_mol(mol, basis)
    mf = scf.RHF(pm).run(conv_tol=1e-12)
    e, ci = fci.FCI(mf).kernel()
    # one electron per spin: alpha and beta strings are the orbitals in order
    C = jnp.asarray(mf.mo_coeff @ np.asarray(ci) @ mf.mo_coeff.T)    # in the AO basis
    aos = jax.vmap(jax.vmap(ao_fn(basis_shells(pm))))

    class H2FCI(nn.Module):
        @nn.compact
        def __call__(self, x):
            phi = aos(x.reshape(x.shape[0], 2, 3))
            v = jnp.einsum("bi,ij,bj->b", phi[:, 0], C, phi[:, 1])
            return jnp.log(v.astype(jnp.complex128))

    return H2FCI(), {}, float(e)


def hydrogen_1s_model():
    """The exact hydrogen-atom ground state exp(-r) (proton at the origin): E_loc = -1/2 at every point."""
    import flax.linen as nn
    import jax.numpy as jnp

    class H1s(nn.Module):
        @nn.compact
        def __call__(self, x):
            return (-jnp.linalg.norm(x.reshape(x.shape[0], 3), axis=-1)).astype(jnp.complex128)
    return H1s(), {}


def rhf_check(inst: dict, *, seed: int = 7, max_hours: float = 1.0, min_samples: int | None = None,
              basis: str = "cc-pvdz", log: Callable = print, **overrides) -> dict:
    """Known state at full size: the RHF determinant must score pyscf's RHF energy within 3 sigma."""
    import jax
    jax.config.update("jax_enable_x64", True)
    model, variables, e_ref, info = rhf_model(inst, basis)
    card = evaluate(inst, model, variables, seed=seed, max_hours=max_hours, min_samples=min_samples,
                    state_id=f"RHF/{basis}", log=log, **overrides)
    z = (card["energy_total"] - e_ref) / card["sigma_total"] if card["sigma_total"] > 0 else float("inf")
    return {"instance_id": inst["instance_id"], "state": f"RHF determinant ({basis}, pyscf orbitals, the verifier's "
            "Gaussian-orbital evaluation)", "expected_total": e_ref, "energy_total": card["energy_total"],
            "sigma_total": card["sigma_total"], "z": float(z), "rhf_converged": info["converged"],
            "status": card["status"], "physics_gates": card["physics_gates"],
            "pass": bool(abs(z) < 3 and card["status"] != "fail")}
