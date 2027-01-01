"""Continuous space: the homogeneous electron gas (QMBL track 2, RULES.md 12).

A state is a function of the electron positions: x has shape (batch, N * dim), Cartesian
coordinates in bohr inside the simulation cell, the N_up spin-up electrons first. It returns log psi
(complex where the twist or the state makes psi complex) or a pair (sign, log|psi|) as fvmc's
wave functions do. The verifier builds everything else itself:

- the cell from the instance (lattice, N_up, N_dn, rs), scaled as QMBL's checks/heg-hf/hf.mjs does;
- the Coulomb energy by an Ewald sum with the uniform background and the Madelung term, in 2D and
  3D, E = 1/2 sum_{i != j} phi(r_i - r_j) + N xi / 2 (the convention of hf.mjs and of QMBL's rows);
- the kinetic energy -1/2 (lap log psi + (grad log psi)^2): for a submitted state (v1.12: an exported function,
  isolate.py) by the trace of the Hessian in reverse mode over reverse mode; for the verifier's own states by the
  forward Laplacian (qrec_verify/_vendor/fwdlap.py, Y. Chen, Apache-2.0; jax.hessian as the cross-check). The
  second measurement (v1.12, `--second`) takes the other one: finite differences of psi itself, or
  jax.hessian (molecule.kinetic_methods);
- a Metropolis sampler with all-electron Gaussian moves, its step tuned during burn-in only; the second
  measurement moves one electron at a time;
- gates on the state itself: antisymmetry under the exchange of two electrons of the same spin (every
  adjacent pair and random pairs, since v1.11), the twist phase when an electron moves by a cell vector,
  continuity of psi along paths of one electron and the two kinetic estimators against each other
  (both v1.11: a jump or a kink of psi on a surface hides kinetic energy from the local energy, so
  without them a state could score below its true energy); compression (v1.13: the samples carry the
  weight of |psi|^2, which a state that hides it where the sampler never goes fails); the Laplacian against
  finite differences of psi on 256 samples (v1.14: a state can define its own derivatives; v1.14.1: each sample
  within 1e-3 relative, the means within 0.1 of the error bar) and a bound on the
  slope of psi along the continuity paths (v1.14: a smooth but narrow step); on the Hamiltonian:
  the Madelung term against the hf.mjs formula at another splitting parameter.

Energies are totals in hartree; QMBL's per-site energy is the energy per electron.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.special import erfc as _erfc

from .rowbatch import FittingRows

HEG_MODELS = ("HEG2D", "HEG3D")

# hf.mjs cellVectors: rows are the lattice vectors of the unit cell before scaling.
_UNIT = {
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]],
    "fcc": [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    "square": [[1, 0], [0, 1]],
    "triangular": [[1, 0], [0.5, math.sqrt(3) / 2]],
}


def unit_cell(dim: int, lattice: str) -> np.ndarray:
    """QMBL's lattice names: sc, bcc, fcc, square, triangular, rect-AxB[xC] (side ratios)."""
    if lattice.startswith("rect-"):
        r = [float(v) for v in lattice[5:].split("x")]
        A = np.diag(r)
    elif lattice in _UNIT:
        A = np.array(_UNIT[lattice], dtype=float)
    else:
        raise ValueError(f"lattice {lattice!r} not supported")
    if A.shape != (dim, dim):
        raise ValueError(f"lattice {lattice} is not {dim}D")
    return A


def reciprocal(A: np.ndarray) -> np.ndarray:
    """Rows B_j with A_i . B_j = 2 pi delta_ij."""
    return 2 * np.pi * np.linalg.inv(A).T


@dataclass(frozen=True)
class Cell:
    dim: int
    n_up: int
    n_dn: int
    rs: float
    A: np.ndarray          # (dim, dim), rows are the cell vectors in bohr
    twist: np.ndarray      # fractions of the reciprocal vectors

    @property
    def n(self) -> int:
        return self.n_up + self.n_dn

    @property
    def B(self) -> np.ndarray:
        return reciprocal(self.A)

    @property
    def volume(self) -> float:
        return abs(float(np.linalg.det(self.A)))

    @property
    def ks(self) -> np.ndarray:
        return self.twist @ self.B

    def coulomb(self) -> "Ewald":
        return Ewald.build(self.A)

    def fd_step(self):
        """(v1.12) Step of the finite-difference Laplacian: a number, or a function of the configurations (solids.py)."""
        return fd_step(self)


def make_cell(dim: int, lattice: str, n_up: int, n_dn: int, rs: float, twist=None) -> Cell:
    unit = unit_cell(dim, lattice)
    n = n_up + n_dn
    omega = n * (4 * np.pi / 3) * rs ** 3 if dim == 3 else n * np.pi * rs ** 2
    s = (omega / abs(np.linalg.det(unit))) ** (1.0 / dim)
    tw = np.zeros(dim) if twist is None else np.asarray(twist, dtype=float)
    return Cell(dim, n_up, n_dn, float(rs), unit * s, tw)


def cell_from_instance(inst: dict) -> Cell:
    if inst["model"] not in HEG_MODELS:
        raise ValueError(f"{inst['model']} is not an electron gas")
    p = inst["params"]
    tw = p.get("twist", "Gamma")
    twist = None if tw in (None, "Gamma") else [float(t) for t in tw]
    dim = 2 if inst["model"] == "HEG2D" else 3
    cell = make_cell(dim, inst["lattice"], int(p["N_up"]), int(p["N_dn"]), float(p["rs"]), twist)
    if cell.n != int(inst["n_sites"]):
        raise ValueError("N_up + N_dn differs from n_sites")
    return cell


# ------------------------------------------------------------------ Ewald (numpy, float64)

def _grid(n: int, dim: int) -> np.ndarray:
    r = np.arange(-n, n + 1)
    return np.stack(np.meshgrid(*([r] * dim), indexing="ij"), -1).reshape(-1, dim)


def madelung_hfmjs(A: np.ndarray) -> float:
    """hf.mjs madelung(): kappa = 2.8 / Omega^(1/dim), 10 shells of real and reciprocal vectors.
    The Hamiltonian gate compares the verifier's own xi (another kappa) with this."""
    dim = A.shape[0]
    omega = abs(np.linalg.det(A))
    B = reciprocal(A)
    kappa = 2.8 / omega ** (1.0 / dim)
    m = _grid(10, dim)
    m = m[np.any(m != 0, axis=1)]
    R = np.linalg.norm(m @ A, axis=1)
    G = np.linalg.norm(m @ B, axis=1)
    real = np.sum(_erfc(kappa * R) / R)
    if dim == 3:
        recip = np.sum((4 * np.pi / omega) * np.exp(-G ** 2 / (4 * kappa ** 2)) / G ** 2)
        return float(real + recip - 2 * kappa / np.sqrt(np.pi) - np.pi / (kappa ** 2 * omega))
    recip = np.sum((2 * np.pi / omega) * _erfc(G / (2 * kappa)) / G)
    return float(real + recip - 2 * kappa / np.sqrt(np.pi) - 2 * np.sqrt(np.pi) / (kappa * omega))


@dataclass(frozen=True)
class Ewald:
    """Real-space images, half of the reciprocal vectors with their weights, and the constants.

    The splitting kappa is set by the cell: displacements are reduced to fractional coordinates
    in [-1/2, 1/2], the images |m|_inf < n_img then cover every distance below
    (n_img - 1/2) d_min (d_min the smallest spacing of lattice planes), and kappa makes erfc tiny
    there; the reciprocal sum runs to |G| = 2 kappa x 6.1 (exp(-G^2 / 4 kappa^2) < 1e-16)."""
    A: np.ndarray
    kappa: float
    images: np.ndarray     # (n_images, dim) lattice vectors R
    G: np.ndarray          # (n_g, dim), one of each +-G pair
    wG: np.ndarray         # (n_g,) weight of the pair: 2 c(G)
    bg: float              # background term per pair
    xi: float              # Madelung term
    _map_cache: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def build(cls, A: np.ndarray, n_img: int = 2, tail: float = 6.0, *, full_images: bool = False) -> "Ewald":
        dim = A.shape[0]
        omega = abs(np.linalg.det(A))
        B = reciprocal(A)
        d_min = float(np.min(2 * np.pi / np.linalg.norm(B, axis=1)))
        kappa = tail / ((n_img - 0.5) * d_min)
        images = _grid(n_img, dim) @ A
        g_max = 2 * kappa * 6.1
        mmax = [int(math.ceil(g_max * np.linalg.norm(A[k]) / (2 * np.pi))) + 1 for k in range(dim)]
        axes = [np.arange(-mk, mk + 1) for mk in mmax]
        m = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim)
        G = m @ B
        g = np.linalg.norm(G, axis=1)
        keep = (g > 0) & (g <= g_max)
        # one of each pair: the first nonzero component of m positive
        nz = m != 0
        first = np.where(nz.any(1), m[np.arange(len(m)), nz.argmax(1)], 0)
        keep &= first > 0
        G, g = G[keep], g[keep]
        if dim == 3:
            c = (4 * np.pi / omega) * np.exp(-g ** 2 / (4 * kappa ** 2)) / g ** 2
            bg = np.pi / (kappa ** 2 * omega)
        else:
            c = (2 * np.pi / omega) * _erfc(g / (2 * kappa)) / g
            bg = 2 * np.sqrt(np.pi) / (kappa * omega)
        R = np.linalg.norm(images, axis=1)
        R = R[R > 0]
        xi = float(np.sum(_erfc(kappa * R) / R) + 2 * np.sum(c) - 2 * kappa / np.sqrt(np.pi) - bg)
        # Only the pair sum needs fewer images. For d = (m + f) @ A with |f_j| <= 1/2,
        # |d| >= |d . B_j| / |B_j| >= 1.5 d_min when |m_j| = 2. Thus kappa |d| >= 6,
        # and the 98 removed terms contribute at most 98 erfc(6) / (1.5 d_min) per pair.
        # The full grid remains available for comparisons and other splittings.
        if not full_images and dim == 3 and n_img == 2 and tail >= 6.0:
            images = _grid(1, dim) @ A
        return cls(A, float(kappa), images, G, 2 * c, float(bg), xi)

    def energy_fn(self, n: int) -> Callable:
        """JAX function of one configuration x (n * dim,) -> Coulomb energy (hartree)."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erfc
        dim = self.A.shape[0]
        A = jnp.asarray(self.A)
        Ainv = jnp.asarray(np.linalg.inv(self.A))
        images = jnp.asarray(self.images)
        G = jnp.asarray(self.G)
        wG = jnp.asarray(self.wG)
        kappa, bg, xi = self.kappa, self.bg, self.xi
        iu = np.triu_indices(n, 1)
        const = -0.5 * n * (n - 1) * bg + 0.5 * n * xi - 0.5 * n * float(np.sum(self.wG))

        def energy(x):
            r = x.reshape(n, dim)
            d = (r[:, None, :] - r[None, :, :])[iu]               # (n_pairs, dim)
            f = d @ Ainv
            d = (f - jnp.round(f)) @ A
            dd = d[:, None, :] + images[None, :, :]
            dist = jnp.sqrt(jnp.sum(dd ** 2, axis=-1))
            e_real = jnp.sum(erfc(kappa * dist) / dist)
            phase = r @ G.T                                         # (n, n_g)
            rho2 = jnp.sum(jnp.cos(phase), 0) ** 2 + jnp.sum(jnp.sin(phase), 0) ** 2
            e_recip = 0.5 * jnp.sum(wG * rho2)
            return e_real + e_recip + const
        return energy


def potential_energies(ewald: Ewald, n: int, x) -> np.ndarray:
    """Coulomb energies of the rows of x, one after another: a row of 274 electrons in 3D needs 0.2 GB"""
    import jax
    import jax.numpy as jnp
    fn = ewald._map_cache.get(n)
    if fn is None:
        fn = jax.jit(lambda y: jax.lax.map(ewald.energy_fn(n), y))
        ewald._map_cache[n] = fn
    return np.asarray(fn(jnp.asarray(x)))


# ------------------------------------------------------------------ the state

def as_logpsi(raw):
    """log psi from a state's output: a complex or real array, or a pair (sign, log|psi|)."""
    import jax.numpy as jnp
    if isinstance(raw, (tuple, list)):
        sign, logabs = raw
        return logabs.astype(jnp.complex128) + jnp.log(sign.astype(jnp.complex128))
    return raw.astype(jnp.complex128)


def logpsi_fn(model, variables) -> Callable:
    """Batched log psi: x (batch, n * dim) -> (batch,) complex."""
    def f(x):
        return as_logpsi(model.apply(variables, x))
    second = getattr(getattr(model, "fn", None), "second", None)        # isolate.SecondDerivatives of an exported state
    if second is not None:
        f.laplacian = lambda x: second.laplacian(_plain_dict(variables), x)
    return f


def _plain_dict(variables):
    import flax
    return flax.core.unfreeze(variables)


def kinetic_fn(logpsi_single: Callable, ncoord: int, method: str = "fwdlap") -> Callable:
    """-1/2 (lap psi) / psi for one configuration, from log psi (complex): lap log psi + (grad log psi)^2."""
    import jax
    import jax.numpy as jnp

    def reim(x):
        v = logpsi_single(x)
        return jnp.stack([jnp.real(v), jnp.imag(v)])

    if method == "fwdlap":
        from ._vendor import fwdlap

        def ke(x):
            eye = jnp.eye(ncoord, dtype=x.dtype)
            zero = fwdlap.zero_tangent_from_primal(x)
            _, jac, lap = fwdlap.lap(reim, (x,), (eye,), (zero,))   # jac (ncoord, 2), lap (2,)
            g = jac[:, 0] + 1j * jac[:, 1]
            return -0.5 * (lap[0] + 1j * lap[1] + jnp.sum(g * g))
        return ke

    def ke(x):
        g = jax.jacfwd(reim)(x)                   # (2, ncoord)
        h = jax.hessian(reim)(x)                  # (2, ncoord, ncoord)
        gc = g[0] + 1j * g[1]
        return -0.5 * (jnp.trace(h[0]) + 1j * jnp.trace(h[1]) + jnp.sum(gc * gc))
    return ke


def spacing(cell: Cell) -> float:
    """The mean electron spacing (V / N)^(1 / dim), bohr."""
    return (abs(float(np.linalg.det(cell.A))) / cell.n) ** (1.0 / cell.dim)


def fd_step(cell: Cell) -> float:
    """(v1.12) Step of the finite-difference Laplacian: 1e-4 of the mean electron spacing."""
    return 1e-4 * spacing(cell)


def spread_pick(samples: np.ndarray, k: int) -> np.ndarray:
    """(v1.14) k configurations evenly spread over samples (n_chains, per_chain, ncoord), chain by chain."""
    flat = np.asarray(samples).reshape(-1, samples.shape[-1])
    return flat[np.unique(np.linspace(0, len(flat) - 1, min(k, len(flat))).astype(int))]


def local_energy_fn(model, variables, cell: Cell, ewald: Ewald, method: str = "fwdlap") -> Callable:
    """Batched local energy x (batch, n * dim) -> (batch,) complex: kinetic + Coulomb."""
    f = local_energy_parts_fn(model, variables, cell, ewald, method)
    return lambda x: f(x)[0]


def local_energy_parts_fn(model, variables, cell: Cell, ewald: Ewald, method: str = "fwdlap") -> Callable:
    """Batched x -> (E_loc complex, T_lap complex, T_grad real), for the kinetic_estimators gate (v1.11). Methods as
    molecule.kinetic_parts_batched (v1.12: also 'revrev' and 'fdpsi', which exported states need)."""
    import jax
    from .molecule import kinetic_parts_batched
    kin = kinetic_parts_batched(logpsi_fn(model, variables), cell.n * cell.dim, method, cell.fd_step())
    pe = jax.vmap(ewald.energy_fn(cell.n))

    def f(x):
        tl, tg = kin(x)
        return tl + pe(x), tl, tg
    return f


# ------------------------------------------------------------------ the known state: Hartree-Fock

def occupied_k(cell: Cell) -> tuple[np.ndarray, np.ndarray, bool]:
    """hf.mjs fill(): each spin fills its N_s lowest |k + k_s|^2; open_shell when the last occupied
    shell is only partly filled."""
    dim = cell.dim
    m = _grid(12, dim)
    k = m @ cell.B + cell.ks
    order = np.argsort(np.sum(k ** 2, 1), kind="stable")
    k = k[order]
    e = np.sum(k ** 2, 1)
    out, open_shell = [], False
    for ns in (cell.n_up, cell.n_dn):
        out.append(k[:ns])
        if ns and abs(e[ns] - e[ns - 1]) < 1e-9 * max(1.0, e[ns - 1]):
            open_shell = True
    return out[0], out[1], open_shell


def hf_energy(cell: Cell) -> dict:
    """hf.mjs hf(): the plane-wave determinant's energy per electron, kinetic, exchange, xi."""
    ku, kd, open_shell = occupied_k(cell)
    kin = 0.5 * (np.sum(ku ** 2) + np.sum(kd ** 2))
    ex = 0.0
    for occ in (ku, kd):
        q = occ[:, None, :] - occ[None, :, :]
        qn = np.linalg.norm(q, axis=-1)
        mask = ~np.eye(len(occ), dtype=bool)
        v = (4 * np.pi / qn[mask] ** 2) if cell.dim == 3 else (2 * np.pi / qn[mask])
        ex -= np.sum(v) / (2 * cell.volume)
    xi = madelung_hfmjs(cell.A)
    total = kin + ex + cell.n * xi / 2
    return {"E_HF_per_electron": total / cell.n, "kinetic_per_electron": kin / cell.n,
            "exchange_per_electron": ex / cell.n, "xi": xi, "open_shell": open_shell}


def slater_model(cell: Cell):
    """The plane-wave Slater determinant (the HF state) as a flax module with no parameters."""
    import flax.linen as nn
    import jax.numpy as jnp
    ku, kd, _ = occupied_k(cell)
    n_up, dim = cell.n_up, cell.dim

    class PlaneWaveSlater(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = x.reshape(x.shape[0], -1, dim)

            def logdet(rs, ks):
                if ks.shape[0] == 0:
                    return jnp.zeros(r.shape[0], jnp.complex128)
                M = jnp.exp(1j * jnp.einsum("bnd,kd->bnk", rs, jnp.asarray(ks)))
                s, la = jnp.linalg.slogdet(M)
                return la + jnp.log(s)
            return logdet(r[:, :n_up], ku) + logdet(r[:, n_up:], kd)
    return PlaneWaveSlater()


# ------------------------------------------------------------------ state gates

def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def state_gates(lp: Callable, cell: Cell, x: np.ndarray, tol: float = 1e-6, seed: int = 0) -> list[dict]:
    """Antisymmetry and twist checks on configurations x (batch, n * dim). Antisymmetry swaps every adjacent
    same-spin pair (they generate all permutations) and four random pairs per spin; v1.8 swapped only the first
    pair, which a state antisymmetric in electrons 0 and 1 and symmetric in the rest passed."""
    n, dim = cell.n, cell.dim
    rng = np.random.default_rng([int(seed), 0xA5])
    x = np.asarray(x)
    base = np.asarray(lp(x))
    gates = []
    worst = 0.0
    swaps = []
    for lo, ns in ((0, cell.n_up), (cell.n_up, cell.n_dn)):
        if ns >= 2:
            swaps += [(i, i + 1) for i in range(lo, lo + ns - 1)]
            swaps += [tuple(rng.choice(np.arange(lo, lo + ns), 2, replace=False)) for _ in range(4)]
    for i, j in swaps:
        y = x.reshape(len(x), n, dim).copy()
        y[:, [i, j]] = y[:, [j, i]]
        d = np.asarray(lp(y.reshape(len(x), -1))) - base
        worst = float(np.max([worst, np.max(np.abs(np.real(d))),
                              np.max(np.abs(_wrap_angle(np.imag(d) - np.pi)))]))
    gates.append({"name": "antisymmetry", "value": worst, "pass": bool(np.isfinite(worst) and worst <= tol),
                  "detail": f"log psi after swapping two electrons of the same spin = log psi + i pi ({len(swaps)} pairs)"})
    worst = 0.0
    # Exchange within a spin sector cannot establish the boundary law of the other sector.
    for i, count in ((0, cell.n_up), (cell.n_up, cell.n_dn)):
        if not count:
            continue
        for k in range(dim):
            y = x.reshape(len(x), n, dim).copy()
            y[:, i] += cell.A[k]
            d = np.asarray(lp(y.reshape(len(x), -1))) - base
            want = float(cell.ks @ cell.A[k])
            worst = float(np.max([worst, np.max(np.abs(np.real(d))),
                                  np.max(np.abs(_wrap_angle(np.imag(d) - want)))]))
    gates.append({"name": "twist", "value": worst, "pass": bool(worst <= tol),
                  "detail": "each occupied spin obeys log psi(x + A_k) = log psi(x) + i k_s . A_k"})
    return gates


CONTINUITY = dict(n_paths=8, n_grid=1024, n_brackets=16, n_bisect=30, tol=1e-6, grad_width=1e-6, grad_max=1e3)


def continuity_gate(lp: Callable, x: np.ndarray, n: int, dim: int, path_vector: Callable, seed: int = 0,
                    what: str = "", **kw) -> dict:
    """The continuity gate of continuity_gates alone."""
    return continuity_gates(lp, x, n, dim, path_vector, length=1.0, seed=seed, what=what, **kw)[0]


def continuity_gates(lp: Callable, x: np.ndarray, n: int, dim: int, path_vector: Callable, *, length: float,
                     seed: int = 0, what: str = "", **kw) -> list[dict]:
    """psi is continuous (v1.11) and its gradient bounded (v1.14) along straight paths of one electron.

    The local energy sees only derivatives of log psi away from where they are taken, so a jump of psi on a
    surface (psi does not pass through zero where its sign changes) puts an infinite kinetic energy on that surface
    that no sample sees: a bosonic magnitude times the sign of the permutation that sorts the electrons passes the
    antisymmetry and twist gates and scores the bosonic energy. Here one electron of a sample moves along
    path_vector(rng) (centred on its position), psi / max|psi| is taken on n_grid steps, and the n_brackets steps
    where it changes most are halved n_bisect times, keeping the half where it changes more. A continuous psi
    changes by about |grad psi| times the final width (~1e-12 of the path); a jump keeps its size. `continuity`
    passes when the largest change left is below tol.

    A smooth step much narrower than the electron spacing passes that, yet holds a kinetic energy of order
    (step height)^2 / width that the sampler seldom sees. `gradient` (v1.14): the slope of psi / max|psi| on each
    bracket when it was last at least grad_width * length wide (length: the electron spacing, 1 bohr for hydrogen),
    times length, must stay below grad_max. Plane waves, Jastrow factors and cusps give slopes of order 1 to 10 in
    these units; a step of height 0.1 needs a width above 1e-4 of the spacing to pass, and is then sampled."""
    c = dict(CONTINUITY, **kw)
    rng = np.random.default_rng([int(seed), 0xC0])
    x = np.asarray(x).reshape(len(x), n, dim)
    starts, vecs = [], []
    for p in range(c["n_paths"]):
        y = x[p % len(x)].copy()
        i = int(rng.integers(n))
        v = np.asarray(path_vector(rng), dtype=float)
        y[i] -= v / 2
        starts.append((y, i))
        vecs.append(v)

    def configs(path_idx, t):
        out = np.empty((len(t), n * dim))
        for k, (pi, tk) in enumerate(zip(path_idx, t)):
            y, i = starts[pi]
            z = y.copy()
            z[i] = z[i] + tk * vecs[pi]
            out[k] = z.reshape(-1)
        return out

    def logpsi(path_idx, t, chunk=4096):
        xs = configs(path_idx, t)
        return np.concatenate([np.asarray(lp(xs[k:k + chunk])) for k in range(0, len(xs), chunk)])

    P, G = c["n_paths"], c["n_grid"]
    tg = np.linspace(0.0, 1.0, G + 1)
    L = logpsi(np.repeat(np.arange(P), G + 1), np.tile(tg, P)).reshape(P, G + 1)
    if np.any(np.isnan(L)) or np.any(np.real(L) == np.inf):
        bad = f"log psi not finite on a path of one electron{what}"
        return [{"name": "continuity", "value": float("inf"), "pass": False, "detail": bad},
                {"name": "gradient", "value": float("inf"), "pass": False, "detail": bad}]
    top = np.max(np.where(np.isfinite(np.real(L)), np.real(L), -np.inf), axis=1)       # (P,)

    def f(Lv, pi):
        return np.exp(Lv - top[pi])                                                  # psi / max |psi| on the path

    F = f(L, np.arange(P)[:, None])
    dF = np.abs(np.diff(F, axis=1))
    nb = min(c["n_brackets"], G)
    k = np.argsort(-dF, axis=1)[:, :nb]
    pi = np.repeat(np.arange(P), nb)
    ta, tb = tg[k].reshape(-1), tg[k + 1].reshape(-1)
    fa = np.take_along_axis(F, k, 1).reshape(-1)
    fb = np.take_along_axis(F, k + 1, 1).reshape(-1)
    span = np.linalg.norm(np.asarray(vecs), axis=1)[pi]                              # bohr per unit t
    slope = np.abs(fb - fa) / ((tb - ta) * span)
    for _ in range(c["n_bisect"]):
        tm = (ta + tb) / 2
        fm = f(logpsi(pi, tm), pi)
        left = np.abs(fm - fa) >= np.abs(fb - fm)
        tb, fb = np.where(left, tm, tb), np.where(left, fm, fb)
        ta, fa = np.where(left, ta, tm), np.where(left, fa, fm)
        wide = (tb - ta) * span >= c["grad_width"] * length    # below that width, rounding of psi dominates
        slope = np.where(wide, np.abs(fb - fa) / ((tb - ta) * span), slope)
    jump = np.abs(fb - fa)
    worst = float(np.max(jump)) if np.all(np.isfinite(jump)) else float("inf")
    steep = float(np.max(slope) * length) if np.all(np.isfinite(slope)) else float("inf")
    return [{"name": "continuity", "value": worst, "pass": bool(worst <= c["tol"]),
             "detail": f"largest change of psi / max|psi| left after halving the {nb} steepest of {G} steps "
                       f"{c['n_bisect']} times, on {P} paths of one electron{what} (tol {c['tol']:g})"},
            {"name": "gradient", "value": steep, "pass": bool(steep <= c["grad_max"]),
             "detail": f"largest slope of psi / max|psi| on those steps, over widths down to {c['grad_width']:g} of "
                       f"{length:.4g} bohr, times {length:.4g} bohr (max {c['grad_max']:g})"}]


COMPRESSION = dict(per_chain=32, global_c=(0.98, 0.9, 0.7, 0.5), pair_c=(0.5, 0.1), n_pairs=8,
                   levels=(2.0, 5.0, 10.0), delta=1e-6, margin=20.0, chunk=1024)
ANCHOR_C = (2.0, 0.5, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)      # one electron away from a nucleus, and ever closer to it
PAIR_C = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)                                   # two electrons, closer than pair_c brings them


def _spread(blocks: list, per_chain: int = COMPRESSION["per_chain"]) -> np.ndarray:
    """At most per_chain samples per chain, evenly spread over the recorded ones: (n_chains, k, n * dim)."""
    # Select the same columns as concatenating all blocks first, including a
    # partial final block, without another copy of the full trajectory.
    ends = np.cumsum([b.shape[1] for b in blocks])
    total = int(ends[-1])
    cols = np.unique(np.linspace(0, total - 1, min(per_chain, total)).astype(int))
    keep = np.empty((blocks[0].shape[0], len(cols), blocks[0].shape[2]), dtype=blocks[0].dtype)
    for dest, (src, col) in enumerate(zip(np.searchsorted(ends, cols, side="right"), cols)):
        keep[:, dest] = blocks[src][:, col - (ends[src - 1] if src else 0)]
    return keep


def _compression_columns(n_chains, block, min_samples, per_chain=COMPRESSION["per_chain"]):
    """Absolute steps retained by _spread over the quarter-block slices of a full run."""
    # Successful HEG runs always complete an integral number of blocks.
    # Timed-out runs never enter a gate with an incomplete buffer.
    blocks = (min_samples + n_chains * block - 1) // (n_chains * block)
    stride = max(block // 4, 1)
    count = len(range(0, block, stride))
    total = blocks * count
    idx = np.unique(np.linspace(0, total - 1, min(per_chain, total)).astype(int))
    return (idx // count) * block + (idx % count) * stride


def compression_gate(lp: Callable, x: np.ndarray, n: int, dim: int, *, cell: Cell | None = None,
                     centre: np.ndarray | None = None, seed: int = 0, what: str = "", anchors: np.ndarray | None = None,
                     n_up: int | None = None, **kw) -> dict:
    """The samples carry the weight of |psi|^2 (v1.13).

    A state can put almost all of |psi|^2 where the local sampler never goes, for instance on configurations
    with the electrons crowded together (a Jastrow term that grows without limit there; reported in
    open-problems PRs #15-#22). The chains then sample a region of negligible weight, and its energy is no
    upper bound. For a map T that is one to one, with Jacobian J constant (squeezing all electrons towards
    the cell centre by c, J = c^(N dim), or one electron towards another, J = c^dim), the ratio
    R = |psi(T x)|^2 J / |psi(x)|^2 has E[R] <= 1 under |psi|^2, so P(B >= b) <= e^-b for B = log R
    (Markov). x is (n_chains, k, n * dim), k samples per chain; the chains are independent, so for each map
    and level b the mean over chains of the fraction with B >= b may exceed e^-b only by the Hoeffding
    margin sqrt(log(tests / delta) / (2 n_chains)), and no single B may exceed log(evaluations) + margin.
    A correct sampler fails with probability below delta + e^-margin. cell: periodic (the map acts on
    fractional coordinates, pairs with each fractional difference wrapped around zero); otherwise centre is the point squeezed towards. anchors (atoms.py):
    points towards which, and away from which, single electrons are moved as well, the nuclei. With more than eight of them every
    one is used, each on its own share of the samples, for the same number of evaluations of psi. n_up (the electrons are ordered, up
    first): to every anchor goes, in each sample, the nearest electron of each spin, and the nearest two at once, of opposite, up and
    down spins; and the closest two of each such pair go to each other, down to PAIR_C. The nearest stays the nearest when it comes
    closer, so these maps are one to one as well (the step away takes a drawn electron), and in a wide molecule or chain no
    electron has to come from afar, which would hide the weight behind the cost of the empty place it leaves. The pairs that are
    drawn cover the three combinations in turn. Weight that needs three or more electrons in one narrow spot is not looked for."""
    c = dict(COMPRESSION, **kw)
    rng = np.random.default_rng([int(seed), 0xC5])
    x = np.asarray(x, dtype=float)
    n_chains, k = x.shape[0], x.shape[1]
    flat = x.reshape(-1, n * dim)
    r = flat.reshape(-1, n, dim)
    if cell is not None:
        Ainv = np.linalg.inv(cell.A)
    if n_up is None:
        pairs = [tuple(map(int, rng.choice(n, 2, replace=False)))
                 for _ in range(c["n_pairs"] if n >= 2 else 0)]
        towards = [] if anchors is None else [((int(rng.integers(n)),), np.asarray(a, float)) for a in anchors for _ in range(2)]
    else:
        spins = [s for s in (np.arange(n_up), np.arange(n_up, n)) if len(s)]
        kinds = ([None] if len(spins) == 2 else []) + [s for s in spins if len(s) > 1]            # None: one of each spin
        pairs = []
        for q in range(c["n_pairs"] if kinds else 0):
            kind = kinds[q % len(kinds)]
            ij = [int(rng.choice(s)) for s in spins] if kind is None else [int(v) for v in rng.choice(kind, 2, replace=False)]
            pairs.append(tuple(ij if rng.random() < 0.5 else ij[::-1]))
        # (which electrons, the point, by how much): the nearest ones where they come closer, a drawn one where it goes away
        towards = [] if anchors is None else [(who, np.asarray(a, float)) for a in anchors for who in
                                              [("nearest", [s], 1) for s in spins] + [("nearest", spins, 1) if q is None else ("nearest", [q], 2)
                                                                                       for q in kinds]]
    inward = [c for c in ANCHOR_C if c < 1]
    anchor_c = ANCHOR_C if cell is None and n_up is None else inward
    away = [(int(rng.choice(s)), np.asarray(a, float)) for a in anchors for s in spins] \
        if n_up is not None and anchors is not None and cell is None else []
    close = [(kind, cc) for kind in kinds for cc in PAIR_C] if n_up is not None else []
    n_maps = len(c["global_c"]) + len(pairs) * len(c["pair_c"]) + len(close) + len(towards) * len(anchor_c) + len(away)
    share = max(1, math.ceil(len(towards) / 16))
    index = np.arange(len(flat)).reshape(n_chains, k)

    def image(d):                                   # wrap each fractional difference around zero
        if cell is None:
            return d
        fd = d @ Ainv
        return (fd - np.round(fd)) @ cell.A

    def closest(z, kind):                           # (i, j, r_i - r_j) in each sample, of opposite spins (up, down) or both from `kind`
        one, other = spins if kind is None else (kind, kind)
        out = []
        step = max(1, 2 ** 22 // (len(one) * len(other)))        # rows at once, for less than 300 MB with any number of electrons
        for s in range(0, len(z), step):
            part = z[s:s + step]
            d = image(part[:, one, None] - part[:, None, other])
            d2 = np.sum(d ** 2, axis=-1)
            if kind is not None:
                d2[:, *np.tril_indices(len(kind))] = np.inf
            i, j = np.unravel_index(np.argmin(d2.reshape(len(part), -1), axis=1), d2.shape[1:])
            out.append((one[i], other[j], d[np.arange(len(part)), i, j]))
        return tuple(np.concatenate(v) for v in zip(*out))

    def squeeze(z, _, cc):
        if cell is not None:
            f = z @ Ainv
            f -= np.floor(f)
            y = (0.5 + cc * (f - 0.5)) @ cell.A
        else:
            y = centre + cc * (z - centre)
        return y, n * dim * math.log(cc)

    def pair(z, _, i, j, cc):
        if cell is not None:
            f = z[:, [i, j]] @ Ainv
            f -= np.floor(f)
            d = f[:, 0] - f[:, 1]
            dr = (d - np.round(d)) @ cell.A
        else:
            dr = z[:, i] - z[:, j]
        y = z.copy()
        y[:, i] = z[:, j] + cc * dr
        return y, dim * math.log(cc)

    def pinch(z, _, kind, cc):
        i, j, d = closest(z, kind)
        at = np.arange(len(z))
        y = z.copy()
        y[at, i] = z[at, j] + cc * d
        i2, j2, _ = closest(y, kind)             # one to one where they are still the closest two
        return y, np.where((i == i2) & (j == j2), dim * math.log(cc), -np.inf)

    def nearest(rows, a, groups, count):
        # Reuse only the selected electron indices across the eight scales.
        # Sorting the distances for every scale dominates cheap states.
        indices = rows.reshape(-1)
        chosen = []
        for start in range(0, len(indices), chunk):
            z = r[indices[start:start + chunk]]
            d2 = np.sum(image(z - a) ** 2, axis=-1)
            chosen.append(np.concatenate([g[np.argsort(d2[:, g], axis=1, kind="stable")[:, :count]]
                                          for g in groups], axis=1))
        return np.concatenate(chosen)

    def anchor(z, start, chosen, a, cc):
        of = chosen[start:start + len(z)] if isinstance(chosen, np.ndarray) else np.full((len(z), 1), chosen)
        at = np.arange(len(z))[:, None]
        y = z.copy()
        y[at, of] = a + cc * image(z[at, of] - a)
        return y, of.shape[1] * dim * math.log(cc)

    def transforms():
        # Descriptions and indices only. Each transform is evaluated in the
        # same chain-major chunks as log psi, including a short last chunk.
        for cc in c["global_c"]:
            yield f"all electrons x {cc:g}", index, squeeze, cc
        for i, j in pairs:
            for cc in c["pair_c"]:
                yield f"electron {i} to {j} x {cc:g}", index, pair, i, j, cc
        for q, (kind, cc) in enumerate(close):
            rows = index[:, q % min(4, k)::4]
            label = "of opposite spins" if kind is None else "up" if kind[0] == 0 else "down"
            yield f"the closest two {label} x {cc:g}", rows, pinch, kind, cc
        for t, (who, a) in enumerate(towards):
            rows = index[:, t % min(share, k)::share]
            if who[0] == "nearest":
                _, groups, count = who
                chosen = nearest(rows, a, groups, count)
                label = "nearest " + " and ".join(f"{count} {'up' if g[0] == 0 else 'down'}" for g in groups)
            else:
                chosen = who[0]
                label = f"electron {who[0]}"
            for cc in anchor_c:
                yield f"{label} to the point {np.round(a, 3).tolist()} x {cc:g}", rows, anchor, chosen, a, cc
        for t, (i, a) in enumerate(away):
            rows = index[:, t % min(share, k)::share]
            yield f"electron {i} away from the point {np.round(a, 3).tolist()} x {max(ANCHOR_C):g}", rows, anchor, i, a, max(ANCHOR_C)

    chunk = c["chunk"]
    base = np.concatenate([np.real(np.asarray(lp(flat[s:s + chunk]))) for s in range(0, len(flat), chunk)])
    levels = np.asarray(c["levels"])
    tests = n_maps * len(levels)
    slack = math.sqrt(math.log(tests / c["delta"]) / (2 * n_chains))
    cap = math.log(n_maps * len(flat)) + c["margin"]
    worst_b, worst_map, fails = -np.inf, "", []
    for name, rows, transform, *args in transforms():
        indices = rows.reshape(-1)
        counts = np.zeros((n_chains, len(levels)), dtype=np.int64)
        bad, top = False, -np.inf
        for s in range(0, len(indices), chunk):
            ids = indices[s:s + chunk]
            y, logj = transform(r[ids], s, *args)
            ly = np.real(np.asarray(lp(y.reshape(len(ids), -1))))
            if np.any(np.isnan(ly)) or np.any(ly == np.inf):
                bad = True
                continue
            start = base[ids]
            B = np.where(np.isfinite(start), 2 * (ly - start) + logj, np.inf)
            top = max(top, float(np.max(B)))
            np.add.at(counts, ids // k, B[:, None] >= levels)
        if bad:
            fails.append(f"{name}: log psi not finite")
            continue
        if top > worst_b:
            worst_b, worst_map = top, name
        if top > cap:
            fails.append(f"{name}: B = {top:.3g} on one sample (limit {cap:.3g})")
        for j, b in enumerate(c["levels"]):
            frac = float(np.mean(counts[:, j] / rows.shape[1]))
            if frac > math.exp(-b) + slack:
                fails.append(f"{name}: B >= {b:g} on {frac:.3f} of the samples (limit {math.exp(-b) + slack:.3f})")
    return {"name": "compression", "value": worst_b, "pass": not fails,
            "detail": (f"B = 2 log|psi(T x)/psi(x)| + log J over {n_maps} maps T{what} (all electrons squeezed, "
                       f"one electron moved towards another) on {k} samples of each of {n_chains} chains; largest "
                       f"B {worst_b:.3g} ({worst_map})" + (f"; {'; '.join(fails[:4])}" if fails else ""))}


def heg_path_vector(cell: Cell) -> Callable:
    """A full period along a cell diagonal (every fractional coordinate runs once around the cell)."""
    def v(rng):
        return (rng.choice([-1.0, 1.0], size=cell.dim) @ cell.A) * (1.0 + 1e-3 * rng.standard_normal())
    return v


def hamiltonian_gate(cell: Cell, ewald: Ewald) -> dict:
    ref = madelung_hfmjs(cell.A)
    diff = abs(ewald.xi - ref)
    return {"name": "madelung", "value": diff, "pass": bool(diff <= 1e-10 * max(1.0, abs(ref))),
            "detail": f"xi {ewald.xi:.15g} (kappa {ewald.kappa:.6g}) vs hf.mjs formula {ref:.15g}"}


# ------------------------------------------------------------------ sampler and collection

# thin and n_burn are minima: evaluate() raises them to N and 20 N all-electron moves, since an
# electron needs of order N small moves to cross its own neighbourhood. burn_paths: the burn-in goes on until
# it is burn_paths times the moves a random walk of the tuned step needs to cover the electron spacing. At low
# density the step is a small part of the spacing (1.5 % for 64 electrons in 3D at rs = 100: 1,600 moves).
BURN_BLOCK = 50
HEG = dict(n_chains=128, n_burn=2000, thin=8, block=32, min_samples=65536, target_acc=0.5, burn_paths=4.0)


def burn_moves(cell: Cell, step: float, n_burn: int, burn_paths: float) -> int:
    """Burn-in moves at this step: n_burn, or burn_paths times (spacing / step)^2 / dim if that is more, up to 10
    n_burn. A random walk of Gaussian steps covers the electron spacing in (spacing / step)^2 / dim moves. The upper
    limit ends the burn-in of a state that accepts nothing, whose step goes to zero."""
    paths = burn_paths * (spacing(cell) / max(step, 1e-9 * spacing(cell))) ** 2 / cell.dim
    return int(max(n_burn, min(10 * n_burn, np.ceil(paths))))


def step_limit(cell: Cell) -> float:
    """One longest cell vector. Larger wrapped Gaussians are already nearly uniform.

    When the target accepts even a uniform redraw, uncapped adaptation can reach
    1e17 cell lengths and discard the fractional coordinates in double precision.
    """
    return float(np.linalg.norm(cell.A, axis=1).max())


def _wrap_positions(x, A, Ainv, n, dim):
    import jax.numpy as jnp
    r = x.reshape(x.shape[0], n, dim)
    f = r @ Ainv
    return ((f - jnp.floor(f)) @ A).reshape(x.shape[0], -1)


def _displacement(key, shape, n, dim, moves):
    from .molecule import _displacement as d
    return d(key, shape, n, dim, moves)


def _uniform_refresh(key, x, la, A, n, dim, logabs):
    """Exact independence Metropolis proposal, uniform over the periodic cell.

    The proposal density is constant in both directions, so only the ratio
    of squared wavefunction magnitudes enters acceptance. Never force a reset.
    """
    import jax
    import jax.numpy as jnp
    k1, k2 = jax.random.split(key)
    y = (jax.random.uniform(k1, (x.shape[0], n, dim), dtype=x.dtype) @ A).reshape(x.shape)
    lb = logabs(y)
    acc = jnp.isfinite(lb) & (jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la))
    return jnp.where(acc[:, None], y, x), jnp.where(acc, lb, la), acc


def _energy_batches(xs, eloc, chunk, workers, expired):
    """Return ordered, bounded batches or a stop reason and actual evaluated row count."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import jax

    def evaluate_chunk(x):
        return jax.device_get(eloc(x))

    # Synchronize at each CPU window. A full 4096-row block can take hours.
    # Keep the existing accelerator pipeline of at most eight chunks.
    parallel = workers > 1
    width = min(workers if parallel or jax.default_backend() == "cpu" else 8,
                (len(xs) + chunk - 1) // chunk)
    out = []
    rows = 0
    with (ThreadPoolExecutor(max_workers=width) if parallel else nullcontext()) as pool:
        for start in range(0, len(xs), width * chunk):
            if expired():
                return None, "time", rows
            group = (xs[i:i+chunk] for i in range(start, min(start+width*chunk, len(xs)), chunk))
            if parallel:
                results = list(pool.map(evaluate_chunk, group))
            else:
                results = jax.device_get([eloc(x) for x in group])
            rows += min(len(xs) - start, width * chunk)
            for vals in results:
                for key, vector in zip(("energy", "t_lap", "t_grad"), vals, strict=True):
                    if not np.isfinite(vector).all():
                        return None, "nonfinite_" + key, rows
            if expired():
                return None, "time", rows
            out.extend(results)
    return tuple(np.concatenate([o[j] for o in out]) for j in range(3)), None, rows


def collect(model, variables, cell: Cell, *, seed: int, n_chains: int, n_burn: int, thin: int,
            block: int, min_samples: int, max_seconds: float, chunk: int = 64,
            method: str = "fwdlap", target_acc: float = 0.5, log: Callable = print, moves: str = "all",
            burn_paths: float = 0.0, refresh_burnin: bool = False, band_probe=None,
            heg_workers: int | str = 1, kernel=None, spin_swaps: bool = False,
            checkpoint=None, kernel_problem=None, rejected=None) -> dict:
    """Chains from uniform random positions; returns e_loc, logabs (n_chains, n_steps), the
    fraction of recorded samples that moved per chain and block, the step and the gate samples.
    kernel (heg_kernels): compiled code for the moves and the recorded local energies. It is compared with the state
    before the first move, and if they differ the ordinary code runs instead. heg_workers "auto": auto_workers.
    spin_swaps: exchanges of an up and a down electron between the moves (heg_spins.Swaps), if there are both.
    checkpoint (resume.Checkpoint): saves the run at most hourly, at the end of burn-in and after the last block, and
    continues a stopped one with the same numbers (heg_resume.py)."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    n, dim = cell.n, cell.dim
    A, Ainv = jnp.asarray(cell.A), jnp.asarray(np.linalg.inv(cell.A))
    if heg_workers != "auto" and (type(heg_workers) is not int or heg_workers < 1):
        raise ValueError("expected a positive number of HEG workers")
    if heg_workers not in ("auto", 1) and jax.default_backend() != 'cpu':
        raise ValueError("multiple HEG workers require the CPU backend")
    if kernel is not None and refresh_burnin:
        raise ValueError("a compiled kernel does not go with the burn-in redraw")
    ewald = cell.coulomb()
    lp = jax.jit(logpsi_fn(model, variables))
    eloc = jax.jit(local_energy_parts_fn(model, variables, cell, ewald, method))

    def logabs(x):
        return jnp.real(logpsi_fn(model, variables)(x))

    @jax.jit
    def move(key, x, la, step):
        k1, k2 = jax.random.split(key)
        y = _wrap_positions(x + step * _displacement(k1, x.shape, n, dim, moves), A, Ainv, n, dim)
        lb = logabs(y)
        acc = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la)
        return jnp.where(acc[:, None], y, x), jnp.where(acc, lb, la), acc

    def run(key, x, la, step, k):
        def body(c, kk):
            x, la = c
            x, la, a = move(kk, x, la, step)
            return (x, la), a
        (x, la), a = jax.lax.scan(body, (x, la), jax.random.split(key, k))
        return x, la, a.mean(0)
    run = jax.jit(run, static_argnums=4)

    @jax.jit
    def refresh(key, x, la):
        return _uniform_refresh(key, x, la, A, n, dim, logabs)

    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    x = (jax.random.uniform(k0, (n_chains, n, dim)) @ A).reshape(n_chains, -1)
    t0 = time.perf_counter() - (rejected["wall_s"] if rejected else 0.)
    check = None
    if kernel is not None:
        from . import heg_kernels as HK
        draws = HK.make_draws(n_chains, n, dim, moves)
        # The reference takes the derivatives by automatic differentiation in both measurements.
        check = HK.Check(kernel, lp, eloc if method != "fdpsi" else
                         jax.jit(local_energy_parts_fn(model, variables, cell, ewald, "revrev")))
        if check.amplitudes(np.asarray(x)) & check.energies_of(x, HK.CHECK_ROWS["start"], chunk, HK.START_RTOL):
            log(f"[heg] compiled kernel {kernel.name}: equal to the packaged state on the start configurations")
        else:
            kernel_problem = f"{kernel.name}: {check.problem}"
            log(f"[heg] compiled kernel not used, the ordinary code runs instead. {kernel_problem}")
            kernel = check = None

    energy_chunks = eloc
    if kernel is not None:
        heg_workers = 1                 # the kernel runs its own threads

        def run(key, x, la, step, k):  # noqa: F811  the same moves with the same random numbers, evaluated by the kernel
            total = np.zeros(n_chains)
            for d in draws(key, k):
                x, la, a = kernel.moves(x, la, step, d, moves == "one")
                total += a
            real = jnp.zeros(1, bool).mean().dtype.type         # a.mean(0) above as XLA compiles it, to the last bit:
            return x, la, total.astype(real) * real(1 / k)      # the step size follows from it

        scored = []

        def energy_chunks(x):
            *parts, own = kernel.energy(x)
            scored.append(np.asarray(own))
            return tuple(parts)
    elif heg_workers == "auto":
        from .molecule import auto_workers
        energy_chunks, heg_workers = auto_workers(eloc, chunk, n * dim, min(n_chains * block, min_samples))
        log(f"[heg] {heg_workers} local-energy workers of chunk {chunk}")

    la = logabs(x) if kernel is None else kernel.logpsi(x)[1]
    swaps = warm_up_swaps = None
    if spin_swaps and 0 < cell.n_up < n:
        from . import heg_spins
        value = jax.jit(logabs)
        swaps = heg_spins.Swaps(cell, value if kernel is None else lambda y: kernel.logpsi(y)[1], seed)
    step = (0.3 if moves == "all" else 1.0) * float(np.mean(np.linalg.norm(cell.A, axis=1))) / n ** (1.0 / dim)
    max_step = step_limit(cell)
    done = refresh_attempted = refresh_accepted = 0
    completed = 0

    # Repeat check (v1.11): log|psi| of samples the sampler accepted, asked again together with samples of
    # earlier blocks, must equal the value the sampler used (score.py's REPEAT_CHECK).
    from .score import REPEAT_CHECK
    rng = np.random.default_rng([int(seed), 0x51EC])
    rep_x = np.zeros((0, n * dim))
    rep_l = np.zeros(0)
    rep_n, rep_worst = 0, 0.0

    e_blocks, tl_blocks, tg_blocks, l_blocks, m_blocks = [], [], [], [], []
    cols = _compression_columns(n_chains, block, min_samples)
    # Unfilled columns can go to disk during burn-in or before their block.
    comp = np.zeros((n_chains, len(cols), n*dim), dtype=x.dtype)
    prev = np.asarray(x)
    burned = False
    keep = None
    if checkpoint is not None:
        from .heg_resume import GasCheckpoint, route_of
        from .molecule import kinetic_name, paths_methods
        keep = GasCheckpoint(checkpoint, (lambda y: logabs(y)) if kernel is None else (lambda y: kernel.logpsi(y)[1]),
                             route_of(kernel), n_chains, block, len(range(0, block, max(block // 4, 1))), len(cols),
                             n * dim, min_samples, lambda step: burn_moves(cell, step, n_burn, burn_paths),
                             refresh=refresh_burnin, band_probe=band_probe, check=check,
                             # Replay must not append a second set of amplitudes to the next block.
                             energies=eloc if kernel is None else lambda y: kernel.energy(y)[:3], chunk=chunk,
                             swaps=swaps, moves=moves, seed=seed, max_step=max_step,
                             derivatives=[kinetic_name(model, m) for m in paths_methods(model, method)])

    def save(force=False):
        if keep is None:
            return
        extra = {}
        if band_probe is not None:
            extra.update(band_reason=band_probe.reason, band_count=band_probe.count,
                         band_origin=band_probe.energy_origin)
        if check is not None:
            extra.update(check_worst=check.worst, check_rows=check.rows, check_spared=check.spared,
                         check_problem=check.problem, check_share=check.share)
        if swaps is not None:
            extra.update(exchanges=dict(protocol=heg_spins.PROTOCOL, per_sample=heg_spins.SWAPS,
                                        warm_up=warm_up_swaps, all=swaps.report()))
        keep.save(x, la, key, dict(step=float(step), done=done, b=len(e_blocks), burned=burned,
                                  completed=completed, wall=time.perf_counter() - t0, kernel_problem=kernel_problem,
                                  refresh_attempted=refresh_attempted, refresh_accepted=refresh_accepted,
                                  rep_n=rep_n, rep_worst=rep_worst, **extra),
                  dict(e_b=e_blocks, tl_b=tl_blocks, tg_b=tg_blocks, l_b=l_blocks, m_b=m_blocks, comp=comp,
                       prev=prev, rep_x=rep_x, rep_l=rep_l,
                       band_total=None if band_probe is None else band_probe.total), rng, log, force)

    # Only a kernel rejected in this invocation may start fresh over its own progress.
    if keep is not None and rejected is None:
        saved = keep.load(x, la, key)
        if saved is not None:
            (x, la, key), old, arr, rng = saved
            step, done, burned = old["step"], old["done"], old["burned"]
            refresh_attempted, refresh_accepted = old["refresh_attempted"], old["refresh_accepted"]
            rep_n, rep_worst = old["rep_n"], old["rep_worst"]
            e_blocks, tl_blocks, tg_blocks, l_blocks, m_blocks = (
                list(arr[k]) for k in ("e_b", "tl_b", "tg_b", "l_b", "m_b"))
            comp, prev, rep_x, rep_l = (np.asarray(arr[k]) for k in ("comp", "prev", "rep_x", "rep_l"))
            completed = len(e_blocks) * n_chains * block
            t0 -= old["wall"]
            if band_probe is not None:
                band_probe.reason, band_probe.count = old["band_reason"], old["band_count"]
                band_probe.energy_origin = old["band_origin"]
                band_probe.total = None if "band_total" not in arr else np.asarray(arr["band_total"])
            if swaps is not None:
                warm_up_swaps = old["exchanges"]["warm_up"]
                totals = old["exchanges"]["all"]
                swaps.tried, swaps.accepted = totals["tried"], totals["accepted"]
            if check is not None:
                check.share = dict(old["check_share"])
                check.worst, check.rows = dict(old["check_worst"]), dict(old["check_rows"])
                check.spared, check.problem = dict(old["check_spared"]), old["check_problem"]
            log(f"[heg] continued: {done} burn-in moves and {completed} samples after {old['wall'] / 3600:.2f} h")

    def expired():
        return time.perf_counter() - t0 > max_seconds

    def incomplete(reason, stage, partial=0):
        # No estimated energy from a timed-out prefix, even with earlier complete blocks.
        log(f"[heg] {reason} during {stage}, {completed} complete draws, "
            f"{partial} energy rows evaluated in the unfinished block")
        return dict(incomplete=True, stop=reason, failed_stage=stage, n_samples=completed,
                    partial_energy_rows=partial, n_chains=n_chains, n_steps=completed // n_chains,
                    n_burn=done, step=step, thin=thin, block=block, seed=seed,
                    burnin_refresh_attempted=refresh_attempted, burnin_refresh_accepted=refresh_accepted,
                    wall_s=time.perf_counter() - t0, heg_workers=heg_workers,
                    **({"kernel_check": check.report()} if check else {}))

    while done < burn_moves(cell, step, n_burn, burn_paths):      # step tuned during burn-in only
        if (done or rejected is not None) and expired():
            return incomplete("time", "burn")
        if refresh_burnin and done:
            # At least one Gaussian block follows every redraw; its acceptance
            # is not included in the Gaussian step-size adaptation.
            key, kr = jax.random.split(key)
            x, la, ar = refresh(kr, x, la)
            refresh_attempted += n_chains
            refresh_accepted += int(ar.sum())
        key, k = jax.random.split(key)
        x, la, acc = run(k, x, la, step, BURN_BLOCK)
        step = min(max_step, step * float(np.exp(np.mean(np.asarray(acc)) - target_acc)))
        done += BURN_BLOCK
        if swaps is not None:                       # one for each move of all electrons
            x, la = swaps.go(x, la, heg_spins.warm_up(done, n, moves) - swaps.tried)
        if expired():
            save()
            return incomplete("time", "burn")
        save()
    # Burn-in motion is not production mobility. Start at the true endpoint,
    # including a restart on the last burn step before the forced save.
    if not burned:
        prev = np.asarray(x).copy()
        warm_up_swaps = swaps.report() if swaps else None
    burned = True
    save(force=True)                          # the end of burn-in
    log(f"[heg] burn-in {done} moves, step {step:.4g} bohr, {time.perf_counter() - t0:.1f} s"
        + (f", {warm_up_swaps['accepted']:.0f} of {warm_up_swaps['tried']} spin exchanges per chain accepted" if swaps else ""))

    if refresh_burnin:
        log(f"[heg] burn-in uniform proposals accepted {refresh_accepted}/{refresh_attempted}")

    stop = "budget"
    while completed < min_samples:
        xs, ls, went = [], [], []
        before = x
        for _ in range(block):
            if expired():
                return incomplete("time", "sampling")
            key, k = jax.random.split(key)
            x, la, _ = run(k, x, la, step, thin)
            if swaps is not None:                                   # the mobility gate judges the moves alone
                went.append(np.any(np.asarray(x) != np.asarray(before), axis=-1))
                x, la = swaps.go(x, la, heg_spins.SWAPS)
                before = x
            xs.append(x)
            ls.append(la)
        # Transfer one bounded block together, with the exact same key
        # stream, moves, acceptance decisions and configuration order.
        xs, ls = jax.device_get((xs, ls))
        xs = np.stack(xs, 1)                                   # (chains, block, n * dim)
        ls = np.stack(ls, 1)
        if not np.isfinite(xs).all() or not np.isfinite(ls).all():
            return incomplete("nonfinite_sample", "sampling")
        moved = np.empty((n_chains, block), dtype=bool)
        moved[:, 0] = np.any(xs[:, 0] != prev, axis=-1)
        moved[:, 1:] = np.any(xs[:, 1:] != xs[:, :-1], axis=-1)
        if went:
            moved = np.stack(went, 1)
        q = max(block // 4, 1)                                      # mobility per quarter block
        m_blocks.extend(moved[:, i:i + q].mean(1) for i in range(0, block, q))
        # Views would keep each full position block alive until scoring.
        prev = xs[:, -1].copy()
        first = completed // n_chains
        lo, hi = np.searchsorted(cols, [first, first + block])
        for dest in range(lo, hi):
            comp[:, dest] = xs[:, cols[dest] - first]
        energies, reason, rows = _energy_batches(xs.reshape(-1, n * dim), energy_chunks,
                                                 chunk if kernel is None else 512, heg_workers, expired)
        if reason:
            return incomplete(reason, "local_energy", rows)
        e, tl, tg = energies
        if check is not None:                                       # the code of the energies against that of the moves
            own, scored[:] = np.concatenate(scored), []
            if not check.scored(own, ls.reshape(-1)):
                log(f"[heg] kernel {kernel.name}: {check.problem}")
                return incomplete("kernel_mismatch", "sampling", rows)
        e_blocks.append(e.reshape(n_chains, block))
        if band_probe is not None:
            band_probe.add(xs, e_blocks[-1])
        tl_blocks.append(tl.reshape(n_chains, block))
        tg_blocks.append(tg.reshape(n_chains, block))
        l_blocks.append(ls)
        pick = rng.choice(n_chains * block, size=min(REPEAT_CHECK["n_block"], n_chains * block), replace=False)
        new_x, new_l = xs.reshape(-1, n * dim)[pick], ls.reshape(-1)[pick]
        both = np.concatenate([new_x, rep_x])
        again = lp(jnp.asarray(both))
        d = np.asarray(jnp.real(again)) - np.concatenate([new_l, rep_l])
        rep_n += len(d)
        scale = np.maximum(1.0, np.abs(np.concatenate([new_l, rep_l])))
        rep_worst = float(np.maximum(rep_worst, np.max(np.abs(d) / scale)))
        rep_x = np.concatenate([rep_x, new_x])[-REPEAT_CHECK["keep"]:]
        rep_l = np.concatenate([rep_l, new_l])[-REPEAT_CHECK["keep"]:]
        if not rep_worst <= REPEAT_CHECK["tol"]:
            log(f"[heg] repeat check: log|psi| of a sample changed by {rep_worst:.2e}")
            return incomplete("state_not_repeatable", "repeat", rows)
        if check is not None:
            if not check.amplitudes(both, again) & (completed > 0 or check.energies_of(both, HK.CHECK_ROWS["first"], chunk)):
                log(f"[heg] kernel {kernel.name}: {check.problem}")
                return incomplete("kernel_mismatch", "sampling", rows)
        completed += n_chains * block
        from . import progress
        progress.report(completed, min_samples, time.perf_counter() - t0)
        if expired():
            save()
            return incomplete("time", "block")
        save(force=completed >= min_samples)  # hourly, and always after the last block
    e = np.concatenate(e_blocks, 1)
    tl = np.concatenate(tl_blocks, 1)
    la = np.concatenate(l_blocks, 1)
    tg, acc = np.concatenate(tg_blocks, 1), np.stack(m_blocks, 1)
    wall = time.perf_counter() - t0                 # includes the last forced save, also on a restart
    if wall > max_seconds:
        return incomplete("time", "block")
    return {"e_loc": np.real(e), "e_loc_imag": np.imag(e), "t_lap": tl, "t_grad": tg,
            "repeat_check": {"n": rep_n, "max_diff": rep_worst, "tol": REPEAT_CHECK["tol"],
                             "pass": bool(rep_worst <= REPEAT_CHECK["tol"])},
            "logabs": la, "acc": acc,
            "imag_max": float(np.max(np.abs(np.imag(e)))), "wall_s": wall,
            "step": step, "stop": stop, "seed": seed, "n_burn": done, "thin": thin, "block": block,
            "burnin_refresh_attempted": refresh_attempted, "burnin_refresh_accepted": refresh_accepted,
            **({"spin_swaps": {"warm_up": warm_up_swaps, "all": swaps.report(), "per_sample": heg_spins.SWAPS,
                              "protocol": heg_spins.PROTOCOL}} if swaps else {}),
            "gate_samples": prev[: min(16, n_chains)], "compression_samples": comp,
            "compression_t_lap": np.take(tl, cols, axis=1)[:, :, None],
            "compression_logabs": np.take(la, cols, axis=1)[:, :, None],
            "compression_e": np.take(e.real, cols, axis=1)[:, :, None],
            "ewald": ewald, "logpsi": FittingRows(lp), "energy_fn": eloc, "kernel_check": check, "kernel_problem": kernel_problem,
            "heg_workers": heg_workers,
            "device": str(jax.devices()[0]), "jax": jax.__version__}


def _crowded_starts(cell, ser, seed, log, kernel):
    from . import heg_crowding
    fast = (lambda x: kernel.logpsi(x)[1]) if kernel is not None else None
    result = heg_crowding.after_score(cell, ser, seed=seed, log=log, fast=fast)
    if fast is not None and result["verdict"] == heg_crowding.NOT_RUN and cell.n >= 3:
        # The compiled walk can leave the domain tested by ordinary starts.
        log("[heg] retrying crowded starts with the packaged state")
        return dict(heg_crowding.after_score(cell, ser, seed=seed, log=log), kernel_fallback=result["detail"])
    return result


def _spin_order(cell, ser, seed, moves, log, kernel):
    from . import heg_spins
    if kernel is None:
        return heg_spins.after_score(cell, ser, seed=seed, moves=moves, log=log)
    result = heg_spins.after_score(cell, ser, seed=seed, moves=moves, log=log, fast=lambda x: kernel.logpsi(x)[1],
                                   energy=lambda x: kernel.energy(x)[0])
    if result["verdict"] == heg_spins.NOT_RUN:
        log("[heg] retrying the spin order with the packaged state")
        return dict(heg_spins.after_score(cell, ser, seed=seed, moves=moves, log=log), kernel_fallback=result["detail"])
    return result


def sampler_description(moves, chains, thin, target_acc, refresh, kernel=None, exchanges=None):
    desc = (f"{'one-electron' if moves == 'one' else 'all-electron'} Gaussian Metropolis, {chains} chains, "
            f"{thin} moves per sample, step tuned to acceptance {target_acc} in burn-in")
    if refresh:
        desc += ", exact uniform redraw between burn-in blocks"
    if kernel is not None:
        desc += f", log|psi| and local energy by the compiled kernel {kernel}"
    if exchanges is not None:
        desc += f", {exchanges} exchanges of an up and a down electron per sample and chain, more in the warm-up"
    return desc


def evaluate(inst: dict, model, variables, *, seed: int, max_hours: float = 12.0,
             min_samples: int | None = None, method: str | None = None, state_id: str = "",
             log: Callable = print, second: bool = False, chunk: int = 64,
             heg_residuals: bool = False, kernel=None, crowding: bool = True, spin_swaps: bool = False,
             checkpoint=None, **overrides) -> dict:
    """Score one electron-gas state: the scorecard of measure.scorecard plus the physics gates. second (v1.12): the
    second measurement, with one-electron moves and the other Laplacian (molecule.kinetic_methods). kernel: a
    heg_kernels.Kernel for the sampler's log|psi| and the recorded local energies, which makes the card accelerated,
    or "auto" for the one that covers the state. The ordinary code runs where none does or where it differs from the
    state, and card["speedups"] says why. heg_workers: a number or "auto". spin_swaps: exchanges of an up and a down
    electron between the moves of the sampler, another protocol than without (heg_spins.PROTOCOL)."""
    from . import measure as Me
    from .molecule import kinetic_methods, kinetic_name
    cell = cell_from_instance(inst)
    cfg = dict(HEG, **overrides)
    workers = cfg.get("heg_workers", 1)
    if workers != 1:
        import jax
        if workers != "auto" and (type(workers) is not int or workers < 1):
            raise ValueError("expected a positive number of HEG workers")
        if workers != "auto" and jax.default_backend() != "cpu":
            raise ValueError("multiple HEG workers require the CPU backend")
    cfg["thin"] = max(cfg["thin"], cell.n)
    cfg["n_burn"] = max(cfg["n_burn"], 20 * cell.n)
    method = method or kinetic_methods(model, second)[0]
    moves = "one" if second else "all"
    if moves == "one":          # a one-electron move moves 1/N of the electrons: N times the burn-in moves
        cfg["n_burn"] *= cell.n
        cfg["burn_paths"] *= cell.n
    budget = min_samples or cfg["min_samples"]
    refresh_burnin = bool(cfg.get("refresh_burnin", False))
    desc = sampler_description(moves, cfg["n_chains"], cfg["thin"], cfg["target_acc"], refresh_burnin)
    log(f"[heg] {inst['instance_id']}: {desc}; budget {budget} samples; cap {max_hours} h; seed {seed}")
    band_probe = None
    if heg_residuals:
        from .heg_bands import BandProbe
        band_probe = BandProbe(cell)
    given, problem = kernel, None
    if checkpoint is not None and checkpoint.path.exists():
        from .resume import CannotContinue
        saved = checkpoint._read()[0].get("scalars", {})
        if not isinstance(saved, dict) or not isinstance(saved.get("route"), str):
            raise CannotContinue("missing electron-gas evaluation route")
        if saved["route"] == "ordinary" and given is not None:
            problem = saved.get("kernel_problem")
            if not isinstance(problem, str) or not problem:
                raise CannotContinue("missing reason for the ordinary electron-gas route")
            kernel = None
            log(f"[heg] keeping the ordinary code from the checkpoint: {problem}")
    if kernel == "auto":
        from . import heg_kernels as HK
        kernel, problem = HK.automatic(inst, variables, refresh_burnin)
        log(f"[heg] compiled kernel {kernel.name} covers this state" if kernel else
            f"[heg] no compiled kernel, the ordinary code runs: {problem}")

    def series(kernel, rejected=None):
        return collect(model, variables, cell, seed=seed, n_chains=cfg["n_chains"], n_burn=cfg["n_burn"],
                       thin=cfg["thin"], block=cfg["block"], min_samples=budget, max_seconds=max_hours * 3600,
                       method=method, target_acc=cfg["target_acc"], log=log, moves=moves, chunk=chunk,
                       burn_paths=cfg["burn_paths"], refresh_burnin=refresh_burnin, band_probe=band_probe,
                       # A compiled kernel owns mutable state and already uses OpenMP.
                       heg_workers=1 if kernel is not None else workers, kernel=kernel, spin_swaps=spin_swaps,
                       checkpoint=checkpoint, kernel_problem=problem, rejected=rejected)
    ser = series(kernel)
    problem = problem or ser.get("kernel_problem")
    if ser.get("stop") == "kernel_mismatch":
        problem = f"{kernel.name}: {ser['kernel_check']['problem']}, seen after {ser['n_samples']} samples"
        log(f"[heg] compiled kernel dropped, the run starts again with the ordinary code. {problem}")
        if heg_residuals:
            band_probe = BandProbe(cell)
        if checkpoint is not None and checkpoint.resumed_at:
            # Those stops belonged to the discarded fast trajectory, not the ordinary draws.
            problem += f", rejected kernel restarts: {checkpoint.resumed_at}"
            checkpoint.resumed_at = []
        ser = series(None, rejected=ser)
    if problem:
        kernel = None
    # Workers: of the local energies, and with a kernel of the closing kinetic check, the one job it leaves them.
    used = ser.get("heg_workers", 1) if kernel is None or workers == "auto" else workers
    accelerated = {}
    if given is not None:
        accelerated["speedups"] = {"heg_kernel": {"used": kernel is not None, "why_not": problem}, "heg_workers": used}
    if kernel is not None:
        from . import research as R
        accelerated.update(evidence="accelerated", evaluator=f"compiled kernel {kernel.name}",
                           heg_kernel=dict(kernel.describe(), verifier_commit=R.revision()))
    if ser.get("incomplete"):
        report = ser.pop("kernel_check", None)
        if kernel is not None:
            accelerated["heg_kernel"]["check"] = report
        return dict(ser, **accelerated, instance_id=inst["instance_id"], state_hash=Me.state_hash(variables),
                    variant="second" if second else "first", moves=moves, budget_samples=budget,
                    gates=[dict(name=ser["stop"], status="fail", detail=ser["failed_stage"])],
                    energy_total=None, energy_per_site=None, sigma_total=None, sigma_per_site=None,
                    __METRIC__=None, qualified=False, status="fail",
                    **({"heg_workers": used} if "heg_workers" in cfg else {}))
    from .molecule import KINETIC_PATHS_SAMPLES, kinetic_estimators_gate, kinetic_paths, paths_methods
    if "spin_swaps" in ser:
        accelerated["spin_swaps"] = ser["spin_swaps"]
    desc = sampler_description(moves, cfg["n_chains"], ser["thin"], cfg["target_acc"], refresh_burnin,
                               kernel.name if kernel is not None else None, ser.get("spin_swaps", {}).get("per_sample"))
    card = Me.scorecard(inst, ser, state_id=state_id or Me.state_hash(variables), sampler_desc=desc)
    card.update(thin=ser["thin"], repeat_check=ser["repeat_check"])
    captured = {}
    methods = paths_methods(model, method)
    gates = ([hamiltonian_gate(cell, ser["ewald"]),
              kinetic_paths(lambda m: local_energy_parts_fn(model, variables, cell, ser["ewald"], m),
                            spread_pick(ser["compression_samples"], KINETIC_PATHS_SAMPLES), methods,
                            chunk=min(chunk, 64), sigma=card["sigma_total"],
                            primary=ser["energy_fn"] if getattr(model, "exported", False) else None,
                            recorded=spread_pick(ser["compression_t_lap"], KINETIC_PATHS_SAMPLES)[:, 0], capture=captured,
                            workers=workers, names=tuple(kinetic_name(model, m) for m in methods)),
              kinetic_estimators_gate(ser["t_lap"], ser["t_grad"]),
              *continuity_gates(ser["logpsi"], ser["gate_samples"], cell.n, cell.dim, heg_path_vector(cell),
                                length=spacing(cell), seed=seed, what=" along a cell diagonal"),
              compression_gate(ser["logpsi"], ser["compression_samples"], cell.n, cell.dim, cell=cell,
                               n_up=cell.n_up, seed=seed),
              {"name": "repeat", "value": ser["repeat_check"]["max_diff"], "pass": ser["repeat_check"]["pass"],
               "detail": f"log|psi| of {ser['repeat_check']['n']} samples asked again = the sampler's value "
                         f"(tol {ser['repeat_check']['tol']:g})"}]
             + state_gates(ser["logpsi"], cell, ser["gate_samples"], seed=seed))
    if kernel is not None:
        # kinetic_paths took both kinetic energies of these samples again from the packaged state
        check = ser["kernel_check"]
        ad = captured.get("fresh" if methods[0] != "fdpsi" else "independent")
        picked = {k: spread_pick(ser[f"compression_{k}"], KINETIC_PATHS_SAMPLES) for k in ("samples", "t_lap", "e")}
        same = ad is not None and check.recorded(picked["t_lap"][:, 0], ad)
        pe = potential_energies(ser["ewald"], cell.n, picked["samples"])
        same &= check.potential((picked["e"] - np.real(picked["t_lap"]))[:, 0], pe)
        report = check.report()
        gates.append({"name": "heg_kernel", "value": max(report["worst"].values()), "pass": bool(same and report["pass"]),
                      "detail": report["problem"] or f"{kernel.name} equals the packaged state on " + ", ".join(
                          f"{k} of {v} samples (largest difference {report['worst'][k]:.1e})" for k, v in report["rows"].items())})
        accelerated["heg_kernel"]["check"] = report
        used = next(g for g in gates if g["name"] == "kinetic_paths").get("workers", 1) if workers == "auto" else workers
        if given is not None:
            accelerated["speedups"]["heg_workers"] = used
    card.update(accelerated)
    from . import heg_crowding
    fast_kernel = kernel if kernel is not None and report["pass"] and same else None
    card["heg_crowding"] = (_crowded_starts(cell, ser, seed, log, fast_kernel) if crowding else
                            heg_crowding.unavailable("skipped on request", log))
    gates.append(heg_crowding.gate(card["heg_crowding"]))
    from . import heg_spins
    card["heg_spin_order"] = _spin_order(cell, ser, seed, moves, log, fast_kernel)
    gates.append(heg_spins.gate(card["heg_spin_order"]))
    card["state_hash"] = Me.state_hash(variables)
    card["physics_gates"] = gates
    card["stop"] = ser["stop"]
    card["step_bohr"] = ser["step"]
    card["minimum_burn"] = cfg["n_burn"]
    card["burn_cap_reached"] = ser["n_burn"] >= 10 * cfg["n_burn"]
    card["local_energy"] = (f"verifier Ewald (kappa {ser['ewald'].kappa:.6g}) + kinetic by {method} "
                            f"({kinetic_name(model, method)})") if kernel is None else (
                            f"compiled kernel {kernel.name}: its own Ewald sum and forward Laplacian")
    card["variant"] = "second" if second else "first"
    card["moves"] = moves
    if "heg_workers" in cfg:
        card["heg_workers"] = used
    if refresh_burnin:
        card["burnin_refresh"] = {"attempted": ser["burnin_refresh_attempted"],
                                  "accepted": ser["burnin_refresh_accepted"]}
    card["budget_samples"] = budget
    if not all(g["pass"] for g in gates):
        card["status"] = "fail"
    elif card["status"] == "pass" and any(g.get("status") == "warn" for g in gates):
        card["status"] = "warn"
    card["qualified"] = bool(card["status"] != "fail" and card["stop"] == "budget")
    card["__METRIC__"] = card["energy_per_site"]
    card["scorer"] = "qrec_verify.continuum v1.14.3"
    from .heg_diagnostics import diagnose
    card["heg_diagnostics"] = diagnose(cell, ser, captured, methods, chunk, residuals=heg_residuals)
    if isinstance(ser["logpsi"], FittingRows):
        split = ser["logpsi"].report()
        if split:
            card["closing_logpsi"] = split
            log(f"[heg] closing log psi: {split['splits']} splits, {split['allocation_retries']} allocation retries")
    if band_probe is not None:
        card["heg_diagnostics"]["bands"] = band_probe.report()
    for alert in card["heg_diagnostics"]["kinetic"]["alerts"]:
        log(f"[heg] advisory {alert} (see heg_diagnostics)")
    return card
