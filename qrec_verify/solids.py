"""Hydrogen solids: electrons in a periodic cell with fixed protons, QMBL track 3 `Solid` with `basis: none`.

A state is a function of the electron positions with the electron gas's interface: x of shape (batch, N * 3), Cartesian
coordinates in bohr in the frame of the instance's `cell` (rows are the cell vectors) and `geometry`, the N_up spin-up
electrons first; it returns log psi or (sign, log|psi|). Moving one electron by a cell vector leaves psi as it is (Gamma).

Hamiltonian (QMBL RULES.md 13.1, 13.2), hartree per cell; the stored energy is the total, the shown one per atom:

    H = -1/2 sum_i lap_i + 1/2 sum'_{a b} q_a q_b sum_R 1 / |r_a - r_b + R|     over all electrons and protons and all images,

summed by Ewald with a conducting boundary, as for the electron gas. The cell is neutral, so no background is needed. The code
adds three parts that each have one and that cancel it together: electrons among themselves (the electron gas's energy with its
Madelung term), protons among themselves (a constant), and electrons with protons.

The chains, kinetic energies and most gates are continuum.py's. New here: the attraction, compression of single electrons to
the protons, a finite-difference step that shrinks at a proton, and a floor.

Floor (a proof but for one number, e(a), that a differential equation solver gives; see _neumann_level). Spread the charge of every particle over a sphere of radius a. The energy of the spread neutral
charges with their self energies 1 / (2 a) is a sum of squares, so it is positive. Spreading lowers the repulsion of two equal
charges, and changes the energy of an electron and a proton only below the distance 2 a, by
phi(r) = 1 / r - 1 / a + r / (4 a^2). So H >= sum_i [-1/2 lap_i - sum_I phi(|r_i - R_I|)] - 2 N / (2 a). With 2 a at most half the
closest distance of protons the balls are apart, and the kinetic energy inside each is at least its Neumann value, so every
electron adds at least the lowest Neumann level e(a) of -1/2 lap - phi in one ball. E >= N (e(a) - 1 / a), at the best a.

Known states: Slater determinants of a few plane waves mixed by the protons, whose energy has a closed form (`planewave_state`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Callable

import numpy as np

from . import continuum as CT, molecule as MOL

STRUCTURES = {"sc": [[0, 0, 0]], "bcc": [[0, 0, 0], [.5, .5, .5]],
              "fcc": [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]}
STRUCTURES["diamond"] = STRUCTURES["fcc"] + [[a + .25 for a in p] for p in STRUCTURES["fcc"]]
KNOWN = {"formula", "structure", "supercell", "rs", "N_up", "N_dn", "basis", "twist", "cell", "geometry", "geometry_source",
         "geometry_label"}


@dataclass(frozen=True)
class Solid(CT.Cell):
    protons: np.ndarray = None        # (n_protons, 3), bohr

    def coulomb(self) -> "Coulomb":
        return Coulomb.of(self)

    def fd_step(self) -> Callable:
        """Batched x -> 1e-4 bohr, and at most 0.002 of the smallest distance of an electron to a proton or an electron."""
        import jax.numpy as jnp
        A, Ainv = jnp.asarray(self.A), jnp.asarray(np.linalg.inv(self.A))
        P, iu, n = jnp.asarray(self.protons), np.triu_indices(self.n, 1), self.n

        def near(d):
            f = d @ Ainv
            return jnp.linalg.norm((f - jnp.round(f)) @ A, axis=-1)

        def step(x):
            r = x.reshape(-1, n, 3)
            d = jnp.min(near(r[:, :, None] - P), axis=(1, 2))
            if n > 1:
                d = jnp.minimum(d, jnp.min(near(r[:, iu[0]] - r[:, iu[1]]), axis=-1))
            return jnp.minimum(1e-4, 2e-3 * d)
        return step


@dataclass(frozen=True)
class Coulomb(CT.Ewald):
    """The electron gas's Ewald sum plus the protons."""
    protons: np.ndarray = None
    proton_energy: float = 0.0

    @classmethod
    def of(cls, cell: Solid, **kw) -> "Coulomb":
        e = CT.Ewald.build(cell.A, **kw)
        return cls(**e.__dict__, protons=cell.protons, proton_energy=charges_energy(e, cell.protons, np.ones(len(cell.protons))))

    def energy_fn(self, n: int) -> Callable:
        import jax.numpy as jnp
        from jax.scipy.special import erfc
        electrons = super().energy_fn(n)
        A, Ainv = jnp.asarray(self.A), jnp.asarray(np.linalg.inv(self.A))
        images, P, G = jnp.asarray(self.images), jnp.asarray(self.protons), jnp.asarray(self.G)
        phase = self.protons @ self.G.T
        c, s = jnp.asarray(self.wG * np.cos(phase).sum(0)), jnp.asarray(self.wG * np.sin(phase).sum(0))
        kappa, const = self.kappa, self.proton_energy + n * len(self.protons) * self.bg

        def energy(x):
            r = x.reshape(n, 3)
            f = (r[:, None] - P) @ Ainv
            d = ((f - jnp.round(f)) @ A)[..., None, :] + images
            dist = jnp.sqrt(jnp.sum(d ** 2, -1))
            g = r @ G.T
            return (electrons(x) + const - jnp.sum(erfc(kappa * dist) / dist)
                    - jnp.sum(c * jnp.cos(g).sum(0) + s * jnp.sin(g).sum(0)))
        return energy


def charges_energy(e: CT.Ewald, pos: np.ndarray, q: np.ndarray) -> float:
    """Plain numpy: sum over pairs q_a q_b v(r_ab) + xi / 2 sum q^2, for point charges in one cell with a background."""
    out, Ainv = 0.5 * e.xi * float(np.sum(q * q)), np.linalg.inv(e.A)
    for a in range(len(pos)):
        d = pos[a] - pos[:a]
        f = d @ Ainv
        w = (f - np.rint(f)) @ e.A
        r = np.linalg.norm(w[:, None] + e.images, axis=-1)
        v = (CT._erfc(e.kappa * r) / r).sum(1) + np.cos(d @ e.G.T) @ e.wG - e.bg
        out += q[a] * float(q[:a] @ v)
    return out


def solid_of(inst: dict) -> Solid:
    iid, p = inst.get("instance_id"), inst.get("params") or {}
    if inst.get("model") != "Solid" or inst.get("boundary") != "P":
        raise ValueError(f"{iid}: not a periodic solid")
    if not isinstance(p.get("basis"), str) or p["basis"].lower() != "none" or p.get("formula") != "H":
        raise ValueError(f"{iid}: only hydrogen without a basis set is supported, not {p.get('formula')!r} in {p.get('basis')!r}")
    if set(p) - KNOWN:
        raise ValueError(f"{iid}: {sorted(set(p) - KNOWN)} are not known to this verifier and may change the Hamiltonian")
    if p.get("twist", "Gamma") not in (None, "Gamma"):
        raise ValueError(f"{iid}: twist {p['twist']!r}. Only the Gamma point is supported")
    geometry = p.get("geometry") or []
    if any(not isinstance(a, dict) or a.get("el") != "H" or np.shape(a.get("r")) != (3,) for a in geometry):
        raise ValueError(f"{iid}: every nucleus needs three coordinates and must be H")
    A = np.array(p.get("cell") or [], float)
    P = np.array([a["r"] for a in geometry], float)
    n_up, n_dn, n = p.get("N_up"), p.get("N_dn"), inst.get("n_sites")
    if A.shape != (3, 3) or not np.isfinite(A).all() or abs(np.linalg.det(A)) < 1e-3 or P.shape != (n, 3) or not np.isfinite(P).all():
        raise ValueError(f"{iid}: invalid cell or positions of the protons")
    if any(type(v) is not int or v < 0 for v in (n_up, n_dn)) or n_up + n_dn != n \
            or inst.get("n_electrons", n) != n:
        raise ValueError(f"{iid}: a neutral cell needs one electron for each proton")
    rs = (3 * abs(float(np.linalg.det(A))) / (4 * math.pi * n)) ** (1 / 3)
    if "rs" in p and abs(rs - float(p["rs"])) > 1e-6 * rs:
        raise ValueError(f"{iid}: the cell has rs {rs}, the instance says {p['rs']}")
    cell = Solid(3, n_up, n_dn, rs, A, np.zeros(3), P)
    if closest(cell) < 0.1:
        raise ValueError(f"{iid}: two protons closer than 0.1 bohr")
    return cell


def closest(cell: Solid) -> float:
    """The smallest distance between two protons, images included, wherever in space the positions are given."""
    Ainv = np.linalg.inv(cell.A)
    # Every vector up to the shortest cell vector has at most this many cells along each axis (distance of the planes of the cell).
    reach = np.linalg.norm(cell.A, axis=1).min() * np.linalg.norm(Ainv, axis=0)
    if reach.max() > 5:
        raise ValueError(f"a cell this skew (a short vector needs {reach.max():.0f} cells along an axis) is not supported, use a reduced one")
    f = (cell.protons[:, None] - cell.protons[None]) @ Ainv
    images = CT._grid(int(math.ceil(reach.max() + 0.5)), 3)
    d = np.linalg.norm(((f - np.round(f))[:, :, None] + images) @ cell.A, axis=-1)
    same = np.eye(len(cell.protons), dtype=bool)[:, :, None] & np.all(images == 0, axis=1)      # a proton and itself
    return float(d[~same].min())


def small_instance(structure: str, supercell: str, rs: float, n_up: int | None = None) -> dict:
    """QMBL's cube of nx x ny x nz conventional cells (cubic if they are equal) with L = (4 pi N / 3)^(1/3) rs."""
    reps = tuple(int(k) for k in supercell.split("x"))
    base = np.array(STRUCTURES[structure], float)
    n = len(base) * int(np.prod(reps))
    a = (4 * math.pi * n / 3 / np.prod(reps)) ** (1 / 3) * rs
    pos = [(base[b] + np.array(m)) * a for m in np.ndindex(*reps) for b in range(len(base))]
    up = (n + 1) // 2 if n_up is None else n_up
    return {"model": "Solid", "lattice": structure, "n_sites": n, "boundary": "P", "n_electrons": n,
            "params": {"formula": "H", "structure": structure, "supercell": supercell, "rs": rs, "N_up": up, "N_dn": n - up,
                       "basis": "none", "twist": "Gamma", "cell": np.diag(np.array(reps) * a).tolist(),
                       "geometry": [{"el": "H", "r": r.tolist()} for r in pos]},
            "rows": [], "instance_id": f"Solid/H-{structure}-{supercell}_{n}_P_rs{rs:g}_none"}


# ------------------------------------------------------------------ checks

@lru_cache(maxsize=None)
def _neumann_level(a: float) -> float:
    """Lowest level of -1/2 lap - phi in a ball of radius 2 a with zero slope at the wall, from the radial equation by shooting,
    lowered by 1e-6 of itself. Only the lowest level has a function without a node, which is checked. The number is as good
    as the solver (relative tolerance 1e-11), not an interval bound; the floor lies hartrees below the energies it guards."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    b = 2 * a

    def shoot(e):       # u = r f, f(0) = 1, u'' = -2 (e + phi) u
        return solve_ivp(lambda r, y: [y[1], -2 * (e * r + 1 - r / a + r * r / (4 * a * a)) * y[0] / r], (1e-9, b),
                         [1e-9, 1.0 - 2e-9], rtol=1e-11, atol=1e-13, method="DOP853")

    def wall(e):        # the wall has f' = 0, so b u'(b) = u(b)
        s = shoot(e)
        return b * s.y[1, -1] - s.y[0, -1]
    low = -0.5 - 1e-6                     # phi <= 1 / r, and the Neumann level can lie far below -1/2 in a small ball
    while wall(low) < 0:
        low *= 1.5
    e = brentq(wall, low, 0.0, xtol=1e-10)
    if np.min(shoot(e).y[0]) <= 0:
        raise ArithmeticError(f"level {e} in a ball of radius {b} has a node, so it is not the lowest")
    return e - 1e-6 * max(1.0, abs(e))


def floor(cell: Solid) -> float:
    top = closest(cell) / 4
    return cell.n * max(_neumann_level(a) - 1 / a for a in top * np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))


def coulomb_gate(cell: Solid, coulomb: Coulomb, x: np.ndarray, rtol: float = 1e-9) -> dict:
    """The compiled Coulomb energy against plain sums over all charges with another splitting."""
    import jax
    import jax.numpy as jnp
    v = np.asarray(jax.vmap(coulomb.energy_fn(cell.n))(jnp.asarray(x)))
    other = CT.Ewald.build(cell.A, n_img=3, tail=7.0)
    q = np.concatenate([-np.ones(cell.n), np.ones(len(cell.protons))])
    ref = np.array([charges_energy(other, np.concatenate([y.reshape(-1, 3), cell.protons]), q) for y in np.asarray(x)])
    diff = float(np.max(np.abs(v - ref) / np.maximum(1.0, np.abs(ref))))
    return {"name": "coulomb", "value": diff, "pass": bool(diff <= rtol),
            "detail": f"Coulomb energy on {len(ref)} samples vs numpy sums over all charges, kappa {coulomb.kappa:.4g} and {other.kappa:.4g}"}


def anchors(cell: Solid) -> np.ndarray:
    """Every proton: the points towards which single electrons are pulled."""
    return cell.protons


def evaluate(inst: dict, model, variables, *, seed: int, max_hours: float = 12.0, min_samples: int | None = None,
             method: str | None = None, state_id: str = "", log: Callable = print, second: bool = False, chunk: int = 64,
             crowding: bool = True, **overrides) -> dict:
    """Score one state: the scorecard of measure.scorecard plus the physics gates. second: one-electron moves and the other
    kinetic energy (molecule.kinetic_methods)."""
    from . import heg_crowding, measure as Me
    cell = solid_of(inst)
    cfg = dict(CT.HEG, **overrides)
    moves = "one" if second else "all"
    n_burn = max(cfg["n_burn"], 20 * cell.n) * (cell.n if second else 1)
    paths, thin = cfg["burn_paths"] * (cell.n if second else 1), max(cfg["thin"], cell.n)
    method = method or MOL.kinetic_methods(model, second)[0]
    budget = min_samples or cfg["min_samples"]
    desc = (f"{'one-electron' if second else 'all-electron'} Gaussian Metropolis, {cfg['n_chains']} chains, {thin} moves per "
            f"sample, step tuned to acceptance {cfg['target_acc']} in burn-in")
    log(f"[solid] {inst['instance_id']}: {desc}; budget {budget} samples; cap {max_hours} h; seed {seed}")
    ser = CT.collect(model, variables, cell, seed=seed, n_chains=cfg["n_chains"], n_burn=n_burn, thin=thin, block=cfg["block"],
                     min_samples=budget, max_seconds=max_hours * 3600, method=method, target_acc=cfg["target_acc"], log=log,
                     moves=moves, chunk=chunk, burn_paths=paths, heg_workers=cfg.get("heg_workers", "auto"))
    common = dict(state_hash=Me.state_hash(variables), variant="second" if second else "first", moves=moves, budget_samples=budget)
    if ser.get("incomplete"):
        return dict(ser, instance_id=inst["instance_id"], **common,
                    gates=[dict(name=ser["stop"], status="fail", detail=ser["failed_stage"])], energy_total=None,
                    energy_per_site=None, sigma_total=None, sigma_per_site=None, __METRIC__=None, qualified=False, status="fail")
    card = Me.scorecard(inst, ser, state_id=state_id or common["state_hash"], sampler_desc=desc)
    gx, lp, low = ser["gate_samples"], ser["logpsi"], floor(cell)
    pick = CT.spread_pick(ser["compression_samples"], MOL.KINETIC_PATHS_SAMPLES)
    crowded = (heg_crowding.after_score(cell, ser, seed=seed, log=log) if crowding else
               heg_crowding.unavailable("skipped on request", log))
    gates = [
        coulomb_gate(cell, ser["ewald"], gx),
        MOL.kinetic_paths(lambda m: CT.local_energy_parts_fn(model, variables, cell, ser["ewald"], m), pick,
                          MOL.paths_methods(model, method), chunk=min(chunk, 64), sigma=card["sigma_total"],
                          names=tuple(MOL.kinetic_name(model, m) for m in MOL.paths_methods(model, method)),
                          recorded=CT.spread_pick(ser["compression_t_lap"], MOL.KINETIC_PATHS_SAMPLES)[:, 0]),
        MOL.kinetic_estimators_gate(ser["t_lap"], ser["t_grad"]),
        *CT.continuity_gates(lp, gx, cell.n, 3, CT.heg_path_vector(cell), length=min(1.0, CT.spacing(cell)), seed=seed,
                             what=" along a cell diagonal"),
        CT.compression_gate(lp, ser["compression_samples"], cell.n, 3, cell=cell, seed=seed, anchors=anchors(cell),
                            n_up=cell.n_up),
        {"name": "repeat", "value": ser["repeat_check"]["max_diff"], "pass": ser["repeat_check"]["pass"],
         "detail": f"log|psi| of {ser['repeat_check']['n']} samples asked again = the sampler's value"},
        *CT.state_gates(lp, cell, gx, seed=seed),
        {"name": "floor", "value": card["energy_total"] - low,
         "pass": bool(card["energy_total"] >= low - 3 * card["sigma_total"] - 1e-8 * abs(low)),
         "detail": f"energy minus the lower bound {low:.10g} (charges spread over spheres, one electron per proton ball)"},
        heg_crowding.gate(crowded)]
    card.update(common, physics_gates=gates, stop=ser["stop"], step_bohr=ser["step"], minimum_burn=n_burn, crowded_starts=crowded,
                thin=thin, local_energy_workers=ser["heg_workers"],
                local_energy=f"verifier Ewald (kappa {ser['ewald'].kappa:.6g}) of electrons and protons + kinetic by {method} "
                             f"({MOL.kinetic_name(model, method)})", scorer="qrec_verify.solids")
    if not all(g["pass"] for g in gates):
        card["status"] = "fail"
    elif card["status"] == "pass" and any(g.get("status") == "warn" for g in gates):
        card["status"] = "warn"
    card["qualified"] = bool(card["status"] != "fail" and card["stop"] == "budget")
    card["__METRIC__"] = card["energy_per_site"]
    log(f"[solid] E = {card['energy_total']} +- {card['sigma_total']}, status {card['status']}")
    return card


# ------------------------------------------------------------------ known states

def planewave_state(cell: Solid, n_waves: int | None = None, screen: float = 1.0):
    """A determinant of N_up and N_dn orbitals in the plane waves of lowest |G|, the lowest ones of a proton field screened
    by G^2 / (G^2 + screen^2). Returns (model, exact energy). screen = inf: bare plane waves, uniform density."""
    import flax.linen as nn
    import jax.numpy as jnp
    m = CT._grid(8, 3)
    g2 = np.sum((m @ cell.B) ** 2, 1)
    order = np.argsort(np.round(g2, 9), kind="stable")
    want = n_waves or max(27, 2 * cell.n)
    top = g2[order[want - 1]] * (1 + 1e-9)
    m = m[order[g2[order] <= top]]                               # whole shells, so -G is there for each G
    k, nb, at = m @ cell.B, len(m), {tuple(v): i for i, v in enumerate(m)}

    def coulomb(q):                                              # 4 pi / (V q^2), zero at q = 0
        q2 = np.sum(q ** 2, -1)
        return np.where(q2 > 1e-12, 4 * np.pi / cell.volume / np.where(q2 > 1e-12, q2, 1), 0.0)

    def protons(q):
        return np.exp(-1j * q @ cell.protons.T).sum(-1)
    dq = k[:, None] - k[None]                                    # <k|V|k'> = V(k - k')
    field = -coulomb(dq) * protons(dq)
    h0 = np.diag(0.5 * np.sum(k ** 2, 1)).astype(complex)
    _, C = np.linalg.eigh(h0 + (0 if np.isinf(screen) else field * (q2 := np.sum(dq ** 2, -1)) / (q2 + screen ** 2)))
    occ = [C[:, :cell.n_up], C[:, :cell.n_dn]]
    e = sum(np.sum(o.conj() * ((h0 + field) @ o)).real for o in occ)
    diffs = np.unique((m[:, None] - m[None]).reshape(-1, 3), axis=0)
    for d in diffs:
        if not d.any():
            continue
        pair = np.array([(i, at[t]) for i, v in enumerate(m) if (t := tuple(v + d)) in at]).reshape(-1, 2)
        w = float(coulomb(d @ cell.B))
        M = [o[pair[:, 1]].conj().T @ o[pair[:, 0]] for o in occ]          # <i|e^{i G r}|j> over the plane waves
        e += 0.5 * w * abs(sum(np.trace(a) for a in M)) ** 2 - 0.5 * w * sum(np.sum(np.abs(a) ** 2) for a in M)
    ew = CT.Ewald.build(cell.A)
    e += 0.5 * cell.n * ew.xi + charges_energy(ew, cell.protons, np.ones(len(cell.protons)))
    n_up, K, U, D = cell.n_up, jnp.asarray(k), jnp.asarray(occ[0]), jnp.asarray(occ[1])

    class Determinant(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = x.reshape(x.shape[0], -1, 3)

            def logdet(rs, o):
                if o.shape[1] == 0:
                    return jnp.zeros(r.shape[0], jnp.complex128)
                s, la = jnp.linalg.slogdet(jnp.exp(1j * rs @ K.T) @ o)
                return la + jnp.log(s)
            return logdet(r[:, :n_up], U) + logdet(r[:, n_up:], D)
    return Determinant(), float(e)


def check(inst: dict, *, seed: int = 7, max_hours: float = 1.0, min_samples: int = 2 ** 14, second: bool = False) -> dict:
    """The plane-wave determinant of the instance against its closed form, with the ordinary scorer (neel-check)."""
    cell = solid_of(inst)
    model, exact = planewave_state(cell)
    card = evaluate(inst, model, {}, seed=seed, max_hours=max_hours, min_samples=min_samples, second=second)
    done = card["energy_total"] is not None and card["sigma_total"] > 0             # a time cap leaves a card without an energy
    z = float((card["energy_total"] - exact) / card["sigma_total"]) if done else float("inf")
    return {"instance_id": inst["instance_id"], "exact": exact, "energy": card["energy_total"], "sigma": card["sigma_total"],
            "z": z, "status": card["status"], "gates": card["gates"], "physics_gates": card.get("physics_gates"),
            "pass": bool(abs(z) < 4 and card["status"] != "fail")}


def info(inst: dict) -> dict:
    cell = solid_of(inst)
    return {"instance_id": inst["instance_id"], "model": "Solid", "n_electrons": cell.n, "N_up": cell.n_up, "N_dn": cell.n_dn,
            "protons": len(cell.protons), "cell": cell.A.tolist(), "rs": cell.rs, "closest_protons": closest(cell),
            "dof": 3 * cell.n, "input": "x, y, z of each electron in bohr, spin up first, periodic in the cell",
            "units": "hartree, the total of the cell with the proton repulsion", "floor": floor(cell),
            "budget_samples": CT.HEG["min_samples"], "sampler": CT.HEG}
