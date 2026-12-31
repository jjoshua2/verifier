"""Atoms and molecules with all electrons and no basis set: QMBL track 3, `Atom` and `Molecule` with `basis: none`.

A state is a function of the electron positions with the hydrogen chains' interface: x of shape (batch, N * 3), Cartesian
coordinates in bohr in the frame of the instance's geometry (an atom sits at the origin), the N_up spin-up electrons
first; it returns log psi (complex or real) or a pair (sign, log|psi|). The verifier builds everything else itself.

Hamiltonian (QMBL RULES.md 13.1, 13.2): point nuclei of charge Z_I at fixed positions, energies in hartree with the
nuclear repulsion, and the stored energy is the total (`energy_per_site` is the same number, the divisor is 1):

    H = -1/2 sum_i lap_i - sum_{i, I} Z_I / |r_i - R_I| + sum_{i < j} 1 / |r_i - r_j| + sum_{I < J} Z_I Z_J / |R_I - R_J|

An instance with a pseudopotential, a frozen core or a basis set has another Hamiltonian and is refused.

The potential, the kinetic energies, the chains and most gates are molecule.py's. What a nucleus of charge Z changes:

  - start: electrons shared between the nuclei by charge, paired spins on each, at the radius of their shell;
  - moves: an inner electron needs steps of 1 / Z, an outer one of 1 bohr. The first measurement moves all electrons, each with
    a step in proportion to `scale`(r), its distance to the nuclei cut off at 1 / Z, and corrects for the unequal widths
    (Metropolis-Hastings). The second moves one electron with a symmetric step whose width is drawn anew each time
    between the tuned one and 1 / (1 + Z) of it, so the two share no rule;
  - finite differences: the step shrinks with the distance to the closest nucleus and to the closest other electron;
  - compression also pulls single electrons towards each kind of nucleus and away from it;
  - floor: a proven lower bound. The repulsion of the electrons is positive, and the N lowest levels of the nuclei's
    field sum to at least those of one nucleus with the whole charge, because the field is an average of such atoms
    centred on each nucleus and the sum of the lowest levels is concave. With a pseudopotential (ecp.py) the same steps hold,
    but the levels are numbers from a grid with a margin, not proven bounds.

Known states: one electron with exp(-Z r), whose energy -Z^2 / 2 holds at every point; two electrons in
exp(-a (r1 + r2)), E = a^2 - 2 Z a + 5 a / 8; and pyscf's UHF determinant of any instance (`uhf_check`).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable

import numpy as np

from . import molecule as MOL

SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr").split()
CHARGE = {s: k + 1 for k, s in enumerate(SYMBOLS)}
ATOMS = dict(n_chains=None, n_burn=4000, thin=50, block=16, target_acc=0.5, max_step=3.0)      # minima; see evaluate
BUDGET = {30: 2 ** 20, None: 2 ** 18}                             # samples up to 30 electrons, and above
MODELS = {"Atom", "Molecule"}
KNOWN = {"element", "Z", "charge", "N_up", "N_dn", "basis", "formula", "name", "geometry", "geometry_source", "geometry_label"}
PSEUDO = {"variant", "variant_note", "core_electrons"}                 # ecp.py


def molecule_of(inst: dict) -> MOL.Molecule:
    iid, p = inst.get("instance_id"), inst.get("params") or {}
    if inst.get("model") not in MODELS or inst.get("boundary", "O") != "O":
        raise ValueError(f"{iid}: not an atom or molecule in free space")
    if not isinstance(p.get("basis"), str) or p["basis"].lower() != "none":
        raise ValueError(f"{iid}: basis {p.get('basis')!r}. Only instances without a basis set (basis none) are supported")
    if set(p) - KNOWN - PSEUDO or ("core_electrons" in p and not p.get("variant")) or "frozen" in str(p.get("variant")).lower():
        raise ValueError(f"{iid}: {sorted(set(p) - KNOWN)} change the Hamiltonian (a frozen core, for one). This "
                         "verifier builds the all-electron one and pseudopotentials")
    geometry = [{"el": p.get("element"), "r": [0.0, 0.0, 0.0]}] if inst["model"] == "Atom" else p.get("geometry") or []
    if len(geometry) != inst.get("n_sites") or (inst["model"] == "Molecule" and len(geometry) < 2):
        raise ValueError(f"{iid}: {len(geometry)} nuclei, n_sites {inst.get('n_sites')}")
    if any(not isinstance(a, dict) or not isinstance(a.get("el"), str) or np.shape(a.get("r")) != (3,) for a in geometry):
        raise ValueError(f"{iid}: a nucleus needs an element and three coordinates")
    unknown = {a["el"] for a in geometry} - set(CHARGE)
    if unknown:
        raise ValueError(f"{iid}: elements {sorted(unknown)} are not supported")
    Z = np.array([CHARGE[a["el"]] for a in geometry], float)
    R = np.array([a["r"] for a in geometry], float)
    if R.shape != (len(Z), 3) or not np.isfinite(R).all():
        raise ValueError(f"{iid}: invalid positions")
    if len(Z) > 1 and np.min(np.linalg.norm(R[:, None] - R[None], axis=-1)[np.triu_indices(len(Z), 1)]) < 0.1:
        raise ValueError(f"{iid}: two nuclei closer than 0.1 bohr")
    n_up, n_dn, q = p.get("N_up"), p.get("N_dn"), p.get("charge")
    if any(type(v) is not int for v in (n_up, n_dn, q)) or min(n_up, n_dn) < 0 or n_up + n_dn < 1:
        raise ValueError(f"{iid}: charge {q!r}, N_up {n_up!r}, N_dn {n_dn!r}")
    tables, whole = {}, Z
    if p.get("variant"):
        from . import ecp
        tables = ecp.assignment(p, [a["el"] for a in geometry])
        cores = np.array([tables[a["el"]]["core"] if a["el"] in tables else 0 for a in geometry])
        if "core_electrons" in p and p["core_electrons"] != cores.sum():
            raise ValueError(f"{iid}: the tables take off {cores.sum()} electrons, the instance says {p['core_electrons']}")
        Z = Z - cores
    if n_up + n_dn != int(Z.sum()) - q or inst.get("n_electrons", n_up + n_dn) != n_up + n_dn or p.get("Z", whole[0]) != whole[0]:
        raise ValueError(f"{iid}: the electrons, the charge {q} and the nuclei do not add up")
    if tables:
        return ecp.PseudoMolecule(R, Z, n_up, n_dn, potentials=tuple((k, tables[a["el"]]) for k, a in enumerate(geometry) if a["el"] in tables),
                                  all_electron=tuple(whole))
    return MOL.Molecule(R, Z, n_up, n_dn)


def small_instance(spec: str) -> dict:
    """'Li+1:2,0' = an atom with charge and N_up, N_dn; 'Li-H:3.015' = a neutral diatomic at R bohr, spins paired."""
    import re
    m = re.fullmatch(r"([A-Z][a-z]?)([+-]\d+)?:(\d+),(\d+)", spec)
    if m:
        up, dn = int(m[3]), int(m[4])
        return dict(instance_id=spec, model="Atom", lattice="atom", n_sites=1, boundary="O", n_electrons=up + dn, rows=[],
                    params=dict(element=m[1], Z=CHARGE[m[1]], charge=int(m[2] or 0), N_up=up, N_dn=dn, basis="none"))
    m = re.fullmatch(r"([A-Z][a-z]?)-([A-Z][a-z]?):([\d.]+)", spec)
    if not m:
        raise ValueError(spec)
    n = CHARGE[m[1]] + CHARGE[m[2]]
    return dict(instance_id=spec, model="Molecule", lattice="molecule", n_sites=2, boundary="O", n_electrons=n, rows=[],
                params=dict(formula=m[1] + m[2], charge=0, N_up=(n + 1) // 2, N_dn=n // 2, basis="none",
                            geometry=[dict(el=m[1], r=[0, 0, 0]), dict(el=m[2], r=[0, 0, float(m[3])])]))


def budget_of(mol: MOL.Molecule) -> int:
    return BUDGET[30] if mol.n <= 30 else BUDGET[None]


def burn_of(mol: MOL.Molecule, second: bool) -> int:
    return max(ATOMS["n_burn"], (1000 if second else 100) * mol.n)


def thin_of(mol: MOL.Molecule) -> int:
    return max(ATOMS["thin"], 8 * mol.n)


# ------------------------------------------------------------------ start and moves

def start_positions(rng: np.random.Generator, mol: MOL.Molecule, n_conf: int, width: float = 1.0) -> np.ndarray:
    """Electrons dealt to the nuclei by charge, the missing or extra ones at random, as many spin pairs on each nucleus as
    possible, and each at the radius of its shell (n^2 over the charge that the inner shells leave) times width."""
    Z = np.round(mol.charges).astype(int)
    out = np.empty((n_conf, mol.n, 3))
    for c in range(n_conf):
        count = Z.copy()
        while count.sum() != mol.n:
            step = 1 if count.sum() < mol.n else -1
            can = np.ones(len(Z), bool) if step > 0 else count > 0
            count[rng.choice(np.flatnonzero(can))] += step
        up = count // 2
        for i in rng.permutation(np.flatnonzero(count % 2)):          # single electrons: the spin that is still missing
            up[i] += up.sum() < mol.n_up
        while up.sum() != mol.n_up:
            step = 1 if up.sum() < mol.n_up else -1
            can = np.flatnonzero(up < count) if step > 0 else np.flatnonzero(up > 0)
            up[rng.choice(can)] += step
        spots = [[], []]
        for i, (k, u) in enumerate(zip(count, up)):
            for s, m in enumerate((u, k - u)):
                for j in range(m):                                     # j-th electron of this spin on this nucleus
                    shell, inner = (1, 0) if j < 1 else (2, 2) if j < 5 else (3, 10) if j < 14 else (4, 28)
                    size = width * 0.6 * shell ** 2 / max(Z[i] - inner, 1)
                    spots[s].append(mol.atoms[i] + size * rng.standard_normal(3))
        out[c] = np.array(spots[0] + spots[1])
    return out.reshape(n_conf, -1)


def scale(mol: MOL.Molecule, r):
    """The length of a step at r (..., 3): about 1 / (1 + Z) at a nucleus, the distance next to it, and 1 bohr far out."""
    import jax.numpy as jnp
    d = jnp.linalg.norm(r[..., None, :] - jnp.asarray(mol.atoms), axis=-1)
    return 1.0 / (1.0 + jnp.sum(1.0 / (d + 1.0 / jnp.asarray(mol.charges)), axis=-1))


def all_move(mol: MOL.Molecule) -> Callable:
    """(key, x, step) -> (y, log q(x | y) - log q(y | x)): every electron, Gaussians of width step * scale(r_i)."""
    import jax
    import jax.numpy as jnp

    def propose(key, x, step):
        r = x.reshape(len(x), mol.n, 3)
        a = step * scale(mol, r)
        z = jax.random.normal(key, r.shape)
        y = r + a[..., None] * z
        b = step * scale(mol, y)
        d2 = jnp.sum(z * z, axis=-1)
        log_ratio = jnp.sum(3 * jnp.log(a / b) + 0.5 * d2 * (1 - (a / b) ** 2), axis=1)
        return y.reshape(x.shape), log_ratio
    return propose


def one_move(mol: MOL.Molecule) -> Callable:
    """One electron, a Gaussian whose width does not depend on the position: step * (1 + Z)^-u with u uniform in 0 .. 1 and
    the largest charge Z. Symmetric."""
    import jax
    import jax.numpy as jnp
    big = math.log(1.0 + float(np.max(mol.charges)))

    def propose(key, x, step):
        k1, k2, k3 = jax.random.split(key, 3)
        i = jax.random.randint(k1, (len(x),), 0, mol.n)
        width = step * jnp.exp(-big * jax.random.uniform(k2, (len(x),)))
        move = width[:, None] * jax.random.normal(k3, (len(x), 3))
        r = x.reshape(len(x), mol.n, 3).at[jnp.arange(len(x)), i].add(move)
        return r.reshape(x.shape), jnp.zeros(len(x))
    return propose


def fd_step(mol: MOL.Molecule) -> Callable:
    """Batched x -> the finite-difference step: 1e-4 bohr, and at most 0.002 of the smallest distance of an electron to a
    nucleus or to another electron, where psi has a cusp."""
    import jax.numpy as jnp
    iu, atoms = np.triu_indices(mol.n, 1), jnp.asarray(mol.atoms)

    def step(x):
        r = x.reshape(-1, mol.n, 3)
        d = jnp.min(jnp.linalg.norm(r[:, :, None] - atoms, axis=-1), axis=(1, 2))
        if mol.n > 1:
            d = jnp.minimum(d, jnp.min(jnp.linalg.norm(r[:, iu[0]] - r[:, iu[1]], axis=-1), axis=-1))
        return jnp.minimum(MOL.FD_STEP_BOHR, 2e-3 * d)
    return step


def local_energy_fn(model, variables, mol: MOL.Molecule, method: str = "fwdlap") -> Callable:
    """Batched x (batch, N * 3) -> (E_loc complex, T_lap complex, T_grad real)."""
    plain = MOL.local_energy_fn(model, variables, mol, method, fd_step(mol))
    if not getattr(mol, "potentials", ()):
        return plain
    from . import ecp
    from .continuum import logpsi_fn
    pseudo = ecp.energy_fn(mol, logpsi_fn(model, variables))

    def f(x):
        e, tl, tg = plain(x)
        return e + pseudo(x), tl, tg
    return f


# ------------------------------------------------------------------ checks

def united_levels(Z: float, n_up: int, n_dn: int) -> float:
    """The lowest energy of independent electrons around one nucleus of charge Z: -Z^2 / (2 n^2), n^2 states per spin."""
    e = 0.0
    for k in (n_up, n_dn):
        shell = 1
        while k > 0:
            m = min(k, shell * shell)
            e -= m * Z * Z / (2.0 * shell * shell)
            k, shell = k - m, shell + 1
    return e


def floor(mol: MOL.Molecule) -> float:
    if getattr(mol, "potentials", ()):
        from . import ecp
        return ecp.floor(mol)
    return united_levels(float(mol.charges.sum()), mol.n_up, mol.n_dn) + MOL.nuclear_repulsion(mol)


def coulomb_gate(mol: MOL.Molecule, x: np.ndarray, rtol: float = 1e-10) -> dict:
    import jax
    import jax.numpy as jnp
    v = np.asarray(jax.vmap(MOL.potential_fn(mol))(jnp.asarray(x)))
    ref = np.array([MOL.potential_np(xx.reshape(mol.n, 3), mol) for xx in np.asarray(x)])
    diff = float(np.max(np.abs(v - ref) / np.maximum(1.0, np.abs(ref))))
    return {"name": "coulomb", "value": diff, "pass": bool(diff <= rtol),
            "detail": f"Coulomb energy on {len(ref)} samples vs numpy pair sums"}


def anchors(mol: MOL.Molecule) -> np.ndarray:
    """One nucleus of each charge, at most eight, the heaviest first: the points of the single-electron compression maps."""
    order = np.argsort(-mol.charges, kind="stable")
    keep, seen = [], set()
    for i in order:
        if mol.charges[i] not in seen:
            seen.add(mol.charges[i])
            keep.append(i)
    keep += [i for i in order if i not in keep]
    return mol.atoms[keep[:8]]


def evaluate(inst: dict, model, variables, *, seed: int, max_hours: float = 12.0, min_samples: int | None = None,
             method: str | None = None, state_id: str = "", log: Callable = print, second: bool = False,
             chunk: int = 64, checkpoint=None, **overrides) -> dict:
    """Score one state: the scorecard of measure.scorecard plus the physics gates. second: one-electron moves and the other
    kinetic energy (molecule.kinetic_methods)."""
    from . import measure as Me
    from .continuum import compression_gate, continuity_gates, spread_pick
    mol = molecule_of(inst)
    pseudo = bool(getattr(mol, "potentials", ()))
    if pseudo:
        mol = replace(mol, salt=int(seed), second=bool(second))
    moves = "one" if second else "all"
    cfg = dict(ATOMS, first_step=1.0 if second else 0.5, start_width=1.0, n_burn=burn_of(mol, second), thin=thin_of(mol))
    cfg.update(overrides)
    cfg["n_chains"] = cfg["n_chains"] or MOL.default_chains()
    methods = MOL.kinetic_methods(model, second)
    method = method or methods[0]
    budget = min_samples or budget_of(mol)
    desc = ((f"one-electron Gaussian Metropolis, each width drawn between the step and 1 / {1 + mol.charges.max():.0f} of it"
             if second else "all-electron Gaussian Metropolis-Hastings, widths in proportion to the distance to the nuclei")
            + f", {cfg['n_chains']} chains, {cfg['thin']} moves per sample, step tuned to acceptance {cfg['target_acc']} in "
              f"the first 80 % of {cfg['n_burn']} burn-in moves")
    log(f"[atoms] {inst['instance_id']}: {desc}; budget {budget} samples; cap {max_hours} h; seed {seed}")
    ser = MOL.collect(model, variables, mol, seed=seed, n_chains=cfg["n_chains"], n_burn=cfg["n_burn"], thin=cfg["thin"],
                      block=cfg["block"], min_samples=budget, max_seconds=max_hours * 3600, method=method, cfg=cfg, log=log,
                      moves=moves, chunk=chunk, local_energy=local_energy_fn, start=start_positions, tag="atoms", bounded=True, checkpoint=checkpoint,
                      propose=(one_move if second else all_move)(mol))
    if ser.get("incomplete"):
        return dict(ser, instance_id=inst["instance_id"], state_hash=Me.state_hash(variables),
                    variant="second" if second else "first", moves=moves, budget_samples=budget,
                    gates=[dict(name=ser["stop"], status="fail", detail=ser["failed_stage"])], energy_total=None,
                    energy_per_site=None, sigma_total=None, sigma_per_site=None, __METRIC__=None, qualified=False, status="fail")
    gx, lp = ser["gate_samples"], ser["logpsi"]
    centre = mol.atoms.mean(axis=0)
    reach = float(np.max(np.linalg.norm(mol.atoms - centre, axis=1)))

    def through(rng):                    # a random direction, long enough to cross the molecule from any electron
        u = rng.standard_normal(3)
        return 2 * (reach + 3.0) * u / np.linalg.norm(u)
    note = not_comparable(inst)                  # another Hamiltonian: no margin, no record and no reference on the card
    card = Me.scorecard(dict(inst, rows=[]) if note else inst, ser, state_id=state_id or Me.state_hash(variables), sampler_desc=desc)
    low, rng, base = floor(mol), np.random.default_rng(seed), np.asarray(lp(gx))
    gates = [
        coulomb_gate(mol, gx),
        MOL.kinetic_paths(lambda m: local_energy_fn(model, variables, mol, m),
                          spread_pick(ser["compression_samples"], MOL.KINETIC_PATHS_SAMPLES), MOL.paths_methods(model, method),
                          sigma=card["sigma_total"], chunk=min(chunk, 64),
                          names=tuple(MOL.kinetic_name(model, m) for m in MOL.paths_methods(model, method)),
                          recorded=spread_pick(ser["compression_t_lap"], MOL.KINETIC_PATHS_SAMPLES)[:, 0]),
        MOL.kinetic_estimators_gate(ser["t_lap"], ser["t_grad"], one_sided=True),
        *continuity_gates(lp, gx, mol.n, 3, through, length=1.0 / float(mol.charges.max()), seed=seed, what=" through the molecule"),
        compression_gate(lp, ser["compression_samples"], mol.n, 3, centre=centre, seed=seed, anchors=anchors(mol),
                         what=" (towards the centre of the nuclei)"),
        MOL.antisymmetry_gate(lp, mol.n_up, mol.n, 3, gx, base, rng),
        MOL.decay_gate(lp, mol.n, 3, gx, base, rng, centre=centre, reach=reach, distances=(20.0, 40.0, 80.0),
                       detail="log|psi| falls as one electron moves 20, 40, 80 bohr beyond the molecule (8 samples)"),
        {"name": "floor", "value": card["energy_total"] - low,
         "pass": bool(card["energy_total"] >= low - 3 * card["sigma_total"] - 1e-8 * abs(low)),
         "detail": f"energy minus {low:.10g}, " + ("a numerical estimate of a lower bound, not a proven one: independent electrons, their "
                                                    "levels from a grid with a margin" if pseudo else
                                                    "a lower bound: independent electrons around the united nucleus")}]
    if pseudo:
        from . import ecp
        gates.append(ecp.gate(mol, lp, gx))
    card.update(state_hash=Me.state_hash(variables), physics_gates=gates, stop=ser["stop"], step_bohr=ser["step"],
                local_energy=f"verifier Coulomb pair sums + kinetic by {method} ({MOL.kinetic_name(model, method)})",
                variant="second" if second else "first", moves=moves, thin=cfg["thin"], budget_samples=budget)
    if not all(g["pass"] for g in gates):
        card["status"] = "fail"
    elif card["status"] == "pass" and any(g.get("status") == "warn" for g in gates):
        card["status"] = "warn"
    card["qualified"] = bool(card["status"] != "fail" and card["stop"] == "budget")
    card["__METRIC__"] = card["energy_per_site"]
    card["scorer"] = "qrec_verify.atoms research"
    if note:
        card["listed_energies"] = note
        log(f"[atoms] {note}")
    return card


# ------------------------------------------------------------------ known states

def exponential_model(mol: MOL.Molecule, a: float):
    """prod_i exp(-a |r_i|) for at most one electron per spin around the origin."""
    import flax.linen as nn
    import jax.numpy as jnp

    class Exponentials(nn.Module):
        @nn.compact
        def __call__(self, x):
            return -a * jnp.sum(jnp.linalg.norm(x.reshape(x.shape[0], mol.n, 3), axis=-1), axis=1).astype(jnp.complex128)
    return Exponentials(), {}


def ao_fn(pm) -> Callable:
    """JAX: r (3,) -> the values of a pyscf molecule's s, p and d functions in its order, by this module's own formulas."""
    import jax.numpy as jnp
    c0, c1, c2 = math.sqrt(1 / (4 * math.pi)), math.sqrt(3 / (4 * math.pi)), math.sqrt(15 / (4 * math.pi))
    shells = [(int(pm.bas_angular(i)), np.asarray(pm.bas_coord(i)), np.asarray(pm.bas_exp(i)), np.asarray(pm._libcint_ctr_coeff(i)))
              for i in range(pm.nbas)]
    if any(s[0] > 2 for s in shells):
        raise ValueError("only s, p and d functions are supported")

    def f(r):
        out = []
        for l, centre, exps, coeff in shells:
            d = r - jnp.asarray(centre)
            q = jnp.sum(d * d)
            rad = jnp.exp(-jnp.asarray(exps) * q) @ jnp.asarray(coeff)
            ang = (jnp.array([c0]) if l == 0 else c1 * d if l == 1 else
                   c2 * jnp.stack([d[0] * d[1], d[1] * d[2], (3 * d[2] ** 2 - q) / (2 * math.sqrt(3)), d[0] * d[2],
                                   (d[0] ** 2 - d[1] ** 2) / 2]))
            out.append((rad[:, None] * ang[None, :]).reshape(-1))
        return jnp.concatenate(out)
    return f


def uhf_model(inst: dict, basis: str = "6-31g"):
    """pyscf's UHF determinant as a flax module without parameters; returns (module, variables, energy, info)."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from pyscf import gto, scf
    mol = molecule_of(inst)
    names = [SYMBOLS[int(z) - 1] for z in getattr(mol, "all_electron", mol.charges)]
    tables = {f"{names[a]}{a}": [t["core"], [[-1 if l == "local" else int(l), [[[z, c] for p, z, c in terms if p == k - 2] for k in range(7)]]
                                             for l, terms in t["channels"].items()]] for a, t in getattr(mol, "potentials", ())}
    pm = gto.M(atom=[(f"{s}{k}", tuple(a)) for k, (s, a) in enumerate(zip(names, mol.atoms))], unit="Bohr", basis=basis, ecp=tables, spin=mol.n_up - mol.n_dn,
               charge=int(inst["params"]["charge"]), verbose=0)
    mf = scf.UHF(pm)
    mf.conv_tol, mf.max_cycle = 1e-11, 300
    mf.kernel()
    if not mf.converged:
        mf = scf.newton(mf)
        mf.kernel()
    cu, cd = (jnp.asarray(c[:, o > 0]) for c, o in zip(mf.mo_coeff, mf.mo_occ))
    aos = jax.vmap(jax.vmap(ao_fn(pm)))

    class UHFDeterminant(nn.Module):
        @nn.compact
        def __call__(self, x):
            phi = aos(x.reshape(x.shape[0], -1, 3))
            out = jnp.zeros(x.shape[0], jnp.complex128)
            for p, C in ((phi[:, :mol.n_up], cu), (phi[:, mol.n_up:], cd)):
                if C.shape[1]:
                    s, la = jnp.linalg.slogdet(p @ C)
                    out = out + la + jnp.log(s.astype(jnp.complex128))
            return out
    return UHFDeterminant(), {}, float(mf.e_tot) + _polarization(mol, pm, cu, cd), {"basis": basis, "converged": bool(mf.converged)}


def _polarization(mol, pm, cu, cd) -> float:
    """The mean core polarization (ecp.py) of a determinant, which pyscf has no integrals for: one-electron integrals on pyscf's grid, and
    <|F|^2> = tr(a^2) + (tr a - ion)^2 - tr(a a) of each spin, with a the field of one electron."""
    from . import ecp
    out = 0.0
    for k, t in getattr(mol, "potentials", ()):
        if "polarization" not in t:
            continue
        from pyscf import dft
        grid = dft.gen_grid.Grids(pm)
        grid.level = 7
        grid.build()
        phi = pm.eval_gto("GTOval", grid.coords)
        alpha, w = t["polarization"]
        d = grid.coords - mol.atoms[k]
        s = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        g = np.expm1(-(s / w) ** 2) ** 2 / s ** 3
        total, square = -ecp.ion_field(mol, k), 0.0
        for C in (np.asarray(cu), np.asarray(cd)):
            if not C.shape[1]:
                continue
            u = phi @ C
            a = np.einsum("g,gx,gi,gj->xij", grid.weights * g, d, u, u, optimize=True)
            total = total + np.einsum("xii->x", a)
            square += float(np.sum(grid.weights * (g * s) ** 2 * np.sum(u * u, axis=1)) - np.sum(a * a))
        out -= alpha / 2 * (square + float(total @ total))
    return out


def uhf_check(inst: dict, *, seed: int = 7, max_hours: float = 1.0, min_samples: int = 2 ** 16, basis: str = "6-31g",
              log: Callable = print, **overrides) -> dict:
    """Known state on the instance itself: the UHF determinant must score pyscf's UHF energy within 4 sigma."""
    import jax
    jax.config.update("jax_enable_x64", True)
    model, variables, ref, info = uhf_model(inst, basis)
    card = evaluate(inst, model, variables, seed=seed, max_hours=max_hours, min_samples=min_samples, state_id=f"UHF/{basis}",
                    log=log, **overrides)
    done = card["energy_total"] is not None and card["sigma_total"] > 0
    z = (card["energy_total"] - ref) / card["sigma_total"] if done else float("inf")
    return {"instance_id": inst["instance_id"], "state": f"UHF determinant ({basis}, pyscf orbitals, the verifier's evaluation)",
            "expected_total": ref, "energy_total": card["energy_total"], "sigma_total": card["sigma_total"], "z": float(z),
            "converged": info["converged"], "status": card["status"], "gates": card["gates"],
            "physics_gates": card.get("physics_gates"), "pass": bool(abs(z) < 4 and card["status"] != "fail")}


def not_comparable(inst: dict) -> str | None:
    """Why the listed energies of an instance and a score belong to different Hamiltonians, or None."""
    from . import instance as I
    if not I.in_space(inst) or not inst["params"].get("variant"):
        return None
    mol = molecule_of(inst)
    if mol.n < 2 or not any("polarization" in t for _, t in getattr(mol, "potentials", ())):
        return None
    return ("The listed energies and this score cannot be compared. The source of the listed ones shows core polarization without "
            "the part that couples electrons. This verifier uses the whole term, which is higher, for Be by about 1.1 millihartree "
            "(RESEARCH.md)")


def info(inst: dict) -> dict:
    from . import instance as I
    mol = molecule_of(inst)
    rows = {k: None if r is None else {"energy_per_site": r["energy"], "method": r.get("method"), "bound_type": r.get("bound_type")}
            for k, r in (("target", I.target(inst)), ("qmbl_record", I.record(inst)))}
    return {"instance_id": inst["instance_id"], "model": inst["model"], "charges": mol.charges.tolist(),
            "nuclei_bohr": mol.atoms.tolist(), "n_electrons": mol.n, "n_up": mol.n_up, "n_dn": mol.n_dn,
            "nuclear_repulsion": MOL.nuclear_repulsion(mol), "per_site_divisor": I.per_site_divisor(inst),
            "units": "hartree, total energy with the nuclear repulsion", **rows,
            "estimated_lower_bound" if getattr(mol, "potentials", ()) else "lower_bound": floor(mol),
            "budget_samples": budget_of(mol), "sampler": dict(ATOMS, n_chains=MOL.CHAINS),
            "known_state": "neel-check scores the UHF determinant (6-31G) against pyscf's UHF energy",
            **({"note": note} if (note := not_comparable(inst)) else {})}
