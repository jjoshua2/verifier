"""Two-dimensional quantum dots (v1.15): QMBL track 5, `QDot2D`, electrons in a harmonic trap.

A state is a function of the electron positions with the electron gas's interface: x of shape (batch, N * 2), Cartesian
coordinates in effective bohr with the trap's centre at the origin, the N_up spin-up electrons first; it returns
log psi (complex or real) or a pair (sign, log|psi|). The verifier builds everything else itself.

Hamiltonian (QMBL RULES.md 16.2, effective atomic units; the stored energy is the total in effective hartree, and so is
`energy_per_site` on the cards: QMBL's per-site divisor of this model is 1, scripts/units.mjs):

    H = sum_i (-1/2 lap_i + 1/2 omega^2 r_i^2) + sum_{i < j} 1 / |r_i - r_j|

The sampler, the two Laplacians and the gates are molecule.py's (hydrogen, the other open boundary), with lengths in
units of the trap's length l = omega^(-1/2) where hydrogen has 1 bohr and energies in units of omega where it has 1
hartree: omega runs from 0.01 to 100 over QMBL's instances, so no fixed length fits. What differs:

  - start: independent Gaussians whose width is the dot's expected size (`rms_radius`);
  - potential: the JAX sums on the verifier's samples against numpy pair sums;
  - kinetic_estimators: only the side that hides kinetic energy fails (molecule.kinetic_estimators_gate, one_sided);
  - decay: log|psi| falls as one electron moves 5, 10, 20 l beyond the outermost electron of the gate samples;
  - compression also stretches the dot (factors above 1), since a trap leaves weight at large radius to hide in;
  - floor: the energy may not lie below a lower bound (`floor`): for two electrons the exact energy, for more the larger
    of the non-interacting energy and the sum over pairs of two-electron energies. The inequalities are proven; the
    two-electron energies in them are numerical, so FLOOR_RTOL is taken off.

A state without the electron-electron cusp (psi ~ 1 + r12 for opposite spins) has a local energy ~ 1 / r12, whose
variance diverges logarithmically in two dimensions: the `tails` gate warns (tail index 2). It does not fail.

Known states: the harmonic-oscillator determinant of any instance (`determinant_check`), whose energy is a finite sum
(`determinant_energy`), and two electrons at omega = 1 and 1/6, where the ground state is closed-form (E = 3 and 2/3;
M. Taut, PRA 48, 3561 (1993)) and the local energy is the same at every point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

from . import molecule as MOL

QDOT = dict(n_chains=None, n_burn=4000, thin=50, block=16, target_acc=0.5)   # minima; see evaluate
FLOOR_RTOL = 1e-8                                               # numerical error allowed to two_electron_energy
BUDGET = {30: 2 ** 20, None: 2 ** 18}                           # samples up to 30 electrons, and above
DECAY = (5.0, 10.0, 20.0)                                       # units of l beyond the outermost electron
STRETCH = (0.98, 0.9, 0.7, 0.5, 1 / 0.98, 1 / 0.9, 1 / 0.7, 2.0)     # the compression gate's maps of all electrons
CLOSED_FORM = {1.0: ((1.0, 1.0), 3.0), 1.0 / 6.0: ((1.0, 1.0, 1.0 / 6.0), 2.0 / 3.0)}   # omega: (polynomial, energy)


@dataclass(frozen=True)
class Dot:
    omega: float
    n_up: int
    n_dn: int
    dim: int = 2

    @property
    def n(self) -> int:
        return self.n_up + self.n_dn

    @property
    def length(self) -> float:
        return self.omega ** -0.5


def budget_of(dot: Dot) -> int:
    return BUDGET[30] if dot.n <= 30 else BUDGET[None]


def dot_of(inst: dict) -> Dot:
    iid, p = inst.get("instance_id"), inst.get("params") or {}
    if inst.get("model") != "QDot2D" or inst.get("lattice") != "harmonic" or inst.get("boundary", "O") != "O":
        raise ValueError(f"{iid}: not a quantum dot in a harmonic trap (model QDot2D, lattice harmonic, boundary O)")
    extra = sorted(set(p) - {"omega", "N_up", "N_dn"})
    if extra:
        raise ValueError(f"{iid}: parameters {extra} are not part of the Hamiltonian this verifier builds")
    omega, n_up, n_dn = float(p["omega"]), p["N_up"], p["N_dn"]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) for v in (n_up, n_dn)):
        raise ValueError(f"{iid}: N_up {n_up!r} and N_dn {n_dn!r} must be whole numbers")
    n_up, n_dn = int(n_up), int(n_dn)
    if not (math.isfinite(omega) and omega > 0) or min(n_up, n_dn) < 0 or n_up + n_dn != inst["n_sites"]:
        raise ValueError(f"{iid}: omega {omega}, N_up {n_up}, N_dn {n_dn}, n_sites {inst['n_sites']} do not fit")
    return Dot(omega, n_up, n_dn)


def small_instance(n_up: int, n_dn: int, omega: float) -> dict:
    n = n_up + n_dn
    return {"instance_id": f"QDot2D/harmonic_{n}_O_{n_up}_{n_dn}_w{omega:.6g}", "model": "QDot2D",
            "lattice": "harmonic", "n_sites": n, "boundary": "O",
            "params": {"omega": omega, "N_up": n_up, "N_dn": n_dn}, "rows": []}


# ------------------------------------------------------------------ the potential and the local energy

def potential_np(r: np.ndarray, dot: Dot) -> float:
    """Trap and Coulomb energy of one configuration r (N, 2), term by term (numpy)."""
    e = 0.0
    for i in range(len(r)):
        e += 0.5 * dot.omega ** 2 * float(r[i, 0] ** 2 + r[i, 1] ** 2)
        for j in range(i + 1, len(r)):
            e += 1.0 / math.hypot(r[i, 0] - r[j, 0], r[i, 1] - r[j, 1])
    return e


def potential_fn(dot: Dot) -> Callable:
    """JAX: one configuration x (N * 2,) -> trap and Coulomb energy."""
    import jax.numpy as jnp
    iu = np.triu_indices(dot.n, 1)

    def energy(x):
        r = x.reshape(dot.n, 2)
        ee = jnp.sum(1.0 / jnp.linalg.norm(r[iu[0]] - r[iu[1]], axis=-1)) if len(iu[0]) else 0.0
        return 0.5 * dot.omega ** 2 * jnp.sum(x * x) + ee
    return energy


def potential_gate(dot: Dot, x: np.ndarray, rtol: float = 1e-10) -> dict:
    import jax
    import jax.numpy as jnp
    v = np.asarray(jax.vmap(potential_fn(dot))(jnp.asarray(x)))
    ref = np.array([potential_np(xx.reshape(dot.n, 2), dot) for xx in np.asarray(x)])
    diff = float(np.max(np.abs(v - ref) / np.abs(ref)))
    return {"name": "potential", "value": diff, "pass": bool(diff <= rtol),
            "detail": f"trap and Coulomb energy on {len(ref)} samples vs numpy pair sums"}


def fd_step(dot: Dot) -> Callable:
    """Batched x -> the finite-difference step: 1e-4 l, and at most 0.002 of the closest pair's distance r. At the
    cusp (psi ~ 1 + r) the differences err by h^2 / (24 r^3), and in the plane pairs come close often enough
    (probability ~ r^2) that a fixed step fails kinetic_paths for correct states."""
    import jax.numpy as jnp
    iu, h = np.triu_indices(dot.n, 1), MOL.FD_STEP_BOHR * dot.length

    def step(x):
        if dot.n < 2:
            return h
        r = x.reshape(-1, dot.n, 2)
        d = jnp.min(jnp.linalg.norm(r[:, iu[0]] - r[:, iu[1]], axis=-1), axis=-1)
        return jnp.minimum(h, 2e-3 * d)
    return step


def local_energy_fn(model, variables, dot: Dot, method: str = "fwdlap") -> Callable:
    """Batched x (batch, N * 2) -> (E_loc complex, T_lap complex, T_grad real); molecule.py's Laplacians, the
    finite differences with fd_step."""
    import jax
    from .continuum import logpsi_fn
    kin = MOL.kinetic_parts_batched(logpsi_fn(model, variables), dot.n * 2, method, fd_step(dot))
    pot = jax.vmap(potential_fn(dot))

    def f(x):
        tl, tg = kin(x)
        return tl + pot(x), tl, tg
    return f


# ------------------------------------------------------------------ the size of the dot, and the sampler's start

def noninteracting_energy(dot: Dot) -> float:
    """omega times the sum of the lowest oscillator levels (nx + ny + 1), both spins."""
    return dot.omega * float(sum(sum(a + b + 1 for a, b in orbitals(n)) for n in (dot.n_up, dot.n_dn)))


def rms_radius(dot: Dot) -> float:
    """The expected root mean square radius: <r^2> of the non-interacting dot (virial theorem: E0 / (N omega^2)) plus
    that of the classical charge in the trap, density ~ sqrt(1 - r^2 / R^2) with R^3 = 3 pi N / (4 omega^2), 2 R^2 / 5.
    Only the start uses it."""
    quantum = noninteracting_energy(dot) / (dot.n * dot.omega ** 2)
    classical = 0.4 * (3 * math.pi * dot.n / (4 * dot.omega ** 2)) ** (2 / 3) if dot.n > 1 else 0.0
    return math.sqrt(quantum + classical)


def start_positions(rng: np.random.Generator, dot: Dot, n_conf: int, width: float) -> np.ndarray:
    return width * rng.standard_normal((n_conf, dot.n * 2))


# ------------------------------------------------------------------ energies no state can go below

@lru_cache(maxsize=None)
def two_electron_energy(omega: float, m: int = 0, size: int = 80) -> float:
    """The energy of two electrons at relative angular momentum m (0: opposite spins, 1: equal spins), numerically exact.

    The centre of mass has energy omega; the relative motion is h = -lap + omega^2 r^2 / 4 + 1 / r. It is diagonalised
    in the functions r^m L_k^(2m+1)(b r) exp(-b r / 2), which contain the cusp, at the best of a few scales b. The
    integrands, 1 / r and m^2 / r^2 included, are polynomials times t^p e^-t with p = max(2 m - 1, 0), t = b r, so the
    Gauss-Laguerre rule of that weight is exact. A diagonalisation in a finite basis converges from above, so this is
    an upper bound: its error is below 1e-9 relative (80 against 110 functions), and tests/test_quantum_dot.py brackets
    it from both sides by counting the nodes of the radial solution. `floor` takes FLOOR_RTOL off."""
    from scipy.linalg import eigh
    from scipy.special import eval_genlaguerre, gammaln, roots_genlaguerre
    a, k = 2 * m + 1, np.arange(size)
    p = max(2 * m - 1, 0)
    t, w = roots_genlaguerre(size + 4, p)
    norm = np.exp(0.5 * (gammaln(k + 1) - gammaln(k + a + 1)))
    f = norm * eval_genlaguerre(k, a, t[:, None])             # orthonormal under t^a e^-t
    df = -norm * np.where(k > 0, eval_genlaguerre(np.maximum(k - 1, 0), a + 1, t[:, None]), 0.0)
    g = df - 0.5 * f                                          # (t^m f e^(-t/2))' = t^m e^(-t/2) (g + m f / t)
    s = np.sqrt(w * t ** (a - p))[:, None]
    F, G = s * f, s * (g + m * f / t[:, None])
    kin = G.T @ G + m * m * (F / t[:, None]).T @ (F / t[:, None])
    r2, r1 = F.T @ (t[:, None] ** 2 * F), F.T @ (F / t[:, None])
    reach = (2 / omega ** 2) ** (1 / 3) + 6 * omega ** -0.5
    best = min(float(eigh(b * b * kin + omega ** 2 / (4 * b * b) * r2 + b * r1, eigvals_only=True,
                          subset_by_index=[0, 0])[0]) for b in np.array([1.0, 1.5, 2.0, 3.0]) * size / reach)
    return omega + best


def floor(dot: Dot) -> dict:
    """A lower bound on the energy of every state with N_up and N_dn electrons, for two the exact energy (less
    FLOOR_RTOL). The inequalities below are proven; the two-electron energies are floating-point results, not certified
    ones, so this is a numerical guard and no certificate: `certified` is always False.

    H is the sum over pairs of [h_i + h_j + (N - 1) / r_ij] / (N - 1), and an antisymmetric state's mean of each term is
    at least that two-electron problem's lowest energy at the pair's symmetry, L^2 E_2(omega / L^2) with L = N - 1
    (lengths scaled by L). The non-interacting energy is the other bound (the repulsion is positive)."""
    free, n = noninteracting_energy(dot), dot.n

    def guard(energy, how):
        return {"energy": energy, "how": how, "kind": "numerical_guard", "certified": False}
    if n < 2:
        return guard(free, "one electron: omega")
    L = n - 1
    same = math.comb(dot.n_up, 2) + math.comb(dot.n_dn, 2)
    pairs = L * sum(c * two_electron_energy(dot.omega / L ** 2, m) for c, m in ((dot.n_up * dot.n_dn, 0), (same, 1)) if c)
    pairs *= 1 - FLOOR_RTOL
    if n == 2:
        return guard(pairs, f"two electrons: numerical solution of the radial equation, less {FLOOR_RTOL:g} relative")
    if pairs > free:
        return guard(pairs, f"numerical two-electron energies summed over the pairs, less {FLOOR_RTOL:g} relative")
    return guard(free, "the non-interacting energy")


# ------------------------------------------------------------------ known states

def orbitals(n: int) -> list[tuple[int, int]]:
    """The n lowest oscillator orbitals (nx, ny), shell by shell."""
    out, s = [], 0
    while len(out) < n:
        out += [(s - ny, ny) for ny in range(s + 1)]
        s += 1
    return out[:n]


def determinant_energy(dot: Dot) -> float:
    """<H> of the determinant of the lowest oscillator orbitals, in closed form up to rounding.

    With 1 / r = 2 / sqrt(pi) int_0^inf exp(-u^2 r^2) du the Coulomb integrals split into x and y. In (x + x') / sqrt 2
    and (x - x') / sqrt 2 each is a polynomial times a Gaussian (Gauss-Hermite), and in t = u / sqrt(u^2 + 1/2) the
    remaining integral is int_0^1 P(t^2) / sqrt(1 - t^2) dt (Gauss-Chebyshev): every quadrature is exact."""
    occ = [np.array(orbitals(k), int).reshape(-1, 2) for k in (dot.n_up, dot.n_dn)]
    top = max(int(o.max()) for o in occ if len(o))
    nq = 4 * top + 4
    z, wz = np.polynomial.hermite.hermgauss(nq)
    X, S = np.meshgrid(z, z, indexing="ij")
    W = np.outer(wz, wz)
    ts = np.cos((np.arange(nq) + 0.5) * np.pi / nq)
    direct, exchange = 0.0, 0.0
    for t in ts:
        d = S * math.sqrt(1 - t * t)
        p, q = hermite_np((X + d) / math.sqrt(2), top), hermite_np((X - d) / math.sqrt(2), top)
        D = np.einsum("aij,aij,bij,bij,ij->ab", p, p, q, q, W, optimize=True)      # (aa|bb)
        K = np.einsum("aij,bij,aij,bij,ij->ab", p, p, q, q, W, optimize=True)      # (ab|ab)
        o = np.concatenate(occ)
        direct += np.sum(D[np.ix_(o[:, 0], o[:, 0])] * D[np.ix_(o[:, 1], o[:, 1])])
        for s in occ:
            exchange += np.sum(K[np.ix_(s[:, 0], s[:, 0])] * K[np.ix_(s[:, 1], s[:, 1])])
    coulomb = 0.5 * (direct - exchange) * math.sqrt(math.pi / 2) / nq
    return noninteracting_energy(dot) + math.sqrt(dot.omega) * coulomb


def hermite_np(x: np.ndarray, top: int) -> np.ndarray:
    """Oscillator functions 0 .. top without the factor exp(-x^2 / 2), normalised; shape (top + 1, ...)."""
    out = [np.full_like(x, math.pi ** -0.25)]
    for k in range(top):
        out.append(math.sqrt(2 / (k + 1)) * x * out[k] - (math.sqrt(k / (k + 1)) * out[k - 1] if k else 0.0))
    return np.stack(out)


def determinant_model(dot: Dot, alpha: float = 1.0):
    """The determinant of the lowest oscillator orbitals at trap alpha * omega, as a flax module without parameters."""
    import flax.linen as nn
    import jax.numpy as jnp
    w = alpha * dot.omega
    blocks = [(0, orbitals(dot.n_up)), (dot.n_up, orbitals(dot.n_dn))]

    class OscillatorDeterminant(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = math.sqrt(w) * x.reshape(x.shape[0], dot.n, 2)
            out = -0.5 * jnp.sum(r * r, axis=(1, 2)).astype(jnp.complex128)
            for lo, orb in blocks:
                if not orb:
                    continue
                f = [jnp.ones(r[:, lo:lo + len(orb)].shape)]
                for k in range(max(max(o) for o in orb)):
                    f.append(math.sqrt(2 / (k + 1)) * r[:, lo:lo + len(orb)] * f[k]
                             - (math.sqrt(k / (k + 1)) * f[k - 1] if k else 0.0))
                s, la = jnp.linalg.slogdet(jnp.stack([f[a][..., 0] * f[b][..., 1] for a, b in orb], axis=-1))
                out = out + la + jnp.log(s.astype(jnp.complex128))
            return out
    return OscillatorDeterminant(), {}


def two_electron_model(omega: float):
    """The closed-form ground state (sum_k c_k r12^k) exp(-omega (r1^2 + r2^2) / 2) at omega = 1 or 1/6, and its energy."""
    import flax.linen as nn
    import jax.numpy as jnp
    coeff, energy = CLOSED_FORM[omega]

    class TwoElectrons(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = jnp.linalg.norm(x[:, :2] - x[:, 2:], axis=-1)
            p = sum(c * r ** k for k, c in enumerate(coeff))
            return (jnp.log(p) - 0.5 * omega * jnp.sum(x * x, axis=-1)).astype(jnp.complex128)
    return TwoElectrons(), {}, energy


# ------------------------------------------------------------------ the measurement

def evaluate(inst: dict, model, variables, *, seed: int, max_hours: float = 12.0, min_samples: int | None = None,
             method: str | None = None, state_id: str = "", log: Callable = print, second: bool = False,
             chunk: int = 64, **overrides) -> dict:
    """Score one state of a quantum dot: the scorecard of measure.scorecard plus the physics gates. second: the second
    measurement, with one-electron moves and the other Laplacian (molecule.kinetic_methods)."""
    from . import measure as Me
    from .continuum import compression_gate, continuity_gates, spread_pick
    dot = dot_of(inst)
    size, moves = rms_radius(dot), "one" if second else "all"
    cfg = dict(QDOT, first_step=(1.0 if second else 0.3) * dot.length, max_step=2 * size,
               start_width=size / math.sqrt(2))
    cfg.update(overrides)
    cfg["n_chains"] = cfg["n_chains"] or MOL.default_chains()
    methods = MOL.kinetic_methods(model, second)
    method = method or methods[0]
    # Moves of all electrons take steps ~ 1 / sqrt(N): 8 N of them per sample (log|psi| keeps about 0.1 of its
    # correlation) and 100 N in the burn-in. Of one-electron moves, 1000 per electron in the burn-in.
    if "thin" not in overrides:
        cfg["thin"] = max(cfg["thin"], 8 * dot.n)
    if "n_burn" not in overrides:
        cfg["n_burn"] = max(cfg["n_burn"], (1000 if second else 100) * dot.n)
    budget = min_samples or budget_of(dot)
    desc = (f"{'all-electron' if moves == 'all' else 'one-electron'} Gaussian Metropolis, {cfg['n_chains']} chains, "
            f"{cfg['thin']} moves per sample, step tuned to acceptance {cfg['target_acc']} in the first 80 % of "
            f"{cfg['n_burn']} burn-in moves")
    log(f"[quantum dot] {inst['instance_id']}: {desc}; budget {budget} samples; cap {max_hours} h; seed {seed}")
    ser = MOL.collect(model, variables, dot, seed=seed, n_chains=cfg["n_chains"], n_burn=cfg["n_burn"],
                      thin=cfg["thin"], block=cfg["block"], min_samples=budget, max_seconds=max_hours * 3600,
                      method=method, cfg=cfg, log=log, moves=moves, chunk=chunk, local_energy=local_energy_fn,
                      start=start_positions, tag="quantum dot")
    gx, lp = ser["gate_samples"], ser["logpsi"]
    outer = float(np.max(np.linalg.norm(gx.reshape(-1, 2), axis=1)))

    def across(rng):                     # a random direction, long enough to cross the dot from any electron
        u = rng.standard_normal(2)
        return 2 * (outer + 3 * dot.length) * u / np.linalg.norm(u)
    card = Me.scorecard(inst, ser, state_id=state_id or Me.state_hash(variables), sampler_desc=desc)
    low = floor(dot)
    slack = 3 * card["sigma_total"] + 1e-12 * low["energy"]             # rounding, for states without an error bar
    rng, base = np.random.default_rng(seed), np.asarray(lp(gx))
    gates = [
        potential_gate(dot, gx),
        MOL.kinetic_paths(lambda m: local_energy_fn(model, variables, dot, m),
                          spread_pick(ser["compression_samples"], MOL.KINETIC_PATHS_SAMPLES),
                          MOL.paths_methods(model, method), sigma=card["sigma_total"], chunk=min(chunk, 64),
                          unit=dot.omega),
        MOL.kinetic_estimators_gate(ser["t_lap"], ser["t_grad"], one_sided=True),
        *continuity_gates(lp, gx, dot.n, 2, across, length=dot.length, seed=seed, what=" across the dot"),
        compression_gate(lp, ser["compression_samples"], dot.n, 2, centre=np.zeros(2), seed=seed,
                         what=" (about the trap's centre)", global_c=STRETCH),
        MOL.antisymmetry_gate(lp, dot.n_up, dot.n, 2, gx, base, rng),
        MOL.decay_gate(lp, dot.n, 2, gx, base, rng, centre=np.zeros(2), reach=outer,
                       distances=tuple(d * dot.length for d in DECAY),
                       detail="log|psi| falls as one electron moves 5, 10, 20 omega^-1/2 beyond the outermost electron "
                              "(8 samples)"),
        {"name": "floor", "value": card["energy_total"] - low["energy"],
         "pass": bool(card["energy_total"] >= low["energy"] - slack),
         "kind": low["kind"], "certified": low["certified"],
         "detail": f"energy minus the numerical guard {low['energy']:.10g} ({low['how']}); below it by more than 3 error bars fails"}]
    card.update(state_hash=Me.state_hash(variables), physics_gates=gates, stop=ser["stop"], step_bohr=ser["step"],
                local_energy=f"verifier trap and Coulomb sums + kinetic by {method} "
                             f"({MOL._METHOD_NAMES.get(method, method)})",
                variant="second" if second else "first", moves=moves, budget_samples=budget)
    if not gates[-1]["pass"]:
        card["plausibility"] = (f"numerical inconsistency: below the numerical guard {low['energy']:.10g} "
                                f"({low['how']}); bug until shown otherwise")
    if not all(g["pass"] for g in gates):
        card["status"] = "fail"
    elif card["status"] == "pass" and any(g.get("status") == "warn" for g in gates):
        card["status"] = "warn"
    card["qualified"] = bool(card["status"] != "fail" and card["stop"] == "budget")
    card["__METRIC__"] = card["energy_per_site"]
    card["scorer"] = "qrec_verify.quantum_dot v1.15"
    return card


def determinant_check(inst: dict, *, seed: int = 7, max_hours: float = 1.0, min_samples: int = 2 ** 15,
                      log: Callable = print, **overrides) -> dict:
    """Known state at full size: the oscillator determinant must score its closed-form energy within 4 sigma, and its
    kinetic plus trap energy must be the sum of the oscillator levels on every configuration."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    dot = dot_of(inst)
    model, variables = determinant_model(dot)
    ref, free = determinant_energy(dot), noninteracting_energy(dot)
    card = evaluate(inst, model, variables, seed=seed, max_hours=max_hours, min_samples=min_samples,
                    state_id="oscillator determinant", log=log, **overrides)
    x = start_positions(np.random.default_rng(seed), dot, 8, rms_radius(dot) / math.sqrt(2))
    kin = np.asarray(local_energy_fn(model, variables, dot)(jnp.asarray(x))[1])
    dev = float(np.max(np.abs(kin + 0.5 * dot.omega ** 2 * np.sum(x * x, axis=1) - free)) / free)
    z = (card["energy_total"] - ref) / card["sigma_total"] if card["sigma_total"] > 0 else \
        (0.0 if abs(card["energy_total"] - ref) < 1e-9 * ref else float("inf"))
    return {"instance_id": inst["instance_id"], "state": "determinant of the lowest oscillator orbitals",
            "expected_total": ref, "energy_total": card["energy_total"], "sigma_total": card["sigma_total"],
            "z": float(z), "noninteracting": free, "kinetic_plus_trap_max_rel_dev": dev, "status": card["status"],
            "gates": card["gates"], "physics_gates": card["physics_gates"],
            "pass": bool(abs(z) < 4 and dev < 1e-8 and card["status"] != "fail")}


def info(inst: dict) -> dict:
    from . import instance as I
    dot = dot_of(inst)
    rows = {k: None if r is None else {"energy_per_site": r["energy"], "method": r.get("method"),
                                       "bound_type": r.get("bound_type")}
            for k, r in (("target", I.target(inst)), ("qmbl_record", I.record(inst)))}
    return {"instance_id": inst["instance_id"], "model": inst["model"], "params": inst["params"],
            "lattice": inst["lattice"], "boundary": inst.get("boundary"), "n_electrons": dot.n, "n_up": dot.n_up,
            "n_dn": dot.n_dn, "per_site_divisor": I.per_site_divisor(inst),
            "units": "effective hartree, total energy (RULES.md 16.2)", **rows, "numerical_guard": floor(dot),
            "budget_samples": budget_of(dot), "sampler": dict(QDOT, n_chains=MOL.CHAINS),
            "known_state": {"state": "neel-check scores the determinant of the lowest oscillator orbitals",
                            "energy_total": determinant_energy(dot)}}
