"""Has the spin order settled? Part of every score of an electron gas with both spins.

The samplers move electrons, so which spins are neighbours changes only as fast as electrons walk past each other. In a
dilute gas that can take longer than the warm-up. The energies then describe spins that still remember the start, and they
can lie below the energy of the state (Open Problems #550, #564, #565, #576, #577, #626: 2.5 to 38 microhartree per
electron, from short runs of our own).

Here one copy of the last sample of every chain goes on with another kind of move: a random up and a random down electron
exchange their places, accepted with the ratio of |psi|^2. The proposal is symmetric, so |psi|^2 stays as it is, and with it
every average, if the samples were drawn from it. Averages that change show samples that were not. Ordinary moves with a
fixed step alternate with the exchanges.

Compared are, for each chain, its recorded samples and the later half of its copy:
  neighbours   opposite minus same spin pairs within 2 rs
  long waves   the structure factor of the spin density for the shortest waves of the cell
  log|psi|
The chains are independent, so the mean change over its standard error follows Student's t if the spins had settled.

Verdicts
  settled        no change above 3.3 standard errors
  borderline     between 3.3 and 5 after three times as many moves. A warning
  not settled    above 5, by chance less than once in 50,000 runs. The score fails
  not decided    too few exchanges were accepted to say anything. A warning
  one spin       nothing to test
  not run        an error in the check. The score fails

The check finds samples that have not settled. It cannot show a spin order that neither the chains nor the exchanges reach.
It uses random numbers of its own after the measurement, so the energy, its error and all other gates stay the same.
"""
from __future__ import annotations

import time

import numpy as np

from . import continuum as CT
from .heg_crowding import _shifts

SETTLED, BORDERLINE, UNSETTLED, UNDECIDED, ONE_SPIN, NOT_RUN = (
    "settled", "borderline", "not settled", "not decided", "one spin", "not run")
REACH = 2.0                     # of the neighbours, in units of rs
TRIES, FEWEST = 4, 400          # exchanges tried per electron and chain, at least
PARTS = 3                       # as many again, up to this many times in all, while the result is open
WARN, FAIL = 3.3, 5.0           # standard errors
SWAPS = 16                      # exchanges per chain between two samples
PROTOCOL = "gas with spin exchanges 1"          # a score with them is of another protocol than one without
CERTAIN = 1e6                   # reported where there is no scatter
RECORDED, LOOKS = 8, 4          # samples of each chain from the run; looks at each copy in the later half of its way
NAMES = ("neighbours", "long_waves", "log_psi")


def spin_order(cell):
    """x (batch, n * dim) -> (batch, 2): opposite minus same spin pairs within REACH rs, and the spin structure factor of the
    shortest waves, 1 for spins without order"""
    import jax
    import jax.numpy as jnp
    n, dim = cell.n, cell.dim
    A, Ainv, shifts = jnp.asarray(cell.A), jnp.asarray(np.linalg.inv(cell.A)), jnp.asarray(_shifts(cell))
    i, j = np.triu_indices(n, 1)
    spin = np.where(np.arange(n) < cell.n_up, 1.0, -1.0)
    pair, spin = jnp.asarray(-spin[i] * spin[j]), jnp.asarray(spin)
    m = np.stack(np.meshgrid(*[np.arange(-3, 4)] * dim, indexing="ij"), -1).reshape(-1, dim)
    k = m @ (2 * np.pi * np.linalg.inv(cell.A).T)
    k2 = (k ** 2).sum(1)
    k = jnp.asarray(k[(k2 > 0) & (k2 < 1.001 * k2[k2 > 0].min())])

    def one(x):
        r = x.reshape(n, dim)
        f = (r[i] - r[j]) @ Ainv
        d = (f - jnp.round(f)) @ A
        near = jax.lax.map(lambda s: ((d + s) ** 2).sum(-1), shifts).min(0) < (REACH * cell.rs) ** 2
        a = r @ k.T
        s = ((spin @ jnp.cos(a)) ** 2 + (spin @ jnp.sin(a)) ** 2).mean() / n
        return jnp.stack([(pair * near).sum(), s])
    f = jax.jit(jax.vmap(one))
    return lambda x: np.concatenate([np.asarray(f(jnp.asarray(x[a:a + 128]))) for a in range(0, len(x), 128)])


def warm_up(done, n, moves):
    """Exchanges per chain after `done` warm-up moves: one for each move of all electrons, or for n moves of one"""
    return done if moves == "all" else done // n


class Swaps:
    """Exchanges of a random up and a random down electron, one for each chain, accepted with the ratio of |psi|^2. The proposal
    is symmetric, so they leave |psi|^2 as it is and can go between any other moves. value: x (chains, n * dim) -> log|psi|.
    Random numbers of their own, so the stream of the other moves stays the same."""

    def __init__(self, cell, value, seed):
        self.cell, self.value, self.rng = cell, value, np.random.default_rng([int(seed), 0x5AB])
        self.tried = self.accepted = 0

    def go(self, x, la, times):
        c = self.cell
        x, la = np.array(x, dtype=np.float64), np.array(la, dtype=np.float64)
        rows = np.arange(len(x))
        for _ in range(times):
            i, j = self.rng.integers(c.n_up, size=len(x)), c.n_up + self.rng.integers(c.n - c.n_up, size=len(x))
            y = x.reshape(len(x), c.n, c.dim).copy()
            y[rows, i], y[rows, j] = y[rows, j].copy(), y[rows, i].copy()
            y = y.reshape(x.shape)
            lb = np.asarray(self.value(y), dtype=np.float64)
            with np.errstate(invalid="ignore"):
                ok = np.log(self.rng.random(len(x))) < 2 * (lb - la)
            x, la = np.where(ok[:, None], y, x), np.where(ok, lb, la)
            self.tried += 1
            self.accepted += float(ok.mean())
        return x, la

    def report(self):
        return dict(tried=self.tried, accepted=self.accepted)


class Copies:
    """One Metropolis chain from each row of x, exchanges and moves in turn. logabs: x -> log|psi|. step: of the moves of all
    electrons, the same for all chains and fixed before x was sampled. A step found on x itself, or on other chains, would tie
    the changes of the chains to their starts or to each other, and judge() takes them as independent."""

    def __init__(self, cell, logabs, x, seed, step):
        self.cell, self.logabs, self.rng = cell, logabs, np.random.default_rng([int(seed), 0x5B1])
        self.Ainv = np.linalg.inv(cell.A)
        self.x = np.array(x, dtype=np.float64)
        self.la = self._value(self.x)
        if not np.isfinite(self.la).all():
            raise ValueError("log|psi| of a recorded sample is not finite")
        self.rows, self.tried, self.exchanged, self.moved = np.arange(len(x)), 0, 0, 0
        self.step = float(step)
        if not 0 < self.step < np.inf:
            raise ValueError(f"a step of {step}")

    def _value(self, x):
        return np.asarray(self.logabs(x), dtype=np.float64)

    def _take(self, x, la, y):
        lb = self._value(y)
        with np.errstate(invalid="ignore"):
            ok = np.log(self.rng.random(len(x))) < 2 * (lb - la)
        return np.where(ok[:, None], y, x), np.where(ok, lb, la), ok.mean()

    def _move(self, x, la, step):
        c = self.cell
        y = (x + step * self.rng.normal(size=x.shape)).reshape(len(x), c.n, c.dim)
        f = y @ self.Ainv
        return self._take(x, la, ((f - np.floor(f)) @ c.A).reshape(x.shape))

    def go(self, cycles):
        c = self.cell
        for _ in range(cycles):
            i, j = self.rng.integers(c.n_up, size=len(self.x)), c.n_up + self.rng.integers(c.n - c.n_up, size=len(self.x))
            y = self.x.reshape(len(self.x), c.n, c.dim).copy()
            y[self.rows, i], y[self.rows, j] = y[self.rows, j].copy(), y[self.rows, i].copy()
            self.x, self.la, a = self._take(self.x, self.la, y.reshape(self.x.shape))
            self.exchanged += a
            self.tried += 1
            self.x, self.la, a = self._move(self.x, self.la, self.step)
            self.moved += a


def grade(worst, exchanged, needed):
    return UNSETTLED if worst >= FAIL else UNDECIDED if exchanged < needed else BORDERLINE if worst >= WARN else SETTLED


def cycles_of(n):
    """Exchanges tried per chain in one part of the check"""
    cycles = max(FEWEST, TRIES * n)
    return cycles // 2, -(-cycles // (2 * LOOKS))


def record_problem(r, n, n_up, chains):
    """None if the numbers of a finished check lead to its verdict, for the audit of a card"""
    if not isinstance(r, dict):
        return "no record"
    if not 0 < n_up < n:
        return None if r.get("verdict") == ONE_SPIN else "one spin has nothing to settle"
    number = lambda v: type(v) in (int, float) and abs(v) <= 1e300      # noqa: E731  (no nan, no infinity, no giant integer)
    first, look = cycles_of(n)
    part = first + LOOKS * look
    tried, exchanged, worst = (r.get(k) for k in ("tried", "exchanged", "worst_t"))
    if type(tried) is not int or tried not in [part * k for k in range(1, PARTS + 1)] or r.get("chains") != chains:
        return "another number of exchanges or chains"
    if not number(exchanged) or not 0 <= exchanged <= tried or r.get("needed") != min(n_up, n - n_up) / 2:
        return "impossible exchanges"
    ts = []
    for name in NAMES:
        q = r.get(name)
        if not isinstance(q, dict) or not all(number(q.get(k)) for k in ("recorded", "after", "standard_error", "t")) or q["standard_error"] < 0:
            return f"no numbers for {name}"
        # t was the mean change over its error, cut at CERTAIN. The two means are rounded sums over the chains, and nothing else
        # may differ.
        t, change = q["t"], q["after"] - q["recorded"]
        rounding = 16 * np.finfo(float).eps * (abs(q["after"]) + abs(q["recorded"]))
        if q["standard_error"] > 0:
            # Clip before dividing. A subnormal standard error can overflow
            # the quotient even though the reported statistic is bounded.
            se = q["standard_error"]
            limit = CERTAIN * se
            low, high = (min(max(change + s * rounding, -limit), limit) / se for s in (-1, 1))
            wrong = not low - 1e-9 * abs(low) <= t <= high + 1e-9 * abs(high)
        else:                                               # the same change in every chain
            wrong = abs(change) > rounding and t != (CERTAIN if change > 0 else -CERTAIN) or t not in (0, CERTAIN, -CERTAIN)
        if wrong:
            return f"{name}: t doesn't follow from the change and its error"
        ts.append(abs(q["t"]))
    if not number(worst) or worst != max(ts):
        return "the worst t is another"
    verdict = grade(worst, exchanged, r["needed"])
    if r.get("verdict") != verdict or (verdict in (BORDERLINE, UNDECIDED) and tried != PARTS * part):
        return f"the numbers say {verdict}"
    return None


def judge(before, after, exchanged, needed):
    """before, after: (chains, 3), the means of each chain"""
    out, worst = {}, 0.0
    for name, a, b in zip(NAMES, np.asarray(before).T, np.asarray(after).T):
        d = b - a
        if not np.isfinite(d).all():
            raise ValueError(f"{name}: not finite")
        se = float(d.std(ddof=1) / len(d) ** 0.5)
        # The same change in every chain is the clearest one, not the absence of one.
        t = float(np.clip(d.mean() / se, -CERTAIN, CERTAIN)) if se > 0 else float(np.sign(d.mean()) * CERTAIN)
        out[name] = dict(recorded=float(a.mean()), after=float(b.mean()), standard_error=se, t=t)
        worst = max(worst, abs(t))
    out["worst_t"] = worst
    out["verdict"] = grade(worst, exchanged, needed)
    return out


def detail(r):
    if r["verdict"] in (NOT_RUN, ONE_SPIN):
        return r["reason"]
    if r["verdict"] == UNDECIDED:
        return (f"only {r['exchanged']:.1f} exchanges of an up and a down electron per chain were accepted in {r['tried']} tries, "
                f"{r['needed']:.0f} are needed to say whether the spin order has settled")
    name = max(NAMES, key=lambda k: abs(r[k]["t"]))
    v = r[name]
    text = dict(neighbours="opposite minus same spin neighbours", long_waves="the long waves of the spin density", log_psi="log|psi|")[name]
    return (f"{text}: {v['recorded']:.4g} in the recorded samples, {v['after']:.4g} +- {v['standard_error']:.2g} after "
            f"{r['exchanged']:.0f} accepted exchanges per chain ({v['t']:+.1f} standard errors)")


def compare(cell, logabs, recorded, *, seed, step, log=print, recorded_logabs=None, energy=None, energies=None, reference=None):
    """recorded (chains, k, n * dim): samples of each chain in their order, the copies start from the last ones. energy, energies:
    code for local energies and those of the last samples, for an estimate of the shift. reference: the state's own log|psi|"""
    t0 = time.perf_counter()
    recorded = np.asarray(recorded)
    chains, k = recorded.shape[:2]
    pick = np.unique(np.linspace(0, k - 1, min(RECORDED, k)).astype(int))
    look, some = spin_order(cell), recorded[:, pick].reshape(chains * len(pick), -1)
    la = np.asarray(logabs(some)) if recorded_logabs is None else np.asarray(recorded_logabs)[:, pick].ravel()
    before = np.concatenate([look(some), la[:, None]], 1).reshape(chains, len(pick), 3).mean(1)
    copies = Copies(cell, logabs, recorded[:, -1], seed, step)
    (first, more), needed = cycles_of(cell.n), min(cell.n_up, cell.n - cell.n_up) / 2
    for part in range(PARTS):
        seen = []
        copies.go(first)
        for _ in range(LOOKS):
            copies.go(more)
            seen.append(np.concatenate([look(copies.x), copies.la[:, None]], 1))
        r = judge(before, np.mean(seen, 0), copies.exchanged, needed)
        if r["verdict"] in (SETTLED, UNSETTLED):
            break
    if reference is not None:
        rows = np.unique(np.linspace(0, chains - 1, 16).astype(int))
        diff = np.abs(np.asarray(reference(copies.x[rows])) - copies.la[rows])
        r["kernel_max_diff"] = float(diff.max())
        if not np.all(np.isfinite(diff) & (diff <= 1e-6 * np.maximum(1., np.abs(copies.la[rows])))):
            raise ValueError(f"the compiled log|psi| differs from the state by {diff.max():.2g} on the final copies")
    if energy is not None:
        d = (np.asarray(energy(copies.x)) - np.asarray(energies)) / cell.n
        r["energy_change_per_electron"] = dict(mean=float(d.mean()), standard_error=float(d.std(ddof=1) / len(d) ** 0.5), hartree=True)
    r = dict(diagnostic="spin order", seed=int(seed), chains=chains, tried=copies.tried, exchanged=float(copies.exchanged),
             needed=needed, step_bohr=copies.step, moves_accepted=float(copies.moved / copies.tried), **r, wall_s=time.perf_counter() - t0)
    r["detail"] = detail(r)
    log(f"[heg] spin order: {r['verdict'].upper()}. {r['detail']} ({r['wall_s']:.0f} s)")
    return r


def unavailable(reason, log=print, verdict=NOT_RUN):
    log(f"[heg] spin order: {verdict.upper()}. {reason}")
    return dict(diagnostic="spin order", verdict=verdict, reason=reason, detail=reason)


def after_score(cell, ser, *, seed, moves="all", log=print, fast=None, energy=None):
    """The check on a finished measurement. moves: "all" or "one" electron at a time, the measurement's. Its step was fixed at
    the end of its warm-up; one for all electrons is about sqrt(n) shorter than one for a single electron. fast, energy: compiled code for log|psi| and the local energy, if a kernel ran"""
    if not 0 < cell.n_up < cell.n:
        return unavailable("all spins are alike", lambda s: None, ONE_SPIN)
    import jax.numpy as jnp
    try:
        lp = ser["logpsi"]
        state = lambda y: np.asarray(jnp.real(lp(jnp.asarray(y))))
        r = compare(cell, fast or state, ser["compression_samples"], seed=seed, log=log,
                    step=ser["step"] / (cell.n ** 0.5 if moves == "one" else 1),
                    recorded_logabs=np.asarray(ser["compression_logabs"])[..., 0], energy=energy,
                    energies=np.asarray(ser["compression_e"])[:, -1, 0] if energy else None, reference=state if fast else None)
        r["share_of_run"] = r["wall_s"] / max(ser["wall_s"], 1e-9)
        return r
    except (ValueError, RuntimeError, FloatingPointError, MemoryError) as exc:
        return unavailable(f"{type(exc).__name__}: {exc}", log)


def gate(r):
    """The entry of the scorecard's physics gates. A clear finding fails, and so does a check that didn't run: nothing else in
    a score looks at the spins. An open result is a warning."""
    status = {SETTLED: "pass", ONE_SPIN: "pass", UNSETTLED: "fail", NOT_RUN: "fail"}.get(r["verdict"], "warn")
    return dict(name="spin_order", status=status, verdict=r["verdict"], detail=r["detail"], **{"pass": status != "fail"})
