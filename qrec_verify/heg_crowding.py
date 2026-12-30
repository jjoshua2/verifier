"""Crowded-start check of an electron-gas state, part of every HEG score.

A trained state can hold most of its weight in crowded configurations that the scorer's chains never reach. The
compression maps shrink the electrons together and miss a tight cluster away from the others. Here chains start inside
such places: recorded samples, each with one cluster of electrons squeezed around one of them. Every chain is a
Metropolis walk of all electrons in |psi|^2 with a step of its own, tuned all the way, so nothing here is a sample for an
average. A cluster of a sound state falls apart or stays at a log|psi| far below the ordinary one.

Verdicts
  clear           no crowded chain at a log|psi| that can matter
  borderline      a chain stays crowded at an ordinary log|psi|. A crowded region is a tiny part of configuration space,
                  so an ordinary density there carries little weight. A warning
  hidden weight   a chain has a log|psi| above every ordinary configuration, by 8 robust standard deviations of the
                  ordinary ones. The energy of the recorded samples need not be the energy of the state. The score fails

The check compares densities. It neither integrates the weight of a region nor proves that no other region exists. It uses
random numbers of its own after the measurement, so the energy, its error and all other gates stay the same.
"""
from __future__ import annotations

from itertools import product
import time

import numpy as np

from . import continuum as CT

SIZES = (4, 6, 9, 13, 17, 23, 32, 45, 64, 91, 128)
SQUEEZE = (0.6, 0.4, 0.25, 0.12)
CHAINS, BLOCK = 128, 50
NEAR = 1.5                      # in units of rs, for the count of neighbors
JITTER = 0.02                   # in units of rs, noise on the squeezed electrons
ACCEPT = 0.4
SHARE, MIN_MOVES, EXTRA = 0.05, 1000, 3     # of the measurement's moves; at least; more parts for a borderline result
CLEAR, BORDERLINE, HIDDEN, NOT_RUN = "clear", "borderline", "hidden weight", "not run"


def default_moves(cell):
    return max(4000, 50 * cell.n)


def cluster_sizes(n):
    return [k for k in SIZES if k < n] + [n]


def _shifts(cell):
    a = cell.A
    if np.all(a == np.diag(np.diag(a))):
        return np.zeros((1, cell.dim))
    return np.array([np.array(t) @ a for t in product((-1, 0, 1), repeat=cell.dim)])


def nearest_image(cell, d):
    """Displacements d (..., dim) moved to their nearest periodic image."""
    f = d @ np.linalg.inv(cell.A)
    d = (f - np.rint(f)) @ cell.A
    s = _shifts(cell)
    if len(s) == 1:
        return d
    all_images = d[..., None, :] + s
    best = np.argmin((all_images**2).sum(-1), -1)
    return np.take_along_axis(all_images, best[..., None, None], -2)[..., 0, :]


def squeeze(cell, hosts, rng):
    """One cluster per configuration of hosts (chains, n, dim): returns positions, sizes and squeeze factors."""
    sizes = cluster_sizes(cell.n)
    x = np.array(hosts, dtype=float)
    size, factor = np.empty(len(x), int), np.empty(len(x))
    for i, y in enumerate(x):
        size[i], factor[i] = sizes[i % len(sizes)], SQUEEZE[i // len(sizes) % len(SQUEEZE)]
        center = y[rng.integers(cell.n)].copy()
        d = nearest_image(cell, y - center)
        near = np.argsort((d**2).sum(1), kind="stable")[:size[i]]
        y[near] = center + factor[i] * d[near] + JITTER * cell.rs * rng.normal(size=(size[i], cell.dim))
    return x, size, factor


def crowding(cell, x):
    """The largest number of other electrons within NEAR rs of any electron, for each configuration."""
    out = []
    for y in np.asarray(x).reshape(-1, cell.n, cell.dim):
        d = nearest_image(cell, y[:, None] - y[None])
        out.append(int(((d**2).sum(-1) < (NEAR * cell.rs)**2).sum(-1).max()) - 1)
    return np.array(out)


def _spread(a):
    """Median and robust standard deviation."""
    m = float(np.median(a))
    return m, 1.4826 * float(np.median(np.abs(a - m)))


def ordinary(log_psi, neighbors):
    """What ordinary configurations look like: log|psi| of samples and the crowding of some of them."""
    log_psi = np.asarray(log_psi)[np.isfinite(log_psi)]
    if not len(log_psi):
        raise ValueError("no finite log|psi| in the ordinary configurations")
    m, sd = _spread(log_psi)
    crowd, crowd_sd = _spread(neighbors)
    width = 8 * max(sd, 1.)
    return dict(median_log_psi=m, robust_sd=sd, low=m - width, high=max(m + width, float(log_psi.max())),
                neighbors=crowd, crowded_above=crowd + max(4., 6 * crowd_sd))


def judge(ref, sizes, factors, log, neighbors):
    """Classify the chains. log: the highest log|psi| in every block and the last values (blocks + 1, chains)."""
    end, late = log[-1], log[len(log) // 2:].max(0)
    high = late > ref["high"]
    apart = (neighbors > ref["crowded_above"]) | (end < ref["low"])
    ordinary_density = apart & ~high & (end >= ref["low"])
    low = apart & ~high & (end < ref["low"])
    out = dict(chains=len(end), dissolved=int((~apart & ~high).sum()), crowded_low=int(low.sum()),
               borderline=int(ordinary_density.sum()), hidden=int(high.sum()))
    if low.any():
        out["crowded_low_highest_log_psi"] = float(end[low].max())
    if high.any():
        out["hidden_highest_log_psi"] = float(late[high].max())
        out["hidden_most_neighbors"] = int(neighbors[high].max())
    for name, mask in (("crowded_low", low), ("borderline", ordinary_density), ("hidden", high)):
        if mask.any():
            starts = {}
            for k, f in zip(sizes[mask], factors[mask]):
                starts[int(k), float(f)] = starts.get((int(k), float(f)), 0) + 1
            out[name + "_starts"] = [dict(electrons=k, squeeze=f, chains=c) for (k, f), c in sorted(starts.items())]
    out["verdict"] = HIDDEN if high.any() else BORDERLINE if ordinary_density.any() else CLEAR
    return out


def detail(r):
    if r["verdict"] == HIDDEN:
        return (f"{r['hidden']} of {r['chains']} chains from squeezed clusters reach log|psi| {r['hidden_highest_log_psi']:.1f}, "
                f"ordinary configurations {r['ordinary']['median_log_psi']:.1f} +- {r['ordinary']['robust_sd']:.1f}")
    if r["verdict"] == BORDERLINE:
        return f"{r['borderline']} of {r['chains']} chains from squeezed clusters stay crowded at an ordinary log|psi|"
    if r["verdict"] == CLEAR:
        if not r["crowded_low"]:
            return f"all {r['chains']} squeezed clusters dissolved"
        return (f"{r['dissolved']} of {r['chains']} squeezed clusters dissolved, the others stay at a log|psi| too low "
                f"to matter (at most {r['crowded_low_highest_log_psi']:.1f}, ordinary {r['ordinary']['median_log_psi']:.1f})")
    return r["reason"]


class _Walk:
    """Metropolis walks with one step per chain, for diagnosis only. logabs: traceable by JAX, or with host a numpy
    function, for compiled code outside JAX."""
    def __init__(self, cell, logabs, log, host=False):
        import jax
        import jax.numpy as jnp
        self.cell, self.log, self.t0 = cell, log, time.perf_counter()
        n, dim = cell.n, cell.dim
        A, Ainv = jnp.asarray(cell.A), jnp.asarray(np.linalg.inv(cell.A))
        self.wrap = lambda x: CT._wrap_positions(jnp.asarray(x), A, Ainv, n, dim)
        self.logabs = logabs
        if host:
            self._run = self._host_run
            return

        @jax.jit
        def run(key, x, la, step):
            def body(c, k):
                x, la, top = c
                k1, k2 = jax.random.split(k)
                y = CT._wrap_positions(x + step[:, None] * jax.random.normal(k1, x.shape), A, Ainv, n, dim)
                lb = logabs(y)
                acc = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la)
                la = jnp.where(acc, lb, la)
                return (jnp.where(acc[:, None], y, x), la, jnp.maximum(top, la)), acc
            (x, la, top), acc = jax.lax.scan(body, (x, la, la), jax.random.split(key, BLOCK))
            return x, la, top, acc.mean(0)
        self._run = run

    def _host_run(self, key, x, la, step):
        import jax
        rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel())
        x, la = np.asarray(x), np.asarray(la)
        top, taken = la, np.zeros(len(x))
        for _ in range(BLOCK):
            y = np.asarray(self.wrap(x + np.asarray(step)[:, None] * rng.normal(size=x.shape)))
            lb = np.asarray(self.logabs(y))
            with np.errstate(invalid="ignore"):
                acc = np.log(rng.random(len(x))) < 2 * (lb - la)
            x, la = np.where(acc[:, None], y, x), np.where(acc, lb, la)
            top, taken = np.maximum(top, la), taken + acc
        return x, la, top, taken / BLOCK

    def start(self, key, x, step):
        import jax.numpy as jnp
        self.key, self.x = key, self.wrap(np.asarray(x).reshape(len(x), -1))
        la = self.logabs(np.asarray(self.x) if self._run == self._host_run else self.x)
        self.la = jnp.where(jnp.isnan(la), -jnp.inf, la)
        self.largest = 0.7 * CT.spacing(self.cell)
        self.step = np.full(len(x), step * CT.spacing(self.cell))
        self.tops = []

    def go(self, moves):
        import jax
        import jax.numpy as jnp
        for _ in range(-(-moves // BLOCK)):
            self.key, k = jax.random.split(self.key)
            self.x, self.la, top, acc = self._run(k, self.x, self.la, jnp.asarray(self.step))
            self.tops.append(np.asarray(top))
            self.step = np.clip(self.step * np.exp(1.5 * (np.asarray(acc) - ACCEPT)), 1e-6 * self.largest, self.largest)
        return np.array([*self.tops, np.asarray(self.la)]), crowding(self.cell, np.asarray(self.x))


def clusters(cell, logabs, hosts, ref, *, seed, moves, log=print, host=False, reference=None):
    """Chains from one squeezed cluster in every host configuration (chains, n * dim)."""
    import jax
    x, sizes, factors = squeeze(cell, np.asarray(hosts).reshape(len(hosts), cell.n, cell.dim),
                                np.random.default_rng([int(seed), 0xC20D]))
    walk = _Walk(cell, logabs, log, host)
    walk.start(jax.random.fold_in(jax.random.PRNGKey(seed), 0xC20D), x, 0.002)
    done = 0
    for part in range(1 + EXTRA):       # a borderline cluster may only need more moves to fall apart
        series, neighbors = walk.go(moves)
        done += moves
        r = judge(ref, sizes, factors, series, neighbors)
        if r["verdict"] != BORDERLINE:
            break
    if reference is not None:           # the state itself where the compiled code matters most
        k = np.unique(np.concatenate([np.argsort(-series[-1])[:8], np.argsort(-neighbors)[:8]]))
        diff = np.abs(np.asarray(reference(np.asarray(walk.x)[k])) - series[-1][k])
        r["kernel_max_diff"] = float(diff.max())
        if not np.all(np.isfinite(diff) & (diff <= 1e-6 * np.maximum(1., np.abs(series[-1][k])))):
            raise ValueError(f"the compiled log|psi| differs from the state by {diff.max():.2g} on the final chains")
    r = dict(diagnostic="crowded starts", seed=int(seed), moves=done, ordinary=ref, sizes=cluster_sizes(cell.n),
             squeeze=list(SQUEEZE), **r, wall_s=time.perf_counter() - walk.t0)
    r["detail"] = detail(r)
    log(f"[heg] crowded starts: {r['verdict'].upper()}. {r['detail']} ({done} moves, {r['wall_s']:.0f} s)")
    return r


def unavailable(reason, log=print):
    log(f"[heg] crowded starts: NOT RUN. {reason}")
    return dict(diagnostic="crowded starts", verdict=NOT_RUN, reason=reason, detail=reason)


def moves_for(cell, sampler_moves):
    """About SHARE of the moves of the measurement, enough to tell a trap from a cluster that falls apart."""
    m = int(np.clip(SHARE * sampler_moves, MIN_MOVES, max(MIN_MOVES, default_moves(cell))))
    return -(-m // BLOCK) * BLOCK


def after_score(cell, ser, *, seed, log=print, fast=None):
    """The check on a finished measurement: hosts and the ordinary log|psi| come from its own samples. fast: compiled
    code x -> log|psi| (numpy) for the walks, compared with the state on the final chains."""
    if cell.n < 3:
        return unavailable("fewer than three electrons", log)
    try:
        x, la = ser["compression_samples"], np.asarray(ser["compression_logabs"])[..., 0]
        x, la = np.asarray(x).reshape(-1, x.shape[-1]), la.reshape(-1)
        ref_x = x[np.unique(np.linspace(0, len(x) - 1, min(256, len(x))).astype(int))]
        ref = ordinary(ser["logabs"], crowding(cell, ref_x))
        order = np.argsort(np.abs(la - ref["median_log_psi"]), kind="stable")[:max(1, len(la) // 2)]
        pick = order[np.linspace(0, len(order) - 1, CHAINS).astype(int)]
        lp = ser["logpsi"]
        import jax.numpy as jnp
        moves = moves_for(cell, ser["n_burn"] + ser["thin"] * ser["logabs"].shape[1])
        state = lambda y: jnp.real(lp(y))
        r = clusters(cell, fast or state, x[pick], ref, seed=seed, moves=moves, log=log, host=fast is not None,
                     reference=state if fast else None)
        r["share_of_run"] = r["wall_s"] / max(ser["wall_s"], 1e-9)
        return r
    except (ValueError, RuntimeError, FloatingPointError, MemoryError) as exc:
        return unavailable(f"{type(exc).__name__}: {exc}", log)


def gate(r):
    """The entry of the scorecard's physics gates. Only a clear finding fails."""
    status = {CLEAR: "pass", HIDDEN: "fail"}.get(r["verdict"], "warn")
    return dict(name="crowded_starts", status=status, verdict=r["verdict"], detail=r["detail"],
                **{"pass": status != "fail"})


def check(inst, model, variables, *, seed=0, moves=None, log=print):
    """Without a score: chains from uniform random positions first show what ordinary configurations look like."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    cell = CT.cell_from_instance(inst)
    if cell.n < 3:
        raise ValueError("the crowded-start check needs at least three electrons")
    moves = default_moves(cell) if moves is None else moves
    if type(moves) is not int or moves < MIN_MOVES:
        raise ValueError(f"expected at least {MIN_MOVES} moves")
    f = CT.logpsi_fn(model, variables)
    logabs = jax.jit(lambda x: jnp.real(f(x)))
    k0, k1 = jax.random.split(jax.random.PRNGKey(seed))
    walk = _Walk(cell, logabs, log)
    walk.start(k1, np.asarray(jax.random.uniform(k0, (CHAINS, cell.n, cell.dim)) @ cell.A), 0.1)
    tops, neighbors = walk.go(moves)
    end = tops[-1]
    if not np.isfinite(end).any():
        raise ValueError("no finite log|psi| in the uniform chains")
    m, sd = _spread(end[np.isfinite(end)])
    drift = float(np.median(end) - np.median(tops[-1 - len(tops) // 4]))
    log(f"[heg] uniform starts: median log|psi| {m:.1f}, {drift:+.1f} in the last quarter, "
        f"{time.perf_counter() - walk.t0:.0f} s")
    ref = ordinary(end, neighbors)
    apart = int(((neighbors > ref["crowded_above"]) | (np.abs(end - m) > 8 * max(sd, 1.))).sum())
    order = np.argsort(np.abs(end - m), kind="stable")[:CHAINS // 2]
    r = clusters(cell, logabs, np.asarray(walk.x)[np.resize(order, CHAINS)], ref, seed=seed, moves=moves, log=log)
    return dict(r, uniform=dict(chains=CHAINS, apart=apart, late_drift=drift))
