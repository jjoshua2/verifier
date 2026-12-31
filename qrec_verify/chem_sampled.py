"""Any state in a Gaussian basis of more than chem.MAX_ORBITALS (128) orbitals: local energies with random excitations.

A configuration of N electrons in n orbitals is connected with up to N n others by moving one electron and N^2 n^2 / 4 by moving two,
millions for some rows, too many to ask a state for on every sample. So the local energy

    E(x) = H_xx + sum over electrons i and empty orbitals a of h_x(a, i) R(i -> a)
                + sum over pairs of electrons i < j and empty orbitals a, b of (ai|bj) R(i -> a, j -> b)

is estimated. R is psi(y) / psi(x) with the fermions' sign; for two electrons of one spin both orders of a and b count, which gives the
exchange integral. The verifier draws DOUBLES terms of the last sum with known probabilities P(i, j) p_i(a) p_j(b) and averages the term
over its probability. Up to SINGLES terms of the first sum are all counted, and above that so many are drawn with probabilities q(a, i).
Both averages are right for every psi and every x, so the energy keeps its meaning: the mean of E(x) over |psi|^2 is the state's energy.
A single E(x) carries extra noise. The error bar contains it, and the variance on the card is too large by it, so an exact state does
not show zero variance here.

Probabilities. |(ai|bj)| <= s_i(a) s_j(b) with s_i(a) = sqrt((ai|ai)), and R is about sqrt(n(a) / n(i)) with the mean occupations n of the
state. So p_i(a) follows s_i(a) sqrt(n(a)), P(i, j) the product of the sums of p_i and p_j before scaling, and q(a, i) follows
|h_x(a, i)| sqrt(n(a) / n(i)). Each has a small constant part, so no weight is large unless R is. The first measurement and the
second use other constant parts and other random numbers. Electrons (pairs) come from one draw in each of so many equal parts of the
cumulative probabilities, which spreads the draws.

The random numbers come from the score's seed, the number of the call and the place in it, so a score with the same seed repeats itself. The
plain evaluation reuses the keys of the call that it checks. A configuration that comes back, as the Hartree-Fock one does in half of all samples
of many states, gets new draws each time. With draws fixed by the configuration alone, their error on such a one would never average
out, and the error bar would not show it.

Sampler. With uniform moves of electrons almost every proposal in a large basis goes to an orbital that is nearly empty in the state. Here an
electron, or two at once, go to orbital a with a fixed chance q(a) that follows the occupation n(a) of the state, its square root and
a constant part. Metropolis-Hastings corrects for q, so the sampled |psi|^2 is exact for any q. The occupations are counted in two pilot
runs, the first of which starts from the density of free atoms. The second measurement counts its own ones with other random numbers, mixes
the three parts otherwise and adds moves of two electrons to near orbitals that don't know q.

Integrals: the Cholesky vectors of chem_large.py, and from them (pq|rr) and (pr|rq), n^2 (n + 1) / 2 numbers each.
"""

from __future__ import annotations

import itertools
import re

import numpy as np

from . import chem_large as CL

DOUBLES = 1024               # draws of (pair of electrons, a, b) for each configuration
SINGLES = 1024               # single excitations counted one by one, or drawn if there are more
PARTS = ((0.6, 0.3, 0.1), (0.3, 0.4, 0.3))         # of n, sqrt(n) and a constant in q, first and second measurement
NEAR = 0.2                    # share of the moves to near orbitals in the second measurement
PROPOSALS = 8                 # for each electron between two samples
PILOT = dict(chains=64, discard=32, samples=64)
MAX_TABLES_GB = 6.0           # for (pq|rr) and (pr|rq)
FLAT = (0.05, 0.3)            # constant part of the probabilities, first and second measurement
ROWS = 1 << 15                # configurations per call of the state


def standard(second: bool, electrons: int) -> dict:
    """The settings of a full score, which the audit asks for."""
    return dict(doubles=DOUBLES if electrons > 1 else 0, singles=SINGLES, constant_part=FLAT[bool(second)])


def guided_rule(q: np.ndarray, count: int):
    """`count` times: a random electron goes to orbital a of its spin with chance q[spin block, a], and stays if that one is taken."""
    import jax
    import jax.numpy as jnp
    from netket.sampler.rules import MetropolisRule
    n, logq = q.shape[1], np.log(q)

    class GuidedRule(MetropolisRule):
        def transition(rule, sampler, machine, parameters, state, key, sigma):
            lq, r, lpc = jnp.asarray(logq), jnp.arange(sigma.shape[0]), 0.0
            for k in jax.random.split(key, count):
                k1, k2 = jax.random.split(k)
                occ = sigma > 0.5
                i = jnp.argmax(jnp.where(occ, jax.random.uniform(k1, sigma.shape), -1.0), axis=1)
                block = i // n
                a = jax.random.categorical(k2, lq[block])
                j = jnp.where(occ[r, block * n + a], i, block * n + a)
                lpc = lpc + lq[block, i % n] - lq[block, j % n]                      # (the way back) / (the way there)
                sigma = sigma.at[r, i].set(0).at[r, j].set(1)
            return sigma, lpc
    return GuidedRule()


def chances(occupation: np.ndarray, second: bool) -> np.ndarray:
    """q (2, n) from the mean occupations (2, n) of the two spin blocks."""
    f, n = PARTS[bool(second)], occupation.shape[1]
    out = []
    for row in np.maximum(occupation, 0.0):
        parts = [row, np.sqrt(row), np.ones(n)]
        out.append(sum(w * p / p.sum() if p.sum() > 0 else w / n for w, p in zip(f, parts)))
    q = np.asarray(out)
    return q / q.sum(1, keepdims=True)


def free_atoms(inst: dict, n_dn: int, n_up: int) -> np.ndarray:
    """Occupations (2, n) of the Loewdin orbitals in the density of free atoms (pyscf's minao guess)."""
    from pyscf import scf
    from . import chem
    mol = chem.molecule(inst)
    w, U = np.linalg.eigh(mol.intor("int1e_ovlp"))
    half = (U * np.sqrt(np.maximum(w, 0))) @ U.T
    d = np.maximum(np.diag(half @ scf.hf.init_guess_by_minao(mol) @ half), 0.0)
    return np.array([d, d]) * np.array([[n_dn], [n_up]]) / d.sum()


def sampler(system, inst: dict, model, variables, *, seed: int, second: bool, n_chains: int):
    """(NetKet sampler, its description, mean occupations (2, n)) for a state above chem.MAX_ORBITALS."""
    import netket as nk
    from . import score as SC
    n, N, words = system.n_sites, system.meta["n_dn"] + system.meta["n_up"], np.random.SeedSequence([seed, 0x9107, int(second)]).generate_state(2)

    def build(q, chains):
        rules, share = [guided_rule(q, 1)] + [guided_rule(q, 2)] * (N > 1), [0.5, 0.5] if N > 1 else [1.0]
        if second and N > 1:
            rules, share = rules + [SC.two_moves_rule(system, near=True)], [s * (1 - NEAR) for s in share] + [NEAR]
        return nk.sampler.MetropolisSampler(system.hilbert, nk.sampler.rules.MultipleRules(rules, share), n_chains=chains, sweep_size=PROPOSALS * N)
    q = chances(free_atoms(inst, system.meta["n_dn"], system.meta["n_up"]), second)
    for word in words:
        vs = nk.vqs.MCState(build(q, PILOT["chains"]), model, variables=variables, n_samples=PILOT["chains"] * PILOT["samples"],
                            n_discard_per_chain=PILOT["discard"], seed=int(word))
        occupation = np.asarray(vs.samples).reshape(-1, 2, n).mean(0)
        q = chances(occupation, second)
    return build(q, n_chains), (f"{'second sampler: ' if second else ''}one or two electrons to orbitals by the state's occupation"
                                f"{' or to near ones' if second else ''}, {n_chains} chains, {PROPOSALS} proposals per electron and sample"), occupation


def tables(ints: dict) -> dict:
    """What a configuration needs: h, the Cholesky vectors by pair, (pq|rr), (pr|rq) and sqrt((pq|pq))."""
    if "sampled" not in ints:
        n, Lp, at = ints["n_orb"], ints["Lp"], CL.pair_index(ints["n_orb"])
        need = 8e-9 * n * n * (n + 1)
        if need > MAX_TABLES_GB:
            raise ValueError(f"a general state in {n} orbitals needs {need:.1f} GB for two tables of integrals, over the limit of "
                             f"{MAX_TABLES_GB:g} GB (chem_sampled.MAX_TABLES_GB). Determinants need none of them")
        p, q = np.tril_indices(n)
        by_pair = np.ascontiguousarray(Lp.T)
        exchange = np.empty((len(p), n))
        for r in range(n):
            A = by_pair[at[r]]
            exchange[:, r] = (A @ A.T)[p, q]
        ints["sampled"] = dict(h=ints["h"], L=by_pair, at=at, coulomb=by_pair @ Lp[:, at[np.arange(n), np.arange(n)]], exchange=exchange,
                               size=np.sqrt(np.sum(by_pair ** 2, axis=1))[at])
    return ints["sampled"]


def keys(rows: int, seed: int, second: bool, call: int) -> np.ndarray:
    """One random key for each row of the call."""
    import jax
    word = np.random.SeedSequence([seed, 0xD0B1, int(second), call]).generate_state(1, np.uint64)[0]
    return np.asarray(jax.random.split(jax.random.PRNGKey(int(word >> np.uint64(2))), rows))


def report(second: bool, electrons: int, orbitals: int, doubles: int | None = None, singles: int | None = None) -> dict:
    """What a card says about the draws: `standard` and the numbers that follow from the row."""
    out = standard(second, electrons)
    out.update({k: v for k, v in (("doubles", doubles), ("singles", singles)) if v is not None})
    every = electrons * orbitals
    return dict(out, singles_drawn=every > out["singles"], configurations_per_sample=1 + min(every, out["singles"]) + out["doubles"])


class LocalEnergy:
    """(variables, x) -> local energies of any state on a chem_large.FactorisedHamiltonian."""
    sampled_doubles = True
    description = ("random single and double excitations with known probabilities, right on average (chem_sampled.py), cross-checked "
                   "against plain loops on the same draws")

    def __init__(self, system, model, *, seed: int, second: bool = False, occupation=None, doubles: int = DOUBLES, singles: int = SINGLES,
                 chunk_size: int | None = None):
        import jax
        self.chunk = chunk_size                         # configurations the state gets at once, when a caller wants fewer than ROWS
        self.ints, self.model, self.seed, self.second = system.hamiltonian.ints, model, int(seed), bool(second)
        self.n, self.counts = self.ints["n_orb"], (system.meta["n_dn"], system.meta["n_up"])
        self.t = {k: jax.device_put(v) for k, v in tables(self.ints).items()}   # arguments, since XLA would copy constants of this size
        root = np.ones((2, self.n)) if occupation is None else np.sqrt(np.maximum(np.asarray(occupation, float), 1e-5))
        self.t["root"] = jax.device_put(root)
        N = sum(self.counts)
        self.pairs = np.array(list(itertools.combinations(range(N), 2)), int).reshape(-1, 2)
        self.doubles, self.singles = int(doubles) if len(self.pairs) else 0, int(singles)
        self.drawn_singles = self.singles if N * self.n > self.singles else 0
        self.rows = 1 + (self.drawn_singles or N * self.n) + self.doubles       # asked of the state for each configuration
        self.calls, self.last = 0, None                                         # calls so far, (configurations, keys) of the last one
        self._plan = jax.jit(jax.vmap(self._one, (None, 0, 0)))
        self._sum = jax.jit(lambda logs, w: _reduce(logs, w))
        self._apply = jax.jit(lambda v, y: model.apply(v, y))

    def report(self) -> dict:
        return dict(report(self.second, sum(self.counts), self.n, self.doubles, self.singles),
                    note="variance_total includes the noise of the draws, so it is above the variance of the state")

    def _one(self, t, x, key):
        """(diagonal, configurations (rows, 2 n), their factors) of one configuration."""
        import jax
        import jax.numpy as jnp
        n, (nd, nu) = self.n, self.counts
        N = nd + nu
        at, J, K, L, h = (t[k] for k in ("at", "coulomb", "exchange", "L", "h"))
        occ = x > 0.5
        modes = jnp.concatenate([jnp.nonzero(occ[:n], size=nd)[0], n + jnp.nonzero(occ[n:], size=nu)[0]])
        orb, spin = modes % n, jnp.asarray(np.repeat([0, 1], [nd, nu]))
        same = (spin[:, None] == spin[None]).astype(float)
        dd = at[orb, orb]
        diag = self.ints["e_nuc"] + jnp.sum(h[orb, orb]) + 0.5 * jnp.sum(J[dd][:, orb]) - 0.5 * jnp.sum(K[dd][:, orb] * same)
        before = jnp.concatenate([jnp.zeros(1, int), jnp.cumsum(occ.astype(int))])                 # occupied modes below

        def between(a, i):
            lo, hi = jnp.minimum(a, i), jnp.maximum(a, i)
            return before[hi] - before[lo + 1]

        def move(y, i, a, ok):
            return jnp.where(ok, y.at[i].set(0).at[a].set(1), y)
        x8 = x.astype(jnp.int8)
        flat, u = FLAT[self.second], jax.random.uniform(key, (self.drawn_singles + self.doubles, 3))

        def mixed(v, allowed):
            """Probabilities that follow v on the allowed entries, with the constant part."""
            v = v * allowed + 1e-300 * allowed
            return (1 - flat) * v / jnp.sum(v) + flat * allowed / jnp.maximum(jnp.sum(allowed), 1)

        def spread(p, v):
            """One draw in each of len(v) equal parts of the cumulative probabilities."""
            c = jnp.cumsum(p)
            return jnp.minimum(jnp.searchsorted(c / c[-1], (jnp.arange(len(v)) + v) / len(v), side="right"), len(p) - 1)
        # singles
        i = jnp.repeat(jnp.arange(N), n)
        a = jnp.tile(jnp.arange(n), N)
        free = ~occ[a + n * spin[i]]
        pa = at[a, orb[i]]
        m1 = h[a, orb[i]] + jnp.sum(J[pa][:, orb], 1) - jnp.sum(K[pa][:, orb] * same[i], 1)
        if self.drawn_singles:
            q = mixed(jnp.abs(m1) * t["root"][spin[i], a] / t["root"][spin[i], orb[i]], free.astype(float))
            k = spread(q, u[:self.drawn_singles, 0])
            i, a, free, m1 = i[k], a[k], free[k], m1[k] / (q[k] * self.drawn_singles)
        mode_a = a + n * spin[i]
        w1 = jnp.where(free, m1 * (1 - 2 * (between(mode_a, modes[i]) % 2)), 0.0)
        y1 = jax.vmap(move, (None, 0, 0, 0))(x8, modes[i], mode_a, free)
        if not self.doubles:
            return diag, jnp.concatenate([x8[None], y1]), jnp.concatenate([jnp.zeros(1), w1])
        # doubles
        empty = jnp.stack([~occ[:n], ~occ[n:]]).astype(float)[spin]                                # (N, n)
        size = t["size"][orb] * t["root"][spin] * empty
        p, total, pairs = jax.vmap(mixed)(size, empty), jnp.sum(size, 1), jnp.asarray(self.pairs)
        P = mixed(total[pairs[:, 0]] * total[pairs[:, 1]], jnp.ones(len(pairs)))
        cdf = jnp.cumsum(p, 1)
        cdf = cdf / cdf[:, -1:]
        u = u[self.drawn_singles:]
        k = spread(P, u[:, 0])
        e1, e2 = pairs[k, 0], pairs[k, 1]
        draw = jax.vmap(lambda e, v: jnp.minimum(jnp.searchsorted(cdf[e], v, side="right"), n - 1))
        a, b = draw(e1, u[:, 1]), draw(e2, u[:, 2])
        ma, mb, mi, mj = a + n * spin[e1], b + n * spin[e2], modes[e1], modes[e2]
        ok = (ma != mb) & ~occ[ma] & ~occ[mb]
        v = jnp.sum(L[at[a, orb[e1]]] * L[at[b, orb[e2]]], 1)
        inside = lambda q, lo, hi: ((q > jnp.minimum(lo, hi)) & (q < jnp.maximum(lo, hi))).astype(int)
        swaps = between(mb, mj) + between(ma, mi) - inside(mj, ma, mi) + inside(mb, ma, mi)
        w2 = jnp.where(ok, v * (1 - 2 * (swaps % 2)) / (P[k] * p[e1, a] * p[e2, b] * self.doubles), 0.0)
        y2 = jax.vmap(lambda i, a, j, b, ok: move(move(x8, j, b, ok), i, a, ok))(mi, ma, mj, mb, ok)
        return diag, jnp.concatenate([x8[None], y1, y2]), jnp.concatenate([jnp.zeros(1), w1, w2])

    def _logs(self, variables, y):
        import jax.numpy as jnp
        if self.chunk is None or self.chunk >= len(y):
            return self._apply(variables, y)
        parts = [y[s:s + self.chunk] for s in range(0, len(y), self.chunk)]
        m = len(parts[-1])                              # filled up, so that one shape is compiled
        parts[-1] = jnp.concatenate([parts[-1], jnp.repeat(y[:1], self.chunk - m, 0)])
        return jnp.concatenate([self._apply(variables, p) for p in parts])[:len(y)]

    def __call__(self, variables, x):
        import jax.numpy as jnp
        x = np.asarray(x)
        out, per = [], max(1, ROWS // self.rows)
        self.last = x, keys(len(x), self.seed, self.second, self.calls)
        self.calls += 1
        fill = lambda v: np.concatenate([v, np.repeat(v[:1], per - len(v), 0)]) if len(v) < per else v
        for s in range(0, len(x), per):
            part = x[s:s + per]
            full = jnp.asarray(fill(part))
            diag, y, w = self._plan(self.t, full, jnp.asarray(fill(self.last[1][s:s + per])))
            logs = self._logs(variables, y.reshape(-1, y.shape[-1]).astype(full.dtype)).reshape(w.shape)
            out.append(np.asarray(diag + self._sum(logs, w))[:len(part)])
        return np.concatenate(out)

    def plain(self, variables, x, key) -> np.ndarray:
        """The same estimates by plain loops: the draws of `key` repeated in numpy, matrix elements from full integral matrices, signs by
        moving electrons one at a time."""
        import jax
        import jax.numpy as jnp
        n, (nd, nu), L = self.n, self.counts, self.ints["Lp"]
        at, h = CL.pair_index(n), self.ints["h"]
        eri = lambda p, q, r, s: float(L[:, at[p, q]] @ L[:, at[r, s]])
        out = []
        flat, root = FLAT[self.second], np.asarray(self.t["root"])

        def mixed(v, allowed):
            return (1 - flat) * v / v.sum() + flat * allowed / allowed.sum()

        def spread(p, v):
            c = np.cumsum(p) / np.sum(p)
            return [min(int(np.sum(c <= (k + t) / len(v))), len(p) - 1) for k, t in enumerate(v)]
        for one, k1 in zip(np.asarray(x), key):
            u = np.asarray(jax.random.uniform(jnp.asarray(k1), (self.drawn_singles + self.doubles, 3)))
            occ = [int(m) for m in np.flatnonzero(one > 0.5)]
            e = self.ints["e_nuc"] + sum(h[m % n, m % n] for m in occ)
            for m, k in itertools.combinations(occ, 2):
                e += eri(m % n, m % n, k % n, k % n) - (eri(m % n, k % n, k % n, m % n) if m // n == k // n else 0.0)
            ys, ws, single = [one], [0.0], []

            def hop(y, a, i):
                z = y.copy()
                z[i], z[a] = 0, 1
                return z, (-1) ** int(np.sum(y[min(a, i) + 1:max(a, i)] > 0.5))
            for i in occ:
                for a in range(n):
                    if one[a + n * (i // n)] < 0.5:
                        single.append((i, a + n * (i // n), h[a, i % n] + sum(
                            eri(a, i % n, k % n, k % n) - (eri(a, k % n, k % n, i % n) if k // n == i // n else 0.0) for k in occ)))
            if self.drawn_singles:
                m = np.array([s[2] for s in single])
                q = mixed(np.abs([s * root[a // n, a % n] / root[i // n, i % n] for i, a, s in single]) + 1e-300, np.ones(len(m)))
                single = [(*single[k][:2], m[k] / (q[k] * self.drawn_singles)) for k in spread(q, u[:self.drawn_singles, 0])]
            for i, a, m in single:
                y, s = hop(one, a, i)
                ys.append(y)
                ws.append(s * m)
            p, total = {}, {}
            for i in occ:
                empty = (one[n * (i // n):n * (i // n) + n] < 0.5).astype(float)
                size = np.array([np.sqrt(eri(a, i % n, a, i % n)) for a in range(n)]) * root[i // n] * empty
                p[i], total[i] = mixed(size + 1e-300 * empty, empty), size.sum()
            if self.doubles:
                every = [(occ[r], occ[s]) for r, s in self.pairs]
                P = mixed(np.array([total[i] * total[j] for i, j in every]), np.ones(len(every)))
                v = u[self.drawn_singles:]
                for k, (_, v1, v2) in zip(spread(P, v[:, 0]), v):
                    i, j = every[k]
                    a, b = (min(int(np.sum(np.cumsum(p[q]) / np.sum(p[q]) <= t)), n - 1) for q, t in ((i, v1), (j, v2)))
                    ma, mb = a + n * (i // n), b + n * (j // n)
                    if ma == mb:
                        continue
                    y, s1 = hop(one, mb, j)
                    y, s2 = hop(y, ma, i)
                    ys.append(y)
                    ws.append(s1 * s2 * eri(a, i % n, b, j % n) / (P[k] * p[i][a] * p[j][b] * self.doubles))
            ys, step = np.array(ys, dtype=np.asarray(x).dtype), self.chunk or len(ys)
            logs = np.concatenate([np.asarray(self.model.apply(variables, jnp.asarray(ys[s:s + step]))) for s in range(0, len(ys), step)])
            with np.errstate(over="ignore", invalid="ignore"):
                e = e + np.sum(np.array(ws)[1:] * np.exp(logs[1:] - logs[0]))
            out.append(e)
        return np.asarray(out)


def _reduce(logs, w):
    import jax.numpy as jnp
    return jnp.sum(jnp.where(w == 0, 0, w * jnp.exp(logs - logs[:, :1])), 1)


CHECKED = "plain loops on the same draws"
CHECKS = 2                   # of every block, checked so


def expected(inst: dict, c: dict, meta: dict) -> bool:
    """Must the score of this card have drawn its excitations? Above chem.MAX_ORBITALS except det: and the first run of a submitted kernel."""
    from . import chem
    kernel = meta.get("kernel_sha256")
    submitted = isinstance(kernel, str) and re.fullmatch("[0-9a-f]{64}", kernel) is not None
    return (chem.is_chem(inst) and c.get("kind") != "mps" and "orbitals" not in c and "orbitals_sha256" not in meta
            and meta.get("framework") != "det" and (not submitted or c.get("variant") == "second")
            and chem.n_orbitals(inst) > chem.MAX_ORBITALS)


def evidence_problem(inst: dict, c: dict, meta: dict) -> str | None:
    """What is wrong with the record of the draws on a card, for the audit of a pair. The noise of the draws is part of its variance.
    The route (framework, kernel, own orbitals) and what the score wrote about its local energies have to tell the same story."""
    from . import chem, score as SC
    drawn, checks, text = c.get("sampled_doubles"), c.get("kernel_checks"), c.get("local_energy")
    if not expected(inst, c, meta):
        if ("sampled_doubles" in c or text == LocalEnergy.description
                or any(isinstance(g, dict) and g.get("estimator") == CHECKED for g in (checks if isinstance(checks, list) else []))):
            return "draws of excitations on a score that makes none"
        above = chem.is_chem(inst) and c.get("kind") != "mps" and chem.n_orbitals(inst) > chem.MAX_ORBITALS
        if above and "orbitals" not in c and text != (SC.DET_KERNEL if meta.get("framework") == "det" else SC.SUBMITTED):
            return "local energies that do not fit a determinant or a submitted kernel"
        return None
    if text != LocalEnergy.description:
        return "local energies that are not the drawn ones"
    p = chem.params(inst)
    want = report(c.get("variant") == "second", p["n_up"] + p["n_dn"], chem.n_orbitals(inst))
    if not isinstance(drawn, dict) or any(type(drawn.get(k)) is not type(v) or drawn[k] != v for k, v in want.items()):
        return "missing or nonstandard draws of excitations"
    for g in checks if isinstance(checks, list) and checks else [None]:
        rel = g.get("max_rel") if isinstance(g, dict) else None
        if (not isinstance(g, dict) or g.get("estimator") != CHECKED or type(g.get("n")) is not int or g["n"] != CHECKS or g.get("pass") is not True
                or type(rel) is not float or not 0 <= rel <= SC.KERNEL_CHECK["rtol"]):
            return "missing or failed check of the drawn local energies by plain loops"
    return None


def kernel_check(kernel: LocalEnergy, variables, x, rtol: float, ek=None, at=None, count: int = CHECKS) -> dict:
    """The compiled estimates against `LocalEnergy.plain` on the same draws, for the first `count` of the rows `at` of the last call.
    Without `at`, x is asked now."""
    x = np.asarray(x)
    if at is None:
        ek, at = kernel(variables, x) if ek is None else ek, np.arange(len(x))
        if kernel.last is None or not np.array_equal(kernel.last[0], x):
            kernel(variables, x)
    if not np.array_equal(kernel.last[0][at], x):
        raise ValueError("the check asks for other configurations than the last call had")
    x, ek = x[:count], np.asarray(ek)[:count]
    ref = kernel.plain(variables, x, kernel.last[1][at][:count])
    with np.errstate(invalid="ignore"):
        rel = np.abs(ek - ref) / np.maximum(1.0, np.abs(ref))
    return {"n": len(x), "max_abs_diff": float(np.max(np.abs(ek - ref))), "max_rel": float(np.max(rel)), "rtol": rtol,
            "pass": bool(np.isfinite(ref).all() and np.isfinite(ek).all() and np.all(rel <= rtol)),
            "estimator": CHECKED}
