"""Opt-in determinant-guided exchanges with full-state Metropolis corrections."""
from __future__ import annotations

import ctypes as C
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np

# Ordinary NetKet sweeps in addition to the entire guided budget.
EXTRA = 16
HYBRID = "pt-full-physical-v2"
PHYSICAL_REFRESH = 4
SOURCE = Path(__file__).with_name("guide.cpp")


def load_engine():
    """Compile only the verifier's own fixed source, never code from the guide."""
    with tempfile.TemporaryDirectory() as d:
        lib = str(Path(d) / "guide.so")
        subprocess.run(["g++", "-O3", "-march=native", "-mprefer-vector-width=512",
                        "-fno-math-errno", "-fopenmp", "-shared", "-fPIC",
                        str(SOURCE), "-o", lib], check=True)
        fn = C.CDLL(lib).proposals
        fn.argtypes = [C.c_int] * 3 + [C.c_void_p] * 7 + [C.c_int]
        fn.restype = C.c_int
        fn.sha256 = hashlib.sha256(Path(lib).read_bytes()).hexdigest()
        return fn


def propose(engine, edges, f, x, beta, seeds, mode=0):
    batch, n = x.shape
    if (mode not in (-1, 0, 1) or n not in (8, 16, 64, 96, 108, 196) or f.shape != (n, n) or edges.ndim != 2 or edges.shape[1] != 2
            or beta.shape != (batch,) or seeds.shape != (batch,) or batch > 1000000):
        raise ValueError("inconsistent proposal dimensions")
    y = np.empty((batch, n), np.int8)
    stats = np.zeros((batch, 6))
    args = [np.ascontiguousarray(a, dtype=d) for a, d in zip(
        (edges, f, x, y, beta, seeds, stats),
        (np.int32, np.float64, np.int8, np.int8, np.float64, np.uint64, np.float64))]
    rc = engine(n, batch, len(edges), *(a.ctypes.data for a in args), mode)
    if rc or not np.isfinite(stats).all() or stats[:, 2].max() > 1.e-8:
        raise ValueError(f"invalid determinant proposal, code {rc}")
    return y, stats


def exchange_temperatures(beta, lp, rng):
    """One even/odd replica exchange with the actual log target at every position."""
    nc, r = beta.shape
    idx = np.arange(0, r, 2)[None, :] + rng.integers(2, size=(nc, 1))
    nxt = (idx + 1) % r
    a = np.arange(nc)[:, None], idx
    b = a[0], nxt
    ratio = (beta[b] - beta[a]) * (lp[a] - lp[b])
    take = np.log1p(-rng.random(ratio.shape)) < ratio
    left, right = beta[a], beta[b]
    beta[a], beta[b] = np.where(take, right, left), np.where(take, left, right)
    return int(take.sum())


class GuidedBurn:
    def __init__(self, vs, path, seed):
        self._start(vs)
        data = Path(path).read_bytes()
        with np.load(io.BytesIO(data), allow_pickle=False) as guide:
            matrix = guide["f"]
            if matrix.dtype.kind != "f":
                raise ValueError("expected real floating-point pairing matrix")
            self.f = np.array(matrix, dtype=float, order="C")
        if (self.f.shape != (self.n, self.n) or not np.array_equal(self.f, self.f.T)
                or not np.isfinite(self.f).all()):
            raise ValueError("guide needs a real, finite, symmetric pairing matrix")
        self.rng = np.random.default_rng([seed, 0x47D31])
        self.probes = np.random.default_rng([seed, 0xA0D17])
        self.engine = load_engine()
        self.report["guide_sha256"] = hashlib.sha256(data).hexdigest()
        self.lp = self.target(self.x)

    def _start(self, vs):
        self.vs = vs
        s = vs.sampler
        r = getattr(s, "n_replicas", 1)
        if (s.reset_chains or s.machine_pow != 2 or not s.hilbert.constrained
                or s.rule.probabilities is not None or r not in (1, 16)):
            raise ValueError("expected persistent, uniform, constrained exchange sampler")
        self.x = np.asarray(vs.sampler_state.σ).astype(np.int8)
        self.k, self.n = self.x.shape
        if self.k != s.n_chains * r or self.n != s.sweep_size:
            raise ValueError("invalid sweep size or replica count")
        self.r = r
        self.beta = (np.array(vs.sampler_state.beta, dtype=float) if r > 1
                     else np.ones((self.k, 1)))
        if self.beta.shape != (s.n_chains, r) or not np.all((self.beta == 1).sum(axis=1) == 1):
            raise ValueError("invalid physical replica")
        self.ladder = np.sort(self.beta, axis=1)
        self.edges = np.asarray(s.rule.clusters, dtype=np.int32)
        self.moved = np.zeros(self.k, dtype=np.int64)
        self.changes = np.zeros(s.n_chains, dtype=np.int64)
        self.report = dict(sweeps=0, physical_accepted=0, physical_changed=0, inner_attempts=0, inner_accepted=0, direct_attempts=0,
                           direct_accepted=0, outer_accepted=0, swaps=0, swapped=0, replays=0,
                           max_drift=0., max_final_error=0., reference_paths=0,
                           repeat_max=0., replicas=r, sites=self.n, ordinary_extra=0)

    def target(self, x, *, proposal=False):
        lp = np.asarray(self.vs.log_value(x))
        # Only a proposed node may have zero weight. Keep the RNG stream and
        # the usual Hastings test, including a uniform draw for rejected nodes.
        nodes = np.isneginf(lp.real) if proposal else False
        if (lp.shape != (len(x),) or not np.isfinite(lp.imag).all()
                or not (np.isfinite(lp.real) | nodes).all()):
            raise ValueError("invalid full-state log amplitude during guided exchange")
        with np.errstate(over="ignore"):
            target = 2. * lp.real
        if not (np.isfinite(target) | nodes).all():
            raise ValueError("invalid full-state log probability during guided exchange")
        return target

    def _moves(self, x, lp, b, moves, changes, w):
        """Corrected determinant path and direct exchange at fixed temperatures."""
        k = len(x)
        for mode in (0, -1):
            seeds = self.rng.bit_generator.random_raw(k)
            y, stats = propose(self.engine, self.edges, self.f, x, b, seeds, mode)
            if mode == 0:
                # Check an entire randomly selected proposal path in every sweep.
                i = self.probes.integers(k)
                sl = slice(i, i+1)
                yr, sr = propose(self.engine, self.edges, self.f, x[sl], b[sl], seeds[sl], 1)
                if (not np.array_equal(yr, y[sl]) or stats[i, 1] != sr[0, 1]
                        or abs(stats[i, 0] - sr[0, 0]) > 1.e-8):
                    raise ValueError("proposal disagrees with dense determinant path")
                w["reference_paths"] += 1
                w["replays"] += int(stats[:, 4].sum())
                w["max_drift"] = max(w["max_drift"], float(stats[:, 5].max()))
                w["max_final_error"] = max(w["max_final_error"], float(stats[:, 2].max()))
                w["inner_attempts"] += self.n * k
                w["inner_accepted"] += int(stats[:, 1].sum())
                # Q is reversible under |det|^(2 beta). Its reverse/forward
                # ratio is exactly the inverse ratio of guide probabilities.
                correction = -2 * b * stats[:, 0]
            else:
                w["direct_attempts"] += k
                correction = stats[:, 0]  # log(active_start / active_end)
            new_lp = self.target(y, proposal=True)
            ratio = b * (new_lp - lp) + correction
            if not np.isfinite(lp).all() or not (np.isfinite(ratio) | (np.isneginf(ratio) & np.isneginf(new_lp))).all():
                raise ValueError("invalid Metropolis ratio")
            take = np.log1p(-self.rng.random(k)) < ratio
            moved = take & np.any(x != y, axis=1)
            moves += moved
            if mode == 0:
                changes += moved[b == 1.]
                w["physical_accepted"] += int(take[b == 1.].sum())
                w["physical_changed"] += int(moved[b == 1.].sum())
            x[take], lp[take] = y[take], new_lp[take]
            w["outer_accepted" if mode == 0 else "direct_accepted"] += int(take.sum())
        w["sweeps"] += 1

    def step(self):
        w = self.report
        self._moves(self.x, self.lp, self.beta.reshape(-1), self.moved, self.changes, w)
        if self.r > 1:
            w["swaps"] += self.k // 2
            w["swapped"] += exchange_temperatures(self.beta, self.lp.reshape(self.beta.shape), self.rng)

    def advance(self, count):
        for _ in range(count):
            self.step()
        self._sync()

    def _sync(self):
        import jax.numpy as jnp
        # Independently re-evaluate the target on all replicas at each boundary.
        error = float(np.max(np.abs(self.target(self.x) - self.lp)))
        if not error <= 1.e-8 or not np.array_equal(np.sort(self.beta, axis=1), self.ladder):
            raise ValueError("guided target repeat or replica check failed")
        self.report["repeat_max"] = max(self.report["repeat_max"], error)
        self.report["min_physical_changes"] = int(self.changes.min())
        self.report["min_moves"] = int(self.moved.min())
        s = self.vs.sampler_state
        # On CPU jnp.asarray may share NumPy storage. Never let a later step
        # modify a sampler state already handed to NetKet.
        changes = dict(σ=jnp.array(self.x, dtype=s.σ.dtype, copy=True),
                       log_prob=jnp.array(self.lp, copy=True))
        if self.r > 1:
            idx = np.argmax(self.beta, axis=1)
            changes.update(beta=jnp.array(self.beta, copy=True),
                           beta_0_index=jnp.asarray(idx, dtype=s.beta_0_index.dtype))
        self.vs.sampler_state = s.replace(**changes)


class GuidedProduction(GuidedBurn):
    """Corrected PT, four physical refreshes and N ordinary physical exchanges.

    Continue both independent guide streams. Read configurations and temperatures
    back from NetKet *after* the extra ordinary burn, never from the burn cache.
    """
    def __init__(self, burn):
        import jax
        import netket as nk

        self._start(burn.vs)
        state = self.vs.sampler_state
        s = self.vs.sampler
        if (self.r != 16 or not np.array_equal(self.ladder, burn.ladder)
                or not np.array_equal(self.beta.argmax(axis=1), state.beta_0_index)):
            raise ValueError("invalid production temperature ladder or physical replica")
        self.engine, self.f = burn.engine, burn.f
        self.rng, self.probes = burn.rng, burn.probes
        self.lp = self.target(self.x)
        self.refresh_moves = np.zeros(s.n_chains, dtype=np.int64)
        self.refresh_changes = np.zeros_like(self.refresh_moves)
        self.report["physical_refresh"] = dict(self.report, replicas=1,
                                               guide_sha256=burn.report["guide_sha256"])
        self.report.update(guide_sha256=burn.report["guide_sha256"], checked_draws=0,
                           max_draw_error=0., physical_attempts=0, physical_exchanges=0,
                           physical_swaps=0)
        # Keep the PT exchange graph (distance <= 2) and the full untempered
        # wave function. The auxiliary sampler supplies the RNG and counters.
        self.physical = nk.sampler.MetropolisSampler(
            s.hilbert, s.rule, n_chains=s.n_chains, sweep_size=self.n, dtype=s.dtype)
        self.state = self.physical.init_state(
            self.vs._apply_fun, self.vs.variables, seed=jax.random.fold_in(state.rng, 0x50524F44))

    def _refresh(self, idx):
        # Fixed work on every beta-one slot. Never choose a path length
        # based on the current amplitude, acceptance rate or diagnostics.
        x, lp = self.x[idx], self.lp[idx]
        beta = np.ones(len(idx))
        w = self.report["physical_refresh"]
        for _ in range(PHYSICAL_REFRESH):
            self._moves(x, lp, beta, self.refresh_moves, self.refresh_changes, w)
        error = float(np.max(np.abs(self.target(x) - lp)))
        if not error <= 1.e-8:
            raise ValueError("physical refresh target mismatch")
        w["repeat_max"] = max(w["repeat_max"], error)
        w["min_moves"] = int(self.refresh_moves.min())
        w["min_physical_changes"] = int(self.refresh_changes.min())
        return x, lp

    def sample(self, count):
        import jax.numpy as jnp

        chains = len(self.beta)
        rows = np.empty((chains, count, self.n), dtype=np.int8)
        logp = np.empty((chains, count))
        for t in range(count):
            prev = self.beta.argmax(axis=1)
            self.step()
            # Swaps change the physical slot separately for each chain.
            current = self.beta.argmax(axis=1)
            self.report["physical_swaps"] += int(np.count_nonzero(current != prev))
            idx = np.arange(chains) * self.r + current
            if not np.all(self.beta.ravel()[idx] == 1.):
                raise ValueError("missing physical replica")
            x, lp = self._refresh(idx)
            start = self.state.replace(σ=jnp.asarray(x, dtype=self.state.σ.dtype),
                                       log_prob=jnp.asarray(lp))
            _, self.state = self.physical.sample(self.vs._apply_fun, self.vs.variables,
                                                 state=start, chain_length=1)
            rows[:, t] = self.state.σ
            logp[:, t] = self.state.log_prob
            # The next proposal must start at the physical sweep's actual endpoint.
            self.x[idx], self.lp[idx] = rows[:, t], logp[:, t]
        attempts = int(self.state.n_steps_proc)
        if (attempts != self.report["sweeps"] * chains * self.n or not np.isfinite(logp).all()
                or not np.isin(rows, (-1, 1)).all() or np.any(rows.sum(axis=-1))):
            raise ValueError("invalid physical sweep count, probability or spin sector")
        accepted = np.asarray(self.state.n_accepted_proc)
        self.report.update(physical_attempts=attempts, physical_exchanges=int(accepted.sum()),
                           min_physical_exchanges=int(accepted.min()))
        self._sync()
        # Both NetKet estimator paths read MCState.samples. Replace its cached
        # burn samples and fail if the pinned cache contract changes.
        samples = jnp.asarray(rows, dtype=self.vs.sampler_state.σ.dtype)
        self.vs._samples = samples
        if self.vs.samples is not samples:
            raise RuntimeError("NetKet did not retain the production samples")
        return samples, logp

    def check(self, logp, lp):
        """Compare every retained probability with the block's independent log psi."""
        if logp.shape != lp.shape or not np.isfinite(lp).all():
            raise ValueError("invalid production log amplitudes")
        error = float(np.max(np.abs(logp - 2. * lp.real)))
        if not error <= 1.e-8:
            raise ValueError("physical production probability mismatch")
        self.report["max_draw_error"] = max(self.report["max_draw_error"], error)
        self.report["checked_draws"] += logp.size
