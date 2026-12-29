"""Opt-in determinant-guided burn for constrained exchange samplers, with exact outer MH."""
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
        return fn


def propose(engine, edges, f, x, beta, seeds, mode=0):
    batch, n = x.shape
    if (mode not in (-1, 0, 1) or n not in (8, 16, 64, 96, 196) or f.shape != (n, n) or edges.ndim != 2 or edges.shape[1] != 2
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
        self.lp = self.target(self.x)
        self.moved = np.zeros(self.k, dtype=np.int64)
        self.changes = np.zeros(s.n_chains, dtype=np.int64)
        self.report = dict(sweeps=0, physical_accepted=0, physical_changed=0, inner_attempts=0, inner_accepted=0, direct_attempts=0,
                           direct_accepted=0, outer_accepted=0, swaps=0, swapped=0, replays=0,
                           max_drift=0., max_final_error=0., reference_paths=0,
                           repeat_max=0., replicas=r, sites=self.n, ordinary_extra=0,
                           guide_sha256=hashlib.sha256(data).hexdigest())

    def target(self, x):
        lp = np.asarray(self.vs.log_value(x))
        if lp.shape != (len(x),) or not np.isfinite(lp).all():
            raise ValueError("invalid full-state log amplitude during guided burn")
        return 2. * lp.real

    def step(self):
        b = self.beta.reshape(-1)
        w = self.report
        for mode in (0, -1):
            seeds = self.rng.bit_generator.random_raw(self.k)
            y, stats = propose(self.engine, self.edges, self.f, self.x, b, seeds, mode)
            if mode == 0:
                # Check an entire randomly selected proposal path in every sweep.
                i = self.probes.integers(self.k)
                sl = slice(i, i+1)
                yr, sr = propose(self.engine, self.edges, self.f, self.x[sl], b[sl], seeds[sl], 1)
                if (not np.array_equal(yr, y[sl]) or stats[i, 1] != sr[0, 1]
                        or abs(stats[i, 0] - sr[0, 0]) > 1.e-8):
                    raise ValueError("proposal disagrees with dense determinant path")
                w["reference_paths"] += 1
                w["replays"] += int(stats[:, 4].sum())
                w["max_drift"] = max(w["max_drift"], float(stats[:, 5].max()))
                w["max_final_error"] = max(w["max_final_error"], float(stats[:, 2].max()))
                w["inner_attempts"] += self.n * self.k
                w["inner_accepted"] += int(stats[:, 1].sum())
                # Q is reversible under |det|^(2 beta). Its reverse/forward
                # ratio is exactly the inverse ratio of guide probabilities.
                correction = -2 * b * stats[:, 0]
            else:
                w["direct_attempts"] += self.k
                correction = stats[:, 0]  # log(active_start / active_end)
            new_lp = self.target(y)
            ratio = b * (new_lp - self.lp) + correction
            if not np.isfinite(ratio).all():
                raise ValueError("invalid Metropolis ratio")
            take = np.log1p(-self.rng.random(self.k)) < ratio
            moved = take & np.any(self.x != y, axis=1)
            self.moved += moved
            if mode == 0:
                self.changes += moved[b == 1.]
                w["physical_accepted"] += int(take[b == 1.].sum())
                w["physical_changed"] += int(moved[b == 1.].sum())
            self.x[take], self.lp[take] = y[take], new_lp[take]
            w["outer_accepted" if mode == 0 else "direct_accepted"] += int(take.sum())
        if self.r > 1:
            w["swaps"] += self.k // 2
            w["swapped"] += exchange_temperatures(self.beta, self.lp.reshape(self.beta.shape), self.rng)
        w["sweeps"] += 1

    def advance(self, count):
        import jax.numpy as jnp
        for _ in range(count):
            self.step()
        # Independently re-evaluate the target on all replicas at each boundary.
        error = float(np.max(np.abs(self.target(self.x) - self.lp)))
        if error > 1.e-8 or not np.array_equal(np.sort(self.beta, axis=1), self.ladder):
            raise ValueError("guided burn target repeat or replica check failed")
        self.report["repeat_max"] = max(self.report["repeat_max"], error)
        self.report["min_physical_changes"] = int(self.changes.min())
        self.report["min_moves"] = int(self.moved.min())
        s = self.vs.sampler_state
        changes = dict(σ=jnp.asarray(self.x, dtype=s.σ.dtype), log_prob=jnp.asarray(self.lp))
        if self.r > 1:
            idx = np.argmax(self.beta, axis=1)
            changes.update(beta=jnp.asarray(self.beta), beta_0_index=jnp.asarray(idx, dtype=s.beta_0_index.dtype))
        self.vs.sampler_state = s.replace(**changes)
