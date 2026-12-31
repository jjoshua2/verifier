"""Opt-in spin diagnostics. The sampler owns every draw and all stopping gates.

Report-only observation is allowed on a score. Any start override or permission
to stop on observed energies makes the entire experiment a screen.
"""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from . import measure


def burn_forecast(done, total, wall, durations, cap, chains, budget, *, first_interval=None, sweeps=1):
    """durations contains seconds/sweep after excluding the first (cold) call."""
    if not durations:
        # A cold forecast can warn, never stop. The first chunk of an ordinary
        # report-only run may itself take hours.
        # Startup before the first timed chunk is paid once. The chunk
        # itself still includes cold work and the first boundary check.
        elapsed = wall if first_interval is None else first_interval
        estimate = wall + elapsed * (total - done) / done
        return dict(cold_burn_finish_s=estimate, infeasible=False)
    # Even the quickest of three warm intervals must miss the cap by a factor of two.
    fast = min(durations[-3:])
    remaining = total - done
    estimate = wall + fast * remaining
    bad = len(durations) >= 3 and remaining > 0 and estimate > 2 * cap
    row = dict(seconds_per_sweep=fast, burn_finish_s=estimate,
               sampling_finish_s=estimate + fast * sweeps * math.ceil(budget / chains),
               infeasible=bad)
    if remaining and estimate > cap:
        # Reserve half a new run for production. PT and plain chains cost different
        # amounts, so the chain count is a pilot suggestion, not a speed guarantee.
        row["suggested_screen"] = dict(spin_burn=max(1, min(total - 1, int(min(total, 0.5 * cap / fast)))),
                                       second=True, spin_chains=min(32, chains))
    return row


def _tails(x):
    """Each row is a chain or the pool. Keep unavailable fits explicit, including ties."""
    n = x.shape[1]
    center = np.median(x, axis=1)
    dev = np.abs(x - center[:, None])
    mad = np.median(dev, axis=1)
    scale = 1.4826 * mad
    largest = dev.max(axis=1)
    z = np.divide(largest, scale, out=np.full_like(scale, np.nan), where=scale > 0)
    spikes = (dev > 12 * scale[:, None]).sum(axis=1)
    result = dict(median=center, mad=mad, max_abs=np.abs(x).max(axis=1),
                  max_deviation=largest, max_robust_z=z, spikes=spikes)
    for name, k in (("sqrt", math.isqrt(n)), ("pct1", n // 100)):
        alpha = np.full(len(x), np.nan)
        if 2 <= k < n:
            part = np.partition(dev, n-k-1, axis=1)
            ref = part[:, n-k-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                # Difference of logs also works when top/ref would overflow.
                gap = (np.log(part[:, -k:]) - np.log(ref[:, None])).mean(axis=1)
                np.divide(1., gap, out=alpha, where=(ref > 0) & (gap > 0))
        result["hill_" + name] = alpha
        result["k_" + name] = np.full(len(x), k)
    return [{key: v.item() if np.isfinite(v) else None for key, v in zip(result, row)}
            for row in zip(*result.values())]


def _groups(block, labels):
    """Compare independent chain summaries. Keep temporal dependence inside chains."""
    moments, summaries, flags = {}, {}, set()
    for name in sorted(set(labels)):
        x = block[labels == name]
        means = x.mean(axis=1)
        # Between-chain differences count, even when a chain never moves.
        squares = ((x - means.mean()) ** 2).mean(axis=1)
        moments[name] = (means, squares)
        summaries[name] = dict(chains=len(x), mean=means.mean(), variance=squares.mean())
    comparisons = []
    for a, b in combinations(moments, 2):
        if min(summaries[a]["chains"], summaries[b]["chains"]) < 8:
            continue
        row = dict(groups=[a, b])
        for field, left, right in zip(("mean", "variance"), moments[a], moments[b]):
            diff = left.mean() - right.mean()
            se = math.hypot(*(g.std(ddof=1) / math.sqrt(len(g)) for g in (left, right)))
            # Roundoff or a minuscule variance change is not a start failure.
            threshold = 1e-12 if field == "mean" else 1e-20
            separated = abs(diff) > max(6 * se, threshold)
            if field == "variance":
                separated &= max(left.mean(), right.mean()) > 4 * min(left.mean(), right.mean())
            if separated:
                flags.add((a, b, field, int(np.sign(diff))))
            row[field] = dict(delta=diff, chain_se=se, separated=bool(separated))
        comparisons.append(row)
    return summaries, comparisons, flags


def inspect_block(prefix, width, labels, previous=()):
    """Inspect a (chains, steps) prefix in per-site units, without modifying it."""
    x = np.asarray(prefix, dtype=float)
    labels = np.asarray(labels)
    if (x.ndim != 2 or not x.shape[0] or not 0 < width <= x.shape[1] or
            labels.shape != (len(x),) or not np.isfinite(x).all()):
        raise ValueError("expected finite chain histories, one start label per row and a valid block width")
    pool = _tails(x.reshape(1, -1))[0]
    rows = _tails(x)
    chain, step = np.unravel_index(np.argmax(np.abs(x - pool["median"])), x.shape)
    extreme = x[chain, step]
    # Identical tail values can make the Hill denominator zero. Retain the
    # concentration and location of these samples rather than calling this safe.
    same = x[chain] == extreme
    stop = np.flatnonzero(~same[step:])
    pool.update(chain=int(chain), draw=int(step + 1), value=extreme, start=str(labels[chain]),
                repetitions=int(same.sum()), consecutive=int(stop[0] if stop.size else len(same) - step))
    for values, row in zip(x, rows):
        row["spikes_vs_pool"] = int((np.abs(values - pool["median"]) > 12 * 1.4826 * pool["mad"]).sum())
    # Small k is reported descriptively. Never stop on an exponent estimate.
    warnings = []
    for method in ("sqrt", "pct1"):
        alpha = pool["hill_" + method]
        if pool["k_" + method] >= 16:
            if alpha is None and pool["max_deviation"] > 0:
                warnings.append(method + "_unresolved")
            elif alpha is not None and alpha < 3:
                warnings.append(method + ("_below_2" if alpha < 2 else "_below_3"))
    if pool["spikes"]:
        warnings.append("spikes")
    groups, comparisons, flags = _groups(x[:, -width:], labels)
    if len(groups) > 1 and any(g["chains"] < 8 for g in groups.values()):
        warnings.append("small_start_group")
    if flags:
        warnings.append("start_disagreement")
    # A single trapped chain can inflate its own group SE. Test extreme
    # deviations from the *pooled* median as well, even for a tied Hill tail.
    # The quantile guard protects discrete and nearly constant spectra with
    # a tiny MAD and a substantial second mode.
    q90 = np.quantile(np.abs(x - pool["median"]), 0.90)
    pool["q90_deviation"] = q90
    threshold = max(0.5, 1000 * 1.4826 * pool["mad"], 20 * q90)
    pool["extreme_threshold"] = threshold
    reason = None
    if pool["max_deviation"] > threshold:
        # A single rare, legitimate draw can be arbitrarily far from the bulk.
        # Warn immediately, but require a sustained excursion on one chain.
        warnings.append("extreme_draw")
        if x.size >= 256 and x.shape[1] >= 4:
            delta = x - pool["median"]
            windows = np.lib.stride_tricks.sliding_window_view(delta, 4, axis=1)
            sustained = (windows > threshold).all(axis=-1) | (windows < -threshold).all(axis=-1)
            if sustained.any():
                chain, start = np.unravel_index(sustained.argmax(), sustained.shape)
                pool["excursion"] = dict(chain=int(chain), start=str(labels[chain]),
                                         first_draw=int(start + 1), fourth_draw=int(start + 4))
                reason = "extreme_local_energy"
    if reason is None and len(previous) >= 2 and flags.intersection(*previous[-2:]):
        reason = "persistent_start_disagreement"
    return dict(samples=x.size, steps=x.shape[1], pooled=pool, warnings=warnings,
                block_groups=groups, comparisons=comparisons, would_stop=reason), rows, flags


def _physical(state, n):
    if hasattr(state, "beta_0_index"):
        return np.arange(n) * (len(state.σ) // n) + np.asarray(state.beta_0_index)
    return np.arange(n)


def _atomic(path, write, *, create=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.close()
            if create:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class SpinWatch:
    def __init__(self, report, meta, *, early=False, starts=None, warm=None, trace=False):
        if starts is not None and warm is not None:
            raise ValueError("choose starts or checkpoint")
        self.report = Path(report)
        self.checkpoint = self.report.with_suffix(self.report.suffix + ".npz")
        self.trace = Path(str(self.report) + ".trace.npz") if trace else None
        self.witnesses = []
        self.early = early
        self.starts, self.warm = starts, warm
        self.screen = bool(early or starts or warm)
        self.identity = {k: meta.get(k) for k in ("instance_sha256", "state_file_sha256",
                         "checkpoint_sha256", "entry_point", "framework")}
        self.data = dict(mode="screen" if self.screen else "observe", early_abort=early,
                         provenance=meta, burn=[], blocks=[], status="running",
                         units="real local energy per site", aborted=False)
        self.durations = []
        self.previous = []
        self.warned = set()
        self.deferred = self.continuing = False

    def save(self, *, create=False):
        if self.deferred:
            return
        payload = (measure.to_json(self.data) + "\n").encode()
        _atomic(self.report, lambda f: f.write(payload), create=create)

    def begin(self, vs, seed, n_burn, cap, budget, log, *, sweeps=1, resumable=False, continuing=False):
        import jax.numpy as jnp
        self.log = log
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("expected finite, positive cap")
        self.cap, self.total, self.budget, self.sweeps = cap, n_burn, budget, sweeps
        self.nc = n = vs.sampler.n_chains
        state = vs.sampler_state
        self.labels = np.full(n, "random", dtype="U8")
        self.data.update(seed=seed, n_burn=n_burn, max_seconds=cap, budget=budget,
                         chains=n, replicas=getattr(vs.sampler, "n_replicas", 1))
        if self.starts or self.warm:
            if vs.sampler.reset_chains:
                raise ValueError("custom starts require persistent spin chains")
            ids = _physical(state, n)
            x = np.asarray(state.σ).copy()
            with np.load(self.starts or self.warm, allow_pickle=False) as z:
                if self.warm:
                    if json.loads(z["identity"].item()) != self.identity or z["x"].shape != (n, x.shape[1]):
                        raise ValueError("incompatible spin checkpoint")
                    groups = [("warm", z["x"])]
                else:
                    groups = [("stored", z["x"])]
                    if "crowded" in z:
                        groups.append(("crowded", z["crowded"]))
                start = 0
                for name, configs in groups:
                    if configs.ndim != 2 or configs.dtype.kind not in "iuf":
                        raise ValueError("expected a matrix of real spin configurations")
                    count = n if self.warm else min(len(configs), n // (1 + len(groups)))
                    if (configs.shape[1] != x.shape[1] or not count or
                            not np.isin(configs, [-1, 1]).all() or
                            (vs.sampler.hilbert.constrained and np.any(configs.sum(axis=1) != 0))):
                        raise ValueError("invalid spin configurations or sector")
                    sl = slice(start, start + count)
                    x[ids[sl]] = configs[:count]
                    self.labels[sl] = name
                    start += count
            # MCState.sample resets log probabilities before the next move.
            vs.sampler_state = state.replace(σ=jnp.asarray(x))
        self.data["starts"] = self.labels.tolist()
        self.report.parent.mkdir(parents=True, exist_ok=True)
        self.continuing = continuing
        if self.checkpoint.exists() or self.checkpoint.is_symlink():
            raise FileExistsError(self.checkpoint)
        if self.trace is not None and (self.trace.is_symlink() or (self.trace.exists() and not continuing)):
            raise FileExistsError(self.trace)
        if self.report.is_symlink() or (self.report.exists() and not continuing):
            raise FileExistsError(self.report)
        if continuing:
            return  # spin_resume checks ownership and restores the history before any write
        if resumable:
            # A crash before the first save must not leave an orphaned report.
            self.deferred = True
            self.data["run_id"] = os.urandom(16).hex()
            return
        self.report.touch(exist_ok=False)
        self.save()

    def burn(self, done, step, seconds, wall):
        guide = self.data.get("guided_burn")
        extra = guide is not None and guide["ordinary_extra"] > 0
        # A guided sweep, an ordinary sweep and a scored block have
        # different costs. Never price the latter two at the guide rate.
        if extra:
            forecast = dict(phase="ordinary", burn_finish_s=wall, infeasible=False)
        else:
            total = self.total
            if guide is not None:
                from .guided import EXTRA
                total -= EXTRA
            if done > step and seconds > 0:
                self.durations.append(seconds / step)
            forecast = burn_forecast(done, total, wall, self.durations, self.cap, self.nc, self.budget,
                                     first_interval=seconds if done == step and seconds > 0 else None,
                                     sweeps=self.sweeps)
            if guide is not None:
                forecast.pop("sampling_finish_s", None)
                forecast["phase"] = "guide"
                for prefix in ("", "cold_"):
                    key = prefix + "burn_finish_s"
                    if key in forecast:
                        forecast[prefix + "guide_finish_s"] = forecast.pop(key)
        self.data["burn"].append(dict(sweeps=done, seconds=seconds, elapsed_s=wall, **forecast))
        phase = "guide" if guide is not None else "burn"
        if forecast.get("cold_" + phase + "_finish_s", 0) > self.cap and done < self.total:
            self.log("[spin] cold burn estimate exceeds the cap, awaiting warm timings")
        if "suggested_screen" in forecast:
            self.warned.add("burn_over_cap")
            finish = forecast[phase + "_finish_s"]
            self.log(f"[spin] estimated {phase} {finish/3600:.2f} h "
                     f"vs {self.cap/3600:g} h cap, screen options {forecast['suggested_screen']}")
        self.save()
        if self.early and forecast.get("infeasible"):
            self.log("[spin] burn-in infeasible at these settings")
            return "infeasible_burn"

    def block(self, blocks, divisor, wall, *, samples=None, logpsi=None):
        prefix = np.concatenate(blocks, axis=1).real / divisor
        row, chains, flags = inspect_block(prefix, blocks[-1].shape[1], self.labels, self.previous)
        if self.trace is not None:
            # Take the most extreme draw of this block and a predetermined
            # comparator. Neither changes the energy or consumes sampler RNG.
            self.trace_divisor = float(divisor)
            self.trace_blocks = blocks
            width = blocks[-1].shape[1]
            recent = prefix[:, -width:]
            if (np.shape(samples)[:2] != recent.shape or np.shape(logpsi) != recent.shape
                    or np.ndim(samples) != 3 or not np.isin(samples, (-1, 1)).all()):
                raise ValueError("trace needs one binary spin configuration and log amplitude per draw")
            i, j = np.unravel_index(np.abs(recent - np.median(recent)).argmax(), recent.shape)
            for a, b in ((i, j), (0, 0)):
                self.witnesses.append((a, prefix.shape[1] - width + b, samples[a, b].astype(np.int8),
                                       logpsi[a, b]))
        self.latest = prefix
        self.previous = self.previous[-1:] + [flags]
        row.update(block=len(blocks), elapsed_s=wall)
        self.data["blocks"].append(row)
        self.data["chains_latest"] = chains
        for msg in row["warnings"] + ([row["would_stop"]] if row["would_stop"] else []):
            if msg not in self.warned:
                self.log(f"[spin] block {len(blocks)}: {msg} (see {self.report})")
                self.warned.add(msg)
        self.save()
        if self.early:
            return row["would_stop"]

    def publish(self):
        if self.deferred:
            self.deferred = False
            self.save(create=True)

    def finish(self, vs, reason, *, incomplete=False):
        self.publish()
        aborted = self.early and reason in (
            "infeasible_burn", "extreme_local_energy", "persistent_start_disagreement",
            "time_cap_in_burn_in", "time_cap")
        if aborted:
            state = vs.sampler_state
            x = np.asarray(state.σ)[_physical(state, self.nc)]
            _atomic(self.checkpoint, lambda f: np.savez(f, x=x, identity=json.dumps(self.identity)))
            self.data["checkpoint"] = str(self.checkpoint)
            self.log(f"[spin] screen aborted: {reason}, saved physical starts to {self.checkpoint}")
        if self.data["blocks"]:
            from .spin_stability import assess
            stability = self.data["tail_stability"] = assess(self.latest)
            for msg in stability["warnings"]:
                self.warned.add(msg)
                self.log(f"[spin] final diagnostic: {msg} (see {self.report})")
        if self.trace is not None and self.witnesses:
            chain, step, x, lp = zip(*self.witnesses)
            total = np.concatenate(self.trace_blocks, axis=1).real
            # Keep the exact totals if per-site rounding would change the
            # variance checks. Eigenstate and tied-value checks are delicate.
            extra = {} if np.array_equal(total, self.latest * self.trace_divisor) else {"total": total}
            digest = self._write_trace(energy=self.latest, chain=chain, step=step, x=x, logpsi=lp,
                                       seed=self.data["seed"], identity=json.dumps(self.identity, sort_keys=True),
                                       divisor=self.trace_divisor, **extra)
            self.data["trace"] = dict(path=str(self.trace), sha256=digest, samples=self.latest.size,
                                      rows_per_block=["max_abs_from_block_median", "first"],
                                      indexing="zero-based chain and step")
        self.data.update(aborted=aborted, stop=reason,
                         status="aborted" if aborted else "incomplete" if incomplete else "finished")
        self.save()
        return dict(spin_screen=self.screen, aborted=aborted, abort_report=str(self.report),
                    spin_advisories=sorted(self.warned))

    def _write_trace(self, **values):
        # Publish only a complete archive, without replacing an existing trace. A crash
        # between trace and scorecard may leave the exact file we are about to produce.
        with tempfile.NamedTemporaryFile(dir=self.trace.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez(f, **values)
                f.close()
                with tmp.open("rb") as src:
                    digest = hashlib.file_digest(src, "sha256").hexdigest()
                if "run_id" in self.data and "pending_trace_sha256" not in self.data:
                    self.data["pending_trace_sha256"] = digest
                    self.save()
                try:
                    os.link(tmp, self.trace)
                except FileExistsError:
                    if not self.continuing or self.trace.is_symlink():
                        raise
                    with self.trace.open("rb") as old:
                        if hashlib.file_digest(old, "sha256").hexdigest() != digest:
                            raise ValueError("existing spin trace differs from the replay")
                self.data.pop("pending_trace_sha256", None)
                return digest
            finally:
                tmp.unlink(missing_ok=True)
