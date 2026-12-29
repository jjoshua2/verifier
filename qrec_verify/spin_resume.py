"""Extra state at spin checkpoint boundaries. The ordinary sampler already holds all
replicas, their temperature permutation and exact log probabilities after _sync().
Never infer sampler state from a diagnostic report, trace or warm-start file.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .resume import CannotContinue, _leaves, restore_tree


def capture(s, arrays, burn, production, watch):
    if burn is not None:
        s["guide"] = dict(report=burn.report, engine=burn.engine.sha256,
                          rng=burn.rng.bit_generator.state, probes=burn.probes.bit_generator.state)
        arrays.update(burn_moves=burn.moved, burn_changes=burn.changes)
    if production is not None:
        # Both phases share the two NumPy generators. The physical sweep has a separate JAX key.
        s["production"] = production.report
        arrays.update(pt_moves=production.moved, pt_changes=production.changes,
                      refresh_moves=production.refresh_moves, refresh_changes=production.refresh_changes,
                      physical=_leaves(production.state)[0])
    if watch is not None:
        s["watch"] = dict(data=watch.data, durations=watch.durations, warned=sorted(watch.warned),
                          trace=watch.trace is not None, previous=[sorted(p) for p in watch.previous])
        if watch.witnesses:
            for name, values in zip(("chains", "steps", "x", "lp"), zip(*watch.witnesses)):
                arrays["trace_" + name] = np.asarray(values)


def _require(condition, message):
    if not condition:
        raise CannotContinue(message)


def _restore_watch(watch, info, arrays, done, blocks, divisor, sites):
    history = info["data"]
    _require(not watch.screen and info["trace"] == (watch.trace is not None)
             and all(history[k] == v for k, v in watch.data.items() if k not in ("burn", "blocks"))
             and len(history["blocks"]) == blocks
             and (history["burn"][-1]["sweeps"] if history["burn"] else 0) == done,
             "incompatible spin diagnostics")
    current = {}
    if watch.report.exists():
        current = json.loads(watch.report.read_text())
        _require(isinstance(current, dict) and current.get("run_id") == history["run_id"],
                 "diagnostic report belongs to another run")
    if watch.trace is not None and watch.trace.exists():
        expected = current.get("pending_trace_sha256") or current.get("trace", {}).get("sha256")
        with watch.trace.open("rb") as f:
            _require(expected == hashlib.file_digest(f, "sha256").hexdigest(), "unrecognized or damaged spin trace")
        history["pending_trace_sha256"] = expected
    watch.data, watch.warned = history, set(info["warned"])
    watch.durations = info["durations"]
    watch.previous = [set(map(tuple, flags)) for flags in info["previous"]]
    if not blocks:
        return
    watch.latest = np.concatenate(arrays["e_b"], axis=1).real / divisor
    if watch.trace is not None:
        watch.trace_blocks, watch.trace_divisor = arrays["e_b"], float(divisor)
        chain, step, x, lp = (arrays["trace_" + k] for k in ("chains", "steps", "x", "lp"))
        n = 2 * blocks
        width = watch.latest.shape[1] // blocks
        _require(chain.shape == step.shape == lp.shape == (n,) and x.shape == (n, sites)
                 and np.isin(x, (-1, 1)).all() and np.isfinite(lp).all()
                 and ((chain >= 0) & (chain < watch.nc)).all()
                 and np.array_equal(step // width, np.arange(n) // 2), "invalid spin trace witnesses")
        watch.witnesses = list(zip(chain, step, x, lp))


def restore(s, arrays, vs, path, seed, guide_sweeps, hybrid, watch, divisor, block, ladder):
    from .guided import GuidedBurn, GuidedProduction, PHYSICAL_REFRESH
    done, blocks = s["done"], s["b"]
    active = hybrid and blocks > 0
    _require(("guide" in s) == (path is not None) and ("production" in s) == active
             and ("watch" in s) == (watch is not None), "incompatible spin checkpoint")
    if watch is not None:
        _restore_watch(watch, s["watch"], arrays, done, blocks, divisor, vs.sampler_state.σ.shape[1])
    if path is None:
        return None, None
    burn = GuidedBurn(vs, path, seed)
    g = s["guide"]
    w = g["report"]
    _require(burn.report["guide_sha256"] == w["guide_sha256"] and burn.engine.sha256 == g["engine"],
             "guide or compiled engine has changed")
    _require(w["sweeps"] == min(done, guide_sweeps) and w["ordinary_extra"] == max(0, done - guide_sweeps),
             "inconsistent guided burn count")
    if burn.r > 1:
        _require(np.array_equal(burn.ladder, ladder)
                 and np.array_equal(burn.beta.argmax(axis=1), vs.sampler_state.beta_0_index),
                 "inconsistent temperature ladder or physical replica")
    burn.rng.bit_generator.state, burn.probes.bit_generator.state = g["rng"], g["probes"]
    burn.report = w
    burn.moved, burn.changes = arrays["burn_moves"], arrays["burn_changes"]
    prod = GuidedProduction(burn) if active else None
    # Use the exact old acceptance weights, even when recomputing differs in the last digit.
    if active or done <= guide_sweeps:
        target = prod if active else burn
        old = np.asarray(vs.sampler_state.log_prob).reshape(-1)
        _require(np.max(np.abs(target.lp - old)) <= 1e-8, "guided log probabilities changed")
        target.lp = old.copy()
    if active:
        prod.report = p = s["production"]
        prod.moved, prod.changes = arrays["pt_moves"], arrays["pt_changes"]
        prod.refresh_moves, prod.refresh_changes = arrays["refresh_moves"], arrays["refresh_changes"]
        prod.state = restore_tree(prod.state, arrays["physical"])
        nc = vs.sampler.n_chains
        idx = np.arange(nc) * prod.r + prod.beta.argmax(axis=1)
        _require(p["sweeps"] == blocks * block and p["checked_draws"] == nc * blocks * block
                 and p["physical_refresh"]["sweeps"] == PHYSICAL_REFRESH * blocks * block
                 and p["physical_attempts"] == int(prod.state.n_steps_proc) == nc * blocks * block * prod.n
                 and p["physical_exchanges"] == int(np.asarray(prod.state.n_accepted_proc).sum())
                 and np.array_equal(prod.x[idx], prod.state.σ) and np.array_equal(prod.lp[idx], prod.state.log_prob),
                 "inconsistent physical sampler checkpoint")
    return burn, prod
