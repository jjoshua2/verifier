"""Save an electron-gas (HEG2D, HEG3D) score while it runs and continue it after a stop.

The same design as the lattice progress (resume.py) and the open-space progress of pull request #45: one file beside
the scorecard, `<out>.progress.npz`, replaced atomically, bound to one measurement by its identity (hashes of the
verifier, instance, state and parameter files, the seed, the sampler and the other options, the machine). The same
command, given again after a stop, continues. Unlike lattice runs, `--plain` electron-gas runs also save and continue.

Unlike the lattice, an electron-gas score is saved at most once an hour of wall time, and also at the end of burn-in
and after its last block, so a stop during the closing checks does not repeat the sampling. The file holds the
random key, the walker positions and their log|psi|, the step and the burn-in count, the refresh counts, every
completed block (local energies, both kinetic estimators, log|psi|, mobility), the compression positions, the repeat
check and its generator, and the accumulated kernel checks and band probe. A continued run draws the same chains
and reports the same numbers as an unbroken one with the same seed.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from .resume import ENERGY_TOL, CannotContinue, Checkpoint

SAVE_EVERY_S = float(os.environ.get("QMBL_HEG_SAVE_EVERY_S", 3600.0))   # at most one save an hour, besides burn-in end and last block
MODELS = {"HEG2D", "HEG3D"}


class Position(NamedTuple):
    """The walkers of continuum.collect in the form of a sampler state."""
    σ: object
    log_prob: object
    key: object


class GasCheckpoint:
    """The checkpoint of continuum.collect."""

    def __init__(self, checkpoint: Checkpoint, logabs, route: str, n_chains: int, block: int, quarters: int,
                 n_cols: int, width: int, min_samples: int, burn_moves, *, refresh=False,
                 band_probe=None, check=None, energies=None, chunk=16):
        self.checkpoint, self.route = checkpoint, route
        self.log_value = logabs
        self.sampler = SimpleNamespace(machine_pow=1.0)
        self.sampler_state = None
        self.shape = dict(n_chains=n_chains, block=block, quarters=quarters, n_cols=n_cols, width=width)
        self.max_blocks = (min_samples + n_chains * block - 1) // (n_chains * block)
        self.burn_moves = burn_moves
        self.refresh, self.probe, self.check = refresh, band_probe, check
        self.energies, self.chunk = energies, chunk
        self.last_save = None
        self.told = False
        self.saves, self.save_seconds = 0, 0.0

    def reset(self):
        pass

    def load(self, x, la, key):
        """Load only the original route. Never silently overwrite progress with a fresh run."""
        if not self.checkpoint.path.exists():
            return None
        self.sampler_state = Position(np.asarray(x), np.asarray(la), key)
        repeat = np.random.default_rng(0)
        saved = self.checkpoint.load(self, {"repeat": repeat}, self._validate, validate_history=self._history)
        if saved is None:
            return None
        old, arr = saved
        x, la, key = self.sampler_state
        self.last_save = time.perf_counter()
        return (x, la, key), old, arr, repeat

    @staticmethod
    def _history(stops, current):
        if not isinstance(stops, list):
            raise CannotContinue("invalid gas restart history")
        last = (0, 0)
        for row in stops:
            if not isinstance(row, dict):
                raise CannotContinue("invalid gas restart history")
            d, b = row.get("burn"), row.get("blocks")
            if (type(d) is not int or type(b) is not int or d <= 0 or d % 50 or b < 0
                    or d > current["done"] or b > current["b"] or (b and d != current["done"])
                    or (d, b) < last):
                raise CannotContinue("invalid gas restart history")
            last = d, b

    def _extra(self, old, arr, nc, b):
        if old.get("kernel_problem") is not None and not isinstance(old["kernel_problem"], str):
            raise CannotContinue("invalid kernel fallback reason")
        if self.probe is not None:
            reason, count, origin = old["band_reason"], old["band_count"], old["band_origin"]
            length = self.shape["block"]
            if (type(count) is not int or not 0 <= count <= b * length or count % length
                    or (reason is None and count != b * length)
                    or (reason is not None and (not isinstance(reason, str) or not reason))):
                raise CannotContinue("invalid gas probe history")
            # Earlier writers could disable a probe on its first feature
            # evaluation after allocating totals but before counting draws.
            if count or (reason is not None and b and "band_total" in arr):
                total = arr["band_total"]
                if (type(origin) not in (int, float) or not np.isfinite(origin)
                        or np.shape(total) != (nc, 1 + 3 * len(self.probe.names)) or not np.isfinite(total).all()):
                    raise CannotContinue("invalid gas probe totals")
            elif origin is not None or "band_total" in arr:
                raise CannotContinue("unexpected gas probe totals")
        if self.check is not None:
            worst, rows, spared = old["check_worst"], old["check_rows"], old["check_spared"]
            if (not all(isinstance(t, dict) for t in (worst, rows, spared)) or old["check_problem"] is not None
                    or rows.keys() != self.check.rows.keys() or worst.keys() != rows.keys()
                    or not all(type(n) is int and n >= self.check.rows[k] for k, n in rows.items())
                    or not all(type(n) is int and 0 <= n <= rows[k] for k, n in spared.items())
                    or not all(type(v) in (int, float) and 0 <= v < np.inf for v in worst.values())):
                raise CannotContinue("invalid gas kernel check history")

    def _replay(self, arr):
        # A changed complex phase need not change log|psi|. Replay the same route,
        # no RNG or probe updates. Never exceed the user's local-energy chunk.
        x = np.asarray(self.sampler_state.σ)[:min(16, self.chunk)]
        for name, value in zip(("e_b", "tl_b", "tg_b"), self.energies(x), strict=True):
            saved = arr[name][-1][:len(x), -1]
            value = np.asarray(value)
            scale = np.maximum(1., np.maximum(np.abs(saved), np.abs(arr["tl_b"][-1][:len(x), -1])))
            if value.shape != saved.shape or not np.all(np.abs(value - saved) <= ENERGY_TOL * scale):
                raise CannotContinue(f"changed gas local energies or kinetic estimates ({name})")

    def _validate(self, old, arr):
        from .score import REPEAT_CHECK
        if not isinstance(old, dict) or old.get("route") != self.route:
            raise CannotContinue("cannot resume this electron-gas evaluation on a different route")
        s = self.shape
        b, done, nc = old.get("b"), old.get("done"), s["n_chains"]
        if not all(type(old[k]) is int for k in ("completed", "refresh_attempted", "refresh_accepted", "rep_n")):
            raise CannotContinue("invalid gas counters")
        if not all(type(old[k]) in (float, int) and np.isfinite(old[k]) for k in ("step", "wall", "rep_worst")):
            raise CannotContinue("invalid gas metrics")
        ok = (type(b) is int and type(done) is int and 0 <= b <= self.max_blocks and done > 0 and done % 50 == 0
              and old.get("completed") == b * nc * s["block"] and (not b or old.get("burned") is True)
              and all(np.isfinite(old.get(k, np.nan)) for k in ("wall", "step")) and old["wall"] >= 0 and old["step"] > 0
              and type(old.get("burned")) is bool and (not old["burned"] or done >= self.burn_moves(old["step"])))
        if ok:
            attempted = nc * max(0, done // 50 - 1) if self.refresh else 0
            ok = (old["refresh_attempted"] == attempted and 0 <= old["refresh_accepted"] <= attempted
                  and all(isinstance(arr[k], list) for k in ("e_b", "tl_b", "tg_b", "l_b", "m_b")))
        if ok:
            ok = all(len(arr.get(k, [])) == b and all(np.asarray(a).shape == (nc, s["block"]) for a in arr[k])
                     for k in ("e_b", "tl_b", "tg_b", "l_b"))
            ok = ok and len(arr.get("m_b", [])) == b * s["quarters"] and all(np.shape(a) == (nc,) for a in arr["m_b"])
            comp = np.asarray(arr.get("comp"))
            ok = ok and comp.ndim == 3 and comp.shape[0] == nc and comp.shape[1] == s["n_cols"] and comp.shape[2] == s["width"]
            ok = ok and np.shape(arr.get("prev")) == (nc, s["width"])
            count = min(nc * s["block"], REPEAT_CHECK["n_block"])
            kept = min(b * count, REPEAT_CHECK["keep"])
            expected = sum(count + min(i * count, REPEAT_CHECK["keep"]) for i in range(b))
            ok = (ok and np.shape(arr.get("rep_x")) == (kept, s["width"]) and np.shape(arr.get("rep_l")) == (kept,)
                  and old.get("rep_n") == expected and 0 <= old["rep_worst"] <= REPEAT_CHECK["tol"]
                  and (not old["burned"] or np.array_equal(arr["prev"], self.sampler_state.σ))
                  and all(np.all((v >= 0) & (v <= 1)) for v in arr["m_b"])
                  and all(np.isfinite(arr[k]).all() for k in ("rep_x", "rep_l", "prev", "comp", "e_b", "tl_b",
                                                                "tg_b", "l_b", "m_b")))
        if not ok:
            raise CannotContinue("inconsistent burn or production history")
        self._extra(old, arr, nc, b)
        if b and self.energies is not None:
            self._replay(arr)

    def due(self, force: bool) -> bool:
        now = time.perf_counter()
        return force or self.last_save is None or now - self.last_save >= SAVE_EVERY_S

    def save(self, x, la, key, scalars: dict, arrays: dict, repeat_rng, log, force: bool = False) -> None:
        if not self.due(force):
            return
        start = time.perf_counter()
        self.sampler_state = Position(np.asarray(x), np.asarray(la), key)
        self.checkpoint.save(self, dict(scalars, route=self.route), arrays, {"repeat": repeat_rng})
        self.last_save = time.perf_counter()
        self.saves += 1
        self.save_seconds += self.last_save - start
        if self.checkpoint.failed is not None and not self.told:
            self.told = True
            log(f"[heg] progress can no longer be saved ({self.checkpoint.failed}), the run goes on without")


def route_of(kernel) -> str:
    return "ordinary" if kernel is None else f"kernel {kernel.name}"
