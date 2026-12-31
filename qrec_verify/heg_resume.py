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

from .resume import CannotContinue, Checkpoint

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
                 n_cols: int, width: int, min_samples: int, burn_moves):
        self.checkpoint, self.route = checkpoint, route
        self.log_value = logabs
        self.sampler = SimpleNamespace(machine_pow=1.0)
        self.sampler_state = None
        self.shape = dict(n_chains=n_chains, block=block, quarters=quarters, n_cols=n_cols, width=width)
        self.max_blocks = (min_samples + n_chains * block - 1) // (n_chains * block)
        self.burn_moves = burn_moves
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
        saved = self.checkpoint.load(self, {"repeat": repeat}, self._validate)
        if saved is None:
            return None
        old, arr = saved
        x, la, key = self.sampler_state
        self.last_save = time.perf_counter()
        return (x, la, key), old, arr, repeat

    def _validate(self, old, arr):
        from .score import REPEAT_CHECK
        if old.get("route") != self.route:
            raise CannotContinue("cannot resume this electron-gas evaluation on a different route")
        s = self.shape
        b, done, nc = old.get("b"), old.get("done"), s["n_chains"]
        ok = (type(b) is int and type(done) is int and 0 <= b <= self.max_blocks and done >= 0 and done % 50 == 0
              and old.get("completed") == b * nc * s["block"] and (not b or old.get("burned") is True)
              and all(np.isfinite(old.get(k, np.nan)) for k in ("wall", "step")) and old["wall"] >= 0 and old["step"] > 0
              and type(old.get("burned")) is bool and (not old["burned"] or done >= self.burn_moves(old["step"])))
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
                  and (not b or np.array_equal(arr["prev"], self.sampler_state.σ))
                  and all(np.isfinite(arr[k]).all() for k in ("rep_x", "rep_l", "prev", "comp", "e_b", "tl_b",
                                                                "tg_b", "l_b", "m_b")))
        if not ok:
            raise CannotContinue("inconsistent burn or production history")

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
