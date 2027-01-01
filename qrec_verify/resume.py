"""Save a sampled score, on a lattice or of electrons in open space, while it runs and continue it after a stop. On by default for op_verify.py score --out
and run_pair.py: the same command, given again after a stop, continues. `--plain` turns it off.

One file, replaced atomically after every burn-in chunk and every block that is followed by another one. It holds
the sampler state, the scorer's own random generators, every per-chain series and the results of the checks so far.
A continued run draws the same chains, checks the same positions and reports the same energies as an unbroken one,
provided the state returns the same log psi for the same configuration after a restart. A state that updates its
numbers along a chain may differ in the last digits. The chains can then part, which is still a valid run. The
repeat check goes on comparing with the amplitudes from before the stop, so a state that came back different fails.

The file is bound to one measurement by `identity`: the provenance (hashes of the verifier, instance, state,
parameters and kernel, dependency versions), the seed, the sampler, the budget, the time limit, the chunk sizes and
the machine (`runtime`). Anything else is refused, and a run can be continued but never extended. A state may also
read files the provenance does not know. So a continued run first evaluates every chain's configuration again and
refuses a state that gives another amplitude, before it draws a sample. Time spent before a stop counts towards the
limit, up to the last save. Plain arrays and JSON only: reading a checkpoint runs no code from it."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from . import instance as I

FORMAT = 2
MODELS = I.SPIN_MODELS | I.BOSON_MODELS | {"Hubbard", "tJ"}       # sampled by score.collect_adaptive and tested to continue exactly
AMPLITUDE_TOL = 1e-8          # as score.REPEAT_CHECK
ENERGY_TOL = 1e-6           # the same for local energies, whose rounding grows near a node
SAVE_SHARE = 20               # Walkers: a save waits until the run has gone on 20 times as long as the last one took
CANNOT_CONTINUE = 4           # exit code of a score that refused a checkpoint, before any new sample


def keeps(inst: dict) -> bool:
    """Is the progress of a sampled score of this instance saved? In continuous space: electron gas, atoms, molecules, hydrogen, quantum dots."""
    from . import external as EX
    if EX.continuous(inst):
        return inst["model"] not in I.SOLID_MODELS
    return inst["model"] in MODELS


def keeps_plain(inst: dict) -> bool:
    """Does --plain still keep progress for this instance?"""
    from . import heg_resume
    return inst["model"] in heg_resume.MODELS or inst["model"] in I.SPIN_MODELS


class CannotContinue(ValueError):
    """The file on disk is not this measurement's, is damaged, or is in use. Nothing was sampled or overwritten."""


def lock(path: Path):
    """An open file whose lock ends with the processes that hold it, or None where locks are not supported."""
    try:
        import fcntl
    except ImportError:
        return None
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise CannotContinue(f"{path.parent} is in use by a running measurement") from None
    except OSError:
        f.close()
        return None
    return f


def runtime(devices: bool = True) -> dict:
    """What can change the last digits of an amplitude, or the order of a sum, with the same code and versions.
    Listing the devices starts JAX, which reserves GPU memory: leave them out in a process that only plans."""
    cpu = platform.processor()
    try:
        cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                   if x.startswith("model name"))
    except (OSError, StopIteration):
        pass
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    env = {k: v for k, v in os.environ.items()
           if k in ("XLA_FLAGS", "NPROC") or k.startswith("JAX_") or k.endswith("_NUM_THREADS")}
    out = dict(machine=platform.machine(), cpu=cpu, cores=cores, env=env)
    if devices:
        import jax
        out["devices"] = [f"{d.platform} {d.device_kind}" for d in jax.devices()]
    return out


def beside(out) -> Path:
    """Where the progress of the scorecard `out` is kept."""
    out = Path(out)
    return out.with_name(out.name + ".progress.npz")


def clear(out) -> None:
    for end in ("", ".tmp", ".lock"):
        with contextlib.suppress(OSError):
            Path(f"{beside(out)}{end}").unlink(missing_ok=True)


def differences(old: dict, new: dict, prefix: str = "") -> list[str]:
    """The names of the entries that differ, down to the single setting."""
    out = []
    for k in sorted({*old, *new}):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += differences(a, b, f"{prefix}{k}.")
        elif a != b:
            out.append(prefix + k)
    return out


def _leaves(state):
    """The sampler state's arrays, typed random keys as their raw data."""
    import jax
    flat, tree = jax.tree_util.tree_flatten(state)
    typed = [isinstance(a, jax.Array) and jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key) for a in flat]
    return [np.asarray(jax.random.key_data(a) if t else a) for a, t in zip(flat, typed)], typed, flat, tree


def restore_tree(template, saved):
    """Rebuild only the verifier's own structure, preserving typed JAX keys."""
    import jax
    import jax.numpy as jnp
    now, typed, flat, tree = _leaves(template)
    if [(a.shape, a.dtype) for a in now] != [(a.shape, a.dtype) for a in saved]:
        raise CannotContinue("the sampler state has another layout")
    return jax.tree_util.tree_unflatten(tree, [
        jax.random.wrap_key_data(jnp.asarray(a), impl=jax.random.key_impl(old)) if t else jnp.asarray(a)
        for a, t, old in zip(saved, typed, flat)])


def _digest(header, data):
    """Detect incomplete or mixed archives, including missing members with intact zip CRCs.
    This is an integrity check for local progress, not a signature or a defense against forgery."""
    h = hashlib.sha256(header.encode())
    for name, a in sorted(data.items()):
        h.update(json.dumps([name, a.dtype.str, a.shape]).encode())
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


class Checkpoint:
    def __init__(self, out, identity: dict):
        self.out, self.path = out, beside(out)
        self.identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
        self.resumed_at: list[dict] = []
        self.failed = None
        self._lock = None

    def _read(self):
        try:
            with np.load(self.path, allow_pickle=False) as z:
                header = z["head"].item()
                head = json.loads(header)
                data = {k: z[k] for k in z.files if k not in ("head", "sha256")}
                if len(data) + 2 != len(z.files) or z["sha256"].item() != _digest(header, data):
                    raise ValueError("checkpoint checksum mismatch")
                if not isinstance(head, dict) or not isinstance(head.get("identity"), dict):
                    raise ValueError("invalid checkpoint header")
        except Exception as exc:  # noqa: BLE001
            raise CannotContinue(f"{self.path} is damaged ({type(exc).__name__}: {exc})") from exc
        if head.get("format") != FORMAT or head["identity"] != self.identity:
            keys = differences(head.get("identity", {}), self.identity)
            raise CannotContinue(f"{self.path} belongs to another measurement "
                                 f"(different: {', '.join(keys) or 'format'})")
        return head, data

    def check(self) -> None:
        """Take the lock and refuse a foreign or damaged file before anything is loaded or sampled. No file is fine."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = lock(self.path.with_name(self.path.name + ".lock"))
        if self.path.exists():
            self._read()

    def finish(self) -> None:
        """The scorecard is written: there is nothing left to continue."""
        clear(self.out)
        if self._lock is not None:
            self._lock.close()

    def save(self, vs, scalars: dict, arrays: dict, rngs: dict) -> None:
        """scalars: JSON values; arrays: name -> array, list of arrays or None; rngs: name -> numpy Generator.
        A full or read-only disk costs the possibility to continue, never the measurement."""
        if self.failed is not None:
            return
        data, lists = {}, {}
        for name, value in arrays.items():
            if isinstance(value, list):
                lists[name] = len(value)
                data.update({f"a.{name}.{i}": np.asarray(v) for i, v in enumerate(value)})
            elif value is not None:
                data[f"a.{name}"] = np.asarray(value)
        leaves = _leaves(vs.sampler_state)[0]
        data.update({f"s.{i}": v for i, v in enumerate(leaves)})
        head = dict(format=FORMAT, identity=self.identity, scalars=scalars, lists=lists, leaves=len(leaves),
                    resumed_at=self.resumed_at, rngs={k: g.bit_generator.state for k, g in rngs.items()})
        try:
            self._write(head, data)
        except OSError as exc:
            self.failed = str(exc)

    def _write(self, head, data):
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as f:
            header = json.dumps(head, default=lambda x: x.item())
            np.savez(f, head=header, sha256=_digest(header, data), **data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def load(self, vs, rngs: dict, validate=None, *, validate_history=None):
        """Restore and check all sampler state before recording a restart or making another draw."""
        if not self.path.exists():
            return None
        head, data = self._read()
        try:
            s, arrays = self._restore(vs, rngs, head, data)
            if validate is not None:
                validate(s, arrays)
            if validate_history is not None:
                validate_history(head["resumed_at"], s)
            self.resumed_at = [*head["resumed_at"], dict(burn=s["done"], blocks=s["b"])]
        except CannotContinue:
            raise
        except (KeyError, IndexError, TypeError, ValueError, OverflowError, OSError) as exc:
            raise CannotContinue(f"{self.path}: invalid saved state ({exc})") from exc
        self._write(dict(head, resumed_at=self.resumed_at), data)
        return s, arrays

    def _restore(self, vs, rngs, head, data):
        saved = [data[f"s.{i}"] for i in range(head["leaves"])]
        vs.sampler_state = restore_tree(vs.sampler_state, saved)
        vs.reset()                                   # drop samples cached before the state was replaced
        self._same_amplitudes(vs)
        for name, g in rngs.items():
            g.bit_generator.state = head["rngs"][name]
        arrays = {k[2:]: v for k, v in data.items() if k.startswith("a.")}
        for name, n in head["lists"].items():
            arrays[name] = [arrays.pop(f"{name}.{i}") for i in range(n)]
        return head["scalars"], arrays

    def _same_amplitudes(self, vs) -> None:
        """The probabilities saved with the chains (every replica) against the state loaded now."""
        state = vs.sampler_state
        lp = np.asarray(vs.log_value(state.σ)).real.reshape(-1)
        old = np.asarray(state.log_prob).reshape(-1) / float(vs.sampler.machine_pow)
        with np.errstate(invalid="ignore"):
            d = np.where(lp == old, 0.0, np.abs(lp - old)) / np.maximum(1.0, np.abs(old))
        if not np.all(d <= AMPLITUDE_TOL):
            raise CannotContinue(f"{self.path}: the state gives other amplitudes than before the stop, "
                                 f"largest relative difference {np.nanmax(d):.2e}")


class Position(NamedTuple):
    """The chains of molecule.collect in the form of a sampler state."""
    σ: object
    log_prob: object
    key: object


class Walkers:
    """The checkpoint of molecule.collect: positions, log|psi| and the random key take the place of NetKet's sampler state."""

    def __init__(self, checkpoint: Checkpoint, log_value, n_chains: int, block: int, n_burn: int, quarters: int, energies=None, kept=None, last: int | None = None):
        self.checkpoint, self.shape, self.n_burn, self.quarters = checkpoint, (n_chains, block), n_burn, quarters
        self.energies = energies              # positions -> local energies, to ask the last ones again
        self.kept = kept                      # blocks done -> configurations of a chain in `positions`; None: `comp` holds them
        self.last = last                      # the most blocks with which a run goes on, and so saves
        self.log_value = lambda x: np.asarray(log_value(x))
        self.sampler = SimpleNamespace(machine_pow=1.0)
        self.sampler_state, self.due, self.told = None, 0.0, False

    def reset(self):
        pass

    def load(self, x, la, key):
        self.sampler_state = Position(x, la, key)
        saved = self.checkpoint.load(self, {}, self._validate)
        return None if saved is None else (tuple(self.sampler_state), *saved)

    def _validate(self, old, arr):
        b, done, n = old["b"], old["done"], self.shape[0]
        if (not 0 < done <= self.n_burn or b < 0 or (b and done != self.n_burn) or not np.isfinite(old["wall"]) or old["wall"] < 0
                or not np.isfinite(old["step"]) or old["step"] <= 0
                or any(len(arr[k]) != b or any(a.shape != self.shape for a in arr[k]) for k in ("e_b", "tl_b", "tg_b", "l_b"))
                or len(arr["m_b"]) != b * self.quarters or any(a.shape != (n,) for a in arr["m_b"])):
            raise CannotContinue("inconsistent burn or production history")
        x = np.asarray(self.sampler_state.σ)
        where, kept = [arr["prev"], *arr["comp"]], arr.get("positions")
        if self.kept is None:
            shapes = kept is None and [a.shape for a in arr["comp"]] == [(n, self.quarters, x.shape[1])] * b
        else:
            shapes = kept is not None and kept.shape == (n, self.kept(b), x.shape[1]) and not arr["comp"]
            where += [kept] if shapes else []
        if (not shapes or arr["prev"].shape != x.shape or (self.last is not None and b > self.last)
                or not all(np.isfinite(a).all() for a in (x, *where, *(a for k in ("e_b", "tl_b", "tg_b", "l_b", "m_b") for a in arr[k])))):
            raise CannotContinue("saved positions or energies with another shape, or not finite")
        if b and self.energies is not None:
            self._same_energies(x, arr)

    def _same_energies(self, x, arr):
        """The last recorded local energies again. log|psi| alone would not see a state whose phase has changed since the stop."""
        k = min(len(x), 16)
        if not np.array_equal(x, arr["prev"]):
            raise CannotContinue("the chains do not stand at the last sample")
        now, old = np.asarray(self.energies(x[:k])), arr["e_b"][-1][:k, -1]
        size = np.maximum(1.0, np.maximum(np.abs(old), np.abs(arr["tl_b"][-1][:k, -1])))
        d = np.abs(now - old) / size
        if not np.all(d <= ENERGY_TOL):
            raise CannotContinue(f"the state gives other local energies than before the stop, largest relative difference {np.nanmax(d):.2e}")

    def save(self, x, la, key, scalars: dict, arrays: dict, log, tag: str) -> None:
        start = time.perf_counter()
        if start < self.due:
            return
        self.sampler_state = Position(x, la, key)
        self.checkpoint.save(self, scalars, arrays, {})
        end = time.perf_counter()
        self.due = end + SAVE_SHARE * (end - start)
        if self.checkpoint.failed is not None and not self.told:
            self.told = True
            log(f"[{tag}] progress can no longer be saved ({self.checkpoint.failed}), the run goes on without")
