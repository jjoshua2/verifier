"""Rows per log psi call of the independent local-energy check (score.generic_local_energy).

The check used to ask for 64 configurations per call. That is far below what a machine can take, and on hydrogen in
a Gaussian basis one sample has up to two million rows. RowBatch starts at 64 and doubles up to 1,024 while

- enough rows are left for it to pay (16 batches of the present size);
- log psi of the first 64 rows does not depend on the batch size (else: back to 64, and the check starts again);
- the memory allows it. On a CPU a doubled batch may need as much again as the whole process has used, and that has
  to fit into half of the free memory. On a GPU an allocation that fails halves the batch.

No decision reads a clock, so a repeated or continued run makes the same calls on the same machine. Only the number of
rows per call changes. The rows, matrix elements and sums are the caller's."""

from __future__ import annotations

import pathlib

import numpy as np

START, TOP, TOL = 64, 1024, 1e-8


def _cgroups(root):
    """Folder and the file names of the limit, the use and the reclaimable cache of every memory cgroup this process is
    in, from its own up to the top. Version 2 is one tree; version 1 has a tree for memory alone."""
    top = root / "sys/fs/cgroup"
    v1 = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
    v2 = ("memory.max", "memory.current", "inactive_file")
    found = [(top, v2), (top / "memory", v1)]
    try:
        lines = (root / "proc/self/cgroup").read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        number, names, path = (line.split(":", 2) + ["", ""])[:3]
        base, files = (top, v2) if number == "0" and not names else (top / "memory", v1)
        if (number == "0" and not names) or "memory" in names.split(","):
            parts = [q for q in path.split("/") if q and q != ".."]
            found += [(base.joinpath(*parts[:k]), files) for k in range(1, len(parts) + 1)]
    return found


def free_memory(root="/") -> int | None:
    """Bytes this process can still take: MemAvailable, or less inside a cgroup with a limit, its own or one above it.
    File cache that the kernel drops on demand counts as free there too. None if unknown."""
    root = pathlib.Path(root)
    try:
        lines = (root / "proc/meminfo").read_text().splitlines()
        free = next(int(q.split()[1]) * 1024 for q in lines if q.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    for folder, (limit, used, cache) in _cgroups(root):
        try:
            cap, use = int((folder / limit).read_text()), int((folder / used).read_text())
        except (OSError, ValueError):            # no such file, or "max"
            continue
        try:
            stat = dict(q.split() for q in (folder / "memory.stat").read_text().splitlines())
            use -= int(stat.get(cache, 0))
        except (OSError, ValueError):
            pass
        free = min(free, max(0, cap - use))
    return free


class FittingRows:
    """A compiled function of rows, x -> one value per row, for the checks after a measurement. They ask for up to 4096
    rows at once, which takes 15 GB for 229 electrons in 3D, and running out there ends a run that has all its samples.
    On a CPU a batch whose scratch space by XLA's own count is over half of the free memory goes in halves, or smaller.
    A batch that fits is one call, as before. If a CPU allocation fails despite the estimate, retry the
    same rows in order and remember the smaller limit for the rest of these checks. Never retry a
    single row, change the sampler or suppress other errors. A process killed by the OS cannot recover."""

    def __init__(self, f, share: float = 0.5):
        self.f, self.share, self.rows, self._need = f, share, None, {}
        self._limit = None
        self._largest = self._splits = self._retries = 0

    def report(self):
        if self._splits:
            return dict(largest_request=self._largest, splits=self._splits,
                        allocation_retries=self._retries, retry_limit=self._limit)
        return None

    def _ready(self, x):
        # A failed asynchronous output must leave scope before we try either half.
        result = self.f(x)
        if hasattr(result, "block_until_ready"):
            result.block_until_ready()
        return result

    def __getattr__(self, name):                 # lower, and whatever else a jitted function has
        return getattr(self.__dict__["f"], name)

    def need(self, x) -> int | None:
        import jax
        key = (x.shape, str(x.dtype))
        if key not in self._need:
            try:
                m = self.f.lower(jax.ShapeDtypeStruct(x.shape, x.dtype)).compile().memory_analysis()
                self._need[key] = m.temp_size_in_bytes + m.output_size_in_bytes
            except (AttributeError, NotImplementedError, TypeError):
                self._need[key] = None
        return self._need[key]

    def __call__(self, x):
        import jax
        if isinstance(x, jax.core.Tracer) or getattr(x, "ndim", 0) < 2 or len(x) < 2 or jax.default_backend() != "cpu":
            return self.f(x)
        self._largest = max(self._largest, len(x))
        half = (len(x) + 1) // 2
        if self._limit is None or len(x) <= self._limit:
            try:
                need = self.need(x)
                free = free_memory() if need is not None else None
                if free is None or need <= self.share * free:
                    return self._ready(x)
            except (MemoryError, RuntimeError) as exc:
                detail = str(exc).lower()
                if not (isinstance(exc, MemoryError) or "out of memory" in detail or
                        ("resource_exhausted" in detail and "allocat" in detail)):
                    raise
                self._retries += 1
                self._limit = half
        # Recurse outside the exception handler to release the failed computation.
        self._splits += 1
        self.rows = half if self.rows is None else min(self.rows, half)
        return np.concatenate([np.asarray(self(x[:half])), np.asarray(self(x[half:]))])


def _peak() -> int | None:
    """The most memory this process has used so far."""
    try:
        lines = pathlib.Path("/proc/self/status").read_text().splitlines()
        return next(int(q.split()[1]) * 1024 for q in lines if q.startswith("VmHWM"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def _out_of_memory(exc) -> bool:
    return "RESOURCE_EXHAUSTED" in str(exc) or "out of memory" in str(exc).lower()


class RowBatch:
    """Keep one per run: the size found in the first block serves the later ones. `cap` is the user's --chunk-size."""

    def __init__(self, cap: int | None = None):
        self.top = min(TOP, int(cap)) if cap else TOP
        if self.top < 1:
            raise ValueError("expected a positive batch")
        self.rows, self.growing, self.reason = min(START, self.top), True, None

    def report(self) -> dict:
        return {"rows_per_call": self.rows, "stopped_growing": self.reason or "too few rows for a larger batch"}

    def state(self) -> list:
        """What a checkpoint keeps, for `restore`."""
        return [self.rows, self.growing, self.reason]

    def restore(self, state):
        self.rows, self.growing, self.reason = state

    def _stop(self, reason):
        self.growing, self.reason = False, reason

    def _call(self, f, rows, size):
        """f on `rows`, filled up to a power of two times 64 (at most `size`), so that few shapes are compiled."""
        n, m = min(size, START), len(rows)
        while n < m:
            n = min(2 * n, size)
        part = rows if n == m else np.concatenate([rows, np.repeat(rows[:1], n - m, axis=0)])
        return np.asarray(f(part))[:m]

    def _may_double(self, on_cpu) -> bool:
        if 2 * self.rows > self.top:
            self._stop("largest batch")
        elif on_cpu:
            peak, free = _peak(), free_memory()
            if peak is None or free is None:
                self._stop("free memory unknown")
            elif 2 * peak > free:
                self._stop("memory")
        return self.growing

    def _same_when_doubled(self, f, rows) -> bool:
        """The first 64 rows alone and at the head of a doubled batch."""
        head = rows[:min(START, self.rows)]
        a, b = self._call(f, head, len(head)), self._call(f, rows[:2 * self.rows], 2 * self.rows)[:len(head)]
        with np.errstate(invalid="ignore"):      # -inf - (-inf)
            return bool(np.all((a == b) | (np.abs(np.exp(b - a) - 1) <= TOL) | (np.isnan(a) & np.isnan(b))))

    def map(self, f, rows, *, on_cpu=True) -> np.ndarray:
        """f(rows), a vector, in batches."""
        out, k = [], 0
        while k < len(rows):
            try:
                if self.growing and len(rows) - k >= 16 * self.rows and self._may_double(on_cpu):
                    if not self._same_when_doubled(f, rows):
                        self.rows = min(START, self.top)
                        self._stop("log psi depends on the batch size")
                        return self.map(f, rows, on_cpu=on_cpu)
                    self.rows *= 2
                y = self._call(f, rows[k:k + self.rows], self.rows)
            except Exception as exc:             # XlaRuntimeError has no stable import path
                if not _out_of_memory(exc) or self.rows == 1:
                    raise
                if self.growing:                 # the trial of a doubled batch, or the first batch of its size
                    self._stop("memory")
                else:
                    self.rows //= 2
                continue
            out.append(y)
            k += len(y)
        return np.concatenate(out) if out else np.zeros(0)
