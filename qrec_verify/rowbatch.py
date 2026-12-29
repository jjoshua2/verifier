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


def free_memory(root="/") -> int | None:
    """Bytes this process can still take: MemAvailable, or less inside a cgroup with a limit. None if unknown."""
    root = pathlib.Path(root)
    try:
        lines = (root / "proc/meminfo").read_text().splitlines()
        free = next(int(q.split()[1]) * 1024 for q in lines if q.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    for limit, used in (("memory.max", "memory.current"),
                        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            cap = int((root / "sys/fs/cgroup" / limit).read_text())
            free = min(free, max(0, cap - int((root / "sys/fs/cgroup" / used).read_text())))
        except (OSError, ValueError):            # no such file, or "max"
            pass
    return free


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
