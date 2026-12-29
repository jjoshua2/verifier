"""Rows per log psi call of the independent local-energy check (score.generic_local_energy).

The check used to ask for 64 configurations per call. That is far below what a machine can take, and on hydrogen in
a Gaussian basis one sample has up to two million rows. RowBatch starts at 64 and doubles while each step pays:

- log psi of the first 64 rows must not depend on the batch size (else: back to 64, and the reason is kept);
- a doubled batch must do at least 10% more rows per second;
- on a CPU, a doubled batch may need at most as much again as the whole process has used, and that must fit into half
  of the free memory. On a GPU, an allocation that fails halves the batch. If the memory
  can't be read, the batch stays.

Only the number of rows per call changes. The rows, matrix elements and sums are the caller's."""

from __future__ import annotations

import pathlib
import time

import numpy as np

START, TOP, FASTER, TOL = 64, 1 << 14, 1.1, 1e-8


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


def _reset_peak():
    try:
        pathlib.Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass                                     # the peak then covers the whole run: larger, so still safe


def _peak() -> int | None:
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
        self.rows, self.calls = min(START, self.top), 0
        self.growing, self.reason, self._rate = True, None, (0, 0.)

    def _stop(self, reason):
        self.growing, self.reason = False, reason

    def report(self) -> dict:
        return {"rows_per_call": self.rows, "reason": self.reason or "too few rows to try a larger batch"}

    def _call(self, f, rows, size):
        """f on `rows`, filled up to a power of two times 64 (at most `size`), so that few shapes are compiled."""
        n, m = min(size, START), len(rows)
        while n < m:
            n = min(2 * n, size)
        part = rows if n == m else np.concatenate([rows, np.repeat(rows[:1], n - m, axis=0)])
        self.calls += 1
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

    def map(self, f, rows, *, on_cpu=True) -> np.ndarray:
        """f(rows), a vector, in batches."""
        out, k = [], 0
        while k < len(rows):
            size = self.rows
            part = rows[k:k + size]
            _reset_peak()
            try:
                y = self._call(f, part, size)
            except Exception as exc:             # XlaRuntimeError has no stable import path
                if not _out_of_memory(exc) or size == 1:
                    raise
                self.rows = max(1, size // 2)
                self._stop("memory")
                continue
            out.append(y)
            k += len(part)
            if not self.growing or len(part) < size or len(rows) - k < size:
                continue
            start = time.perf_counter()          # a size is timed on its second call, after compilation
            out.append(self._call(f, rows[k:k + size], size))
            rate = size / max(time.perf_counter() - start, 1e-9)
            k += size
            if size > self._rate[0] > 0 and rate < FASTER * self._rate[1]:
                self.rows = size // 2
                self._stop("a larger batch is not faster")
                continue
            self._rate = (size, rate)
            if len(rows) - k < 16 * size or not self._may_double(on_cpu):
                continue
            head = rows[:min(START, size)]       # the same rows, alone and at the head of a doubled batch
            try:
                a, b = self._call(f, head, len(head)), self._call(f, rows[:2 * size], 2 * size)[:len(head)]
            except Exception as exc:
                if not _out_of_memory(exc):
                    raise
                self._stop("memory")
                continue
            same = (a == b) | (np.abs(np.exp(b - a) - 1) <= TOL) | (np.isnan(a) & np.isnan(b))
            if same.all():
                self.rows = 2 * size
            else:
                self.rows = min(START, self.top)
                self._stop("log psi depends on the batch size")
                return self.map(f, rows, on_cpu=on_cpu)
        return np.concatenate(out) if out else np.zeros(0)
