"""The independent local-energy check without padded rows and with a batch that grows (qrec_verify.rowbatch)."""

import jax
import netket as nk
import numpy as np
import pytest

from test_score import SC, small_hubbard
from qrec_verify import rowbatch as RB


def test_generic_local_energy_without_padding():
    """The rows get_conn_padded fills in (x itself, matrix element 0) are left out and the batch grows: the same
    energies and controls as from every padded row, 64 per call."""
    system, _ = small_hubbard()
    model = nk.models.Slater2nd(system.hilbert, param_dtype=float)
    variables = model.init(jax.random.key(7), system.hilbert.all_states()[:1])
    x = np.asarray(system.hilbert.random_state(jax.random.key(8), 48))
    asked = []

    class Counted:
        def apply(self, v, rows):
            asked.append(len(rows))
            return model.apply(v, rows)
    old, old_c = SC.generic_local_energy(system, Counted(), variables, x, control=True, fast=False)
    n_old, before = len(asked), sum(asked)
    for kw in ({}, dict(chunk=5), dict(chunk=4096), dict(batch=SC.RowBatch(100))):
        new, new_c = SC.generic_local_energy(system, Counted(), variables, x, control=True, **kw)
        assert np.max(np.abs(new - old)) < 1e-10 and np.max(np.abs(new_c - old_c)) < 1e-10, kw
    xp, mels = system.hamiltonian.get_conn_padded(x)
    padding = int(np.sum((np.asarray(mels) == 0) & np.all(np.asarray(xp) == x[:, None, :], axis=-1)))
    assert padding > 0 and n_old > len(x) // 64
    asked.clear()
    SC.generic_local_energy(system, Counted(), variables, x, chunk=1)
    assert sum(asked) == before - padding, (sum(asked), before, padding)
    print(f"  local energies without {padding} padded rows of {before}: same values")


def test_row_batch_grows_and_falls_back(monkeypatch):
    rows = np.arange(40000.)[:, None]
    monkeypatch.setattr(RB, "_peak", lambda: 10)
    monkeypatch.setattr(RB, "free_memory", lambda: 100)
    asked = []

    def state(limit=None, shift=0.):
        def f(y):
            asked.append(len(y))
            if limit and len(y) > limit:
                raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
            return 1e-3 * y[:, 0] + shift * (len(y) > 64)
        return f

    def run(f, cap=None, on_cpu=True):
        asked.clear()
        b = RB.RowBatch(cap)
        assert np.allclose(b.map(f, rows, on_cpu=on_cpu), 1e-3 * rows[:, 0], rtol=0, atol=1e-12)
        return b
    b = run(state())
    assert b.rows == RB.TOP == max(asked) and b.reason == "largest batch"
    calls = list(asked)
    run(state())
    assert asked == calls                                            # nothing depends on the time a call takes
    b.map(state(), rows[:300])                                       # a later, small block keeps the size
    assert b.rows == RB.TOP and asked[-1] == 512
    b = RB.RowBatch()
    b.map(state(), rows[:2000])
    assert b.rows == 128 and b.growing and "too few rows" in b.report()["stopped_growing"]
    c = RB.RowBatch()
    c.restore(b.state())                                             # as after a stopped run
    assert c.report() == b.report() and c.growing
    b = run(state(), cap=100)
    assert b.rows == 64 and b.reason == "largest batch"
    b = run(state(), cap=10)
    assert b.rows == 10 == max(asked)
    b = run(state(shift=1e-3))
    assert b.rows == 64 and "depends on the batch size" in b.reason
    b = run(state(limit=300), on_cpu=False)                          # as on a GPU: the failed allocation decides
    assert b.rows == 256 and b.reason == "memory"
    b = run(state(limit=20), on_cpu=False)
    assert b.rows == 16 and b.reason == "memory"
    monkeypatch.setattr(RB, "free_memory", lambda: 19)
    b = run(state())
    assert b.rows == 64 and b.reason == "memory"
    monkeypatch.setattr(RB, "free_memory", lambda: None)
    b = run(state())
    assert b.rows == 64 and b.reason == "free memory unknown"

    def broken(y):
        raise RuntimeError("some other error")
    with pytest.raises(RuntimeError, match="some other"):
        RB.RowBatch().map(broken, rows)


def test_free_memory_in_a_cgroup(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
    (tmp_path / "proc/meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 50 kB\n")
    assert RB.free_memory(tmp_path) == 50 * 1024
    (tmp_path / "sys/fs/cgroup/memory.max").write_text("max")
    (tmp_path / "sys/fs/cgroup/memory.current").write_text("1024")
    assert RB.free_memory(tmp_path) == 50 * 1024
    (tmp_path / "sys/fs/cgroup/memory.max").write_text("11264")
    assert RB.free_memory(tmp_path) == 10 * 1024
    assert RB.free_memory(tmp_path / "missing") is None


def test_free_memory_reads_the_limit_of_a_group_further_down(tmp_path):
    # An older kernel layout (cgroup version 1): the limit sits on this process's own group, not at the top.
    top, own = tmp_path / "sys/fs/cgroup/memory", tmp_path / "sys/fs/cgroup/memory/box/job"
    own.mkdir(parents=True)
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/meminfo").write_text("MemAvailable: 50 kB\n")
    (tmp_path / "proc/self/cgroup").write_text("9:name=systemd:/\n4:memory:/box/job\n2:cpuacct,cpu:/other\n0::/\n")
    (top / "memory.limit_in_bytes").write_text("9223372036854771712")
    (top / "memory.usage_in_bytes").write_text("4096")
    (own / "memory.limit_in_bytes").write_text("30720")
    (own / "memory.usage_in_bytes").write_text("20480")
    assert RB.free_memory(tmp_path) == 10 * 1024
    (own / "memory.stat").write_text("cache 9000\ntotal_inactive_file 5120\n")        # dropped by the kernel on demand
    assert RB.free_memory(tmp_path) == 15 * 1024


def test_fitting_rows_splits_only_what_does_not_fit(monkeypatch):
    jnp = jax.numpy
    calls = []

    class Counted:
        def __init__(self, f):
            self.f = jax.jit(f)

        def __getattr__(self, name):
            return getattr(self.f, name)

        def __call__(self, x):
            calls.append(len(x))
            return self.f(x)

    f = Counted(lambda x: jnp.sum(jnp.sin(x[:, :, None] * x[:, None, :]), (1, 2)) + 0j)
    x = np.random.default_rng(3).normal(size=(37, 12))
    fit = RB.FittingRows(f)
    monkeypatch.setattr(RB, "free_memory", lambda: 1 << 40)
    whole = np.asarray(fit(x))
    assert calls == [37] and fit.rows is None
    calls.clear()
    monkeypatch.setattr(RB, "free_memory", lambda: fit.need(x[:10]) * 2)
    parts = fit(x)
    assert sum(calls) == 37 and max(calls) <= 10 and fit.rows == min(calls)
    np.testing.assert_allclose(parts, whole, rtol=1e-13)
    calls.clear()
    monkeypatch.setattr(RB, "free_memory", lambda: 0)            # one row at a time at the least, never no answer
    np.testing.assert_allclose(fit(x[:5]), whole[:5], rtol=1e-13)
    assert calls == [1] * 5
    monkeypatch.setattr(RB, "free_memory", lambda: None)         # nothing known: as before
    calls.clear()
    fit(x)
    assert calls == [37]
    assert jax.jit(lambda y: fit(y))(x).shape == (37,)           # inside another compiled function
