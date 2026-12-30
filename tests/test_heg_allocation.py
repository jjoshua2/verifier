"""Exercise closing checks under memory pressure without allocating an oversized array."""
import numpy as np
import pytest

from qrec_verify import continuum as C, rowbatch as RB


def values(x):
    return x[:, 0] + 1j * x[:, 1]


@pytest.mark.parametrize("where", ["lower", "execute", "async"])
def test_late_memory_pressure(monkeypatch, where):
    """The free-memory snapshot can be stale or unavailable. Only retry allocation errors."""
    monkeypatch.setattr(RB, "free_memory", lambda: None)
    tried, done = [], []

    def check(x, stage):
        if stage == where:
            tried.append(len(x))
            if len(x) > 5:
                if stage == "execute":
                    raise MemoryError
                raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while allocating buffer")
            done.extend(x[:, 0])

    class Pending:
        def __init__(self, x):
            self.x = x

        def block_until_ready(self):
            check(self.x, "async")
            return self

        def __array__(self, dtype=None, copy=None):
            return np.asarray(values(self.x), dtype=dtype)

    def f(x):
        check(x, "execute")
        return Pending(x) if where == "async" else values(x)

    def need(x):
        check(x, "lower")
        return None

    fit = RB.FittingRows(f)
    monkeypatch.setattr(fit, "need", need)
    x = np.arange(38.).reshape(19, 2)
    for batch in (x, x[::-1]):
        np.testing.assert_array_equal(fit(batch), values(batch))
    assert done == [*x[:, 0], *x[::-1, 0]]
    assert tried.count(19) == 1
    assert fit.report()["allocation_retries"] == 2
    assert fit.report()["largest_request"] == 19


def test_one_row_or_unrelated_failure_is_final():
    called = []

    def f(x):
        called.append(len(x))
        raise RuntimeError("bad state shape")

    with pytest.raises(RuntimeError, match="bad state"):
        RB.FittingRows(f)(np.zeros((23, 2)))
    assert called == [23]

    def unrelated(x):
        called.append(len(x))
        raise RuntimeError("RESOURCE_EXHAUSTED: thread pool quota")

    with pytest.raises(RuntimeError, match="quota"):
        RB.FittingRows(unrelated)(np.zeros((31, 2)))
    assert called == [23, 31]

    def exhausted(x):
        raise MemoryError("no space even for one row")

    with pytest.raises(MemoryError, match="one row"):
        RB.FittingRows(exhausted)(np.zeros((2, 3)))


@pytest.mark.parametrize("jump", [False, True])
def test_memory_retry_preserves_the_path_check(jump):
    """Include a real discontinuity. A split must not turn a failed gate into a pass."""
    def lp(x):
        return (1j * np.pi * (x[:, 0] > 0)) if jump else values(x) * .01

    def constrained(x):
        if len(x) > 257:
            raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory")
        return lp(x)

    def check(f):
        return C.continuity_gates(f, np.zeros((8, 2)), 1, 2,
                                  lambda rng: np.array([1., 0.]), length=1., seed=42)

    fit = RB.FittingRows(constrained)
    expected = check(lp)
    assert bool(expected[0]["pass"]) == (not jump)
    assert check(fit) == expected
    assert fit.report()["allocation_retries"] > 0


def test_partial_score_uses_the_same_gates(monkeypatch):
    """Force just the large closing calls to split in an otherwise identical small gas run."""
    from test_heg_crowding import cell, instance

    model = C.slater_model(cell(n=5))
    opts = dict(seed=357, min_samples=4096, burn_paths=0, n_burn=100, log=lambda *_: None)
    ref = C.evaluate(instance(5), model, {}, **opts)
    assert "closing_logpsi" not in ref
    monkeypatch.setattr(RB, "free_memory", lambda: 1024)
    monkeypatch.setattr(RB.FittingRows, "need", lambda _, x: len(x))
    split = C.evaluate(instance(5), model, {}, **opts)
    for name in ("n_samples", "n_burn", "energy_total", "sigma_total", "state_hash", "status", "qualified"):
        assert split[name] == ref[name]
    assert [(g["name"], g["pass"]) for g in split["physics_gates"]] == [
        (g["name"], g["pass"]) for g in ref["physics_gates"]]
    assert split["closing_logpsi"]["largest_request"] == 4096
    assert split["closing_logpsi"]["allocation_retries"] == 0
    assert split["closing_logpsi"]["splits"] > 0
