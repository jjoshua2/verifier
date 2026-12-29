"""Time limits bound work even on HEG states with very expensive local energies."""
from types import SimpleNamespace

import numpy as np
import pytest

from qrec_verify import continuum as C, research as R
from test_heg_workers import instance


@pytest.mark.parametrize("workers", [1, 3])
def test_slow_window_stops_before_another_dispatch(workers):
    import jax
    if jax.default_backend() != "cpu":
        pytest.skip("CPU window size")
    calls = []
    def eloc(xs):
        calls.append(len(xs))
        return (xs[:, 0],)*3
    rows = np.arange(64).reshape(32, 2)
    out, reason, n = C._energy_batches(rows, eloc, 4, workers, lambda: bool(calls))
    assert out is None and reason == "time"
    assert calls == [4]*workers and n == 4*workers
    calls.clear()
    assert C._energy_batches(rows, eloc, 4, workers, lambda: True) == (None, "time", 0)
    assert not calls


@pytest.mark.parametrize("bad,reason", [(0,"nonfinite_energy"), (1,"nonfinite_t_lap"), (2,"nonfinite_t_grad")])
def test_nonfinite_components_abort_before_estimation(bad, reason):
    def eloc(xs):
        result = [xs[:, 0].copy() for _ in range(3)]
        result[bad][-1] = np.nan
        return result
    out, stop, n = C._energy_batches(np.ones((15, 2)), eloc, 3, 2, lambda: False)
    assert out is None and stop == reason and n == 6


@pytest.mark.parametrize("second", [False, True])
def test_expiry_during_burn_has_no_energy_or_followup(monkeypatch, second):
    import jax
    jax.config.update("jax_enable_x64", True)
    inst = instance()
    model = C.slater_model(C.cell_from_instance(inst))
    def forbidden(*args, **kwargs):
        pytest.fail("time expired, must not compute energy or closing checks")
    monkeypatch.setattr(C, "_energy_batches", forbidden)
    monkeypatch.setattr(C, "hamiltonian_gate", forbidden)
    # The clock advances during the first burn chunk.
    ticks = iter([0., 2., 3.])
    monkeypatch.setattr(C, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    c = C.evaluate(inst, model, {}, seed=77, max_hours=1/3600, second=second, heg_workers=1, n_chains=4)
    R.stamp(inst, c, {"heg_workers":1})
    assert c["n_burn"] == 50 and c["n_samples"] == c["partial_energy_rows"] == 0
    assert c["stop"] == "time" and c["failed_stage"] == "burn" and c["incomplete"]
    assert not c["qualified"] and not c["full_budget"] and not R.valid_estimate(c)
    assert c["energy_per_site"] is c["sigma_total"] is c["__METRIC__"] is None
    assert R.audit_card(inst, c, "timed-out")


@pytest.mark.parametrize("chains,block,budget", [(128,32,65536), (9,11,811), (4,1,9),
                                                  (16,5,463), (3,7,1301), (32,19,24003)])
def test_online_columns_match_original_complete_trajectory(chains, block, budget):
    nb = (budget + block*chains - 1)//(block*chains)
    x = np.arange(nb*chains*block*2).reshape(chains, nb*block, 2)
    old = C._spread([b[:, ::max(1, block//4)].copy() for b in np.split(x, nb, axis=1)])
    cols = C._compression_columns(chains, block, budget)
    assert len(cols) <= C.COMPRESSION["per_chain"]
    np.testing.assert_array_equal(old, x[:, cols])


def test_partial_second_block_never_becomes_score(monkeypatch):
    import jax
    jax.config.update("jax_enable_x64", True)
    inst = instance()
    model = C.slater_model(C.cell_from_instance(inst))
    calls = []

    def controlled(xs, *args):
        calls.append(len(xs))
        if len(calls) == 1:
            return (np.zeros(len(xs)),)*3, None, len(xs)
        return None, "time", 3

    monkeypatch.setattr(C, "_energy_batches", controlled)
    c = C.evaluate(inst, model, {}, seed=75, min_samples=128, n_chains=4, block=8, max_hours=1)
    assert calls == [32, 32]
    assert c["incomplete"] and c["n_samples"] == 32 and c["partial_energy_rows"] == 3
    assert c["n_steps"] == 8 and c["failed_stage"] == "local_energy"
    assert not c["qualified"] and not R.valid_estimate(c)
