"""Recover the exchange protocol without changing the draws or the comparison evidence."""
import numpy as np
import pytest

import test_heg_kernels as T
from qrec_verify import continuum as C, heg_kernels as HK, heg_resume, resume


class Stop(Exception):
    pass


def interrupted(run, monkeypatch, phase):
    original = heg_resume.GasCheckpoint.save

    def stop(keep, x, la, key, scalars, *args):
        original(keep, x, la, key, scalars, *args)
        done = scalars["b"] == 1 if phase == "production" else not scalars["burned"] and scalars["done"] == 50
        if done:
            assert not keep.checkpoint.failed
            raise Stop

    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(heg_resume, "SAVE_EVERY_S", 0.)
        m.setattr(heg_resume.GasCheckpoint, "save", stop)
        run()


def same(a, b):
    assert a["stop"] == b["stop"] == "budget"
    for k in ("e_loc", "e_loc_imag", "t_lap", "t_grad", "logabs", "acc", "compression_samples", "compression_e",
              "compression_logabs", "compression_t_lap", "gate_samples"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    for k in ("repeat_check", "spin_swaps", "n_burn", "step", "seed"):
        assert a[k] == b[k], k
    if a["kernel_check"] is not None:
        assert a["kernel_check"].report() == b["kernel_check"].report()


@T.needs_kernel
def test_compiled_exchange_resume_matches_unbroken_including_shares(tmp_path, monkeypatch):
    inst, state = T.state("pair2d-one-stage", tmp_path)
    kernel = HK.select(inst, state.variables)
    cell = C.cell_from_instance(inst)
    out = tmp_path / "score"

    def run(save=True):
        return C.collect(state.model, state.variables, cell, seed=11, n_chains=16, n_burn=100, thin=4, block=8,
                         method="revrev", moves="all", min_samples=256, chunk=16, max_seconds=600,
                         kernel=kernel, spin_swaps=True, checkpoint=resume.Checkpoint(out, {}) if save else None)

    direct = run(False)
    check = direct["kernel_check"].report()
    assert check["pass"] and check["rows"]["scored_log_abs"] == 256 and "scored_log_abs" in check["share_of_limit"]
    interrupted(run, monkeypatch, "production")
    same(direct, run())
    same(direct, run())                         # last completed block, before the closing checks


@pytest.mark.parametrize("moves,phase,seed", [("one", "burn", 14), ("all", "production", 19)])
def test_exchange_resume_rng_counters_and_protocol(tmp_path, monkeypatch, moves, phase, seed):
    import jax.numpy as jnp

    class Orbitals:
        def apply(self, v, x):
            return 0.3 * jnp.cos(x[:, 0]) - 0.2 * jnp.cos(x[:, 2])

    cell = C.make_cell(2, "square", 1, 1, (2 * np.pi) ** 0.5)
    out = tmp_path / "card"

    def run(save=True, exchange=True, key=seed, method="revrev"):
        return C.collect(Orbitals(), {}, cell, seed=key, n_chains=8, n_burn=100, thin=2, block=4,
                         method=method, moves=moves, min_samples=64, chunk=8, max_seconds=300,
                         spin_swaps=exchange, checkpoint=resume.Checkpoint(out, {}) if save else None)

    direct = run(False)
    assert not np.array_equal(direct["gate_samples"], run(False, key=seed + 1)["gate_samples"])
    interrupted(run, monkeypatch, phase)
    cp = resume.Checkpoint(out, {})
    header, values = cp._read()
    assert "exchanges" in header["rngs"]
    before = cp.path.read_bytes()
    for changes in (dict(exchange=False), dict(key=seed + 1), dict(method="fdpsi")):
        with pytest.raises(resume.CannotContinue):
            run(**changes)
        assert cp.path.read_bytes() == before
    for field in ("protocol", "all", "warm_up", "per_sample", "rng", "step", "accepted"):
        h, v = cp._read()
        if field == "rng":
            del h["rngs"]["exchanges"]
        elif field == "step":
            h["scalars"]["step"] = 2 * C.step_limit(cell)
        elif field == "accepted":
            h["scalars"]["exchanges"]["all"]["accepted"] = 0.12345
        else:
            del h["scalars"]["exchanges"][field]
        cp._write(h, v)
        damaged = cp.path.read_bytes()
        with pytest.raises(resume.CannotContinue):
            run()
        assert cp.path.read_bytes() == damaged
        cp._write(header, values)
    same(direct, run())
    same(direct, run())
