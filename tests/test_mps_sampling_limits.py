"""MPS occupation conversion, complex estimators and the V-score denominator."""
import json

import jax
import numpy as np
import pytest

from adapters.mps_numpy import write_mps
from qrec_verify import hamiltonians as Hm, instance as I, mps as MPS

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("name", ["tJ/square_64_O_h1_J0.333333", "tJ/rectangular-6x16_96_PO_h8_J0.35"])
def test_tj_occupations_need_no_random_hilbert_state(name, monkeypatch):
    inst = I.load(name)
    system = Hm.build(inst)

    def forbidden(*args, **kw):
        pytest.fail("requested random state on a constrained t-J Hilbert space")

    monkeypatch.setattr(type(system.hilbert), "random_state", forbidden)
    order = np.arange(system.n_sites)[::-1]
    up, dn = (inst["params"][key] for key in ("N_up", "N_dn"))
    chain = [1] * up + [2] * dn + [0] * (len(order) - up - dn)
    tensors = [np.eye(4)[s].reshape(1, 4, 1) for s in chain]
    idx = MPS.perfect_samples(tensors, 5, np.random.default_rng(0))
    mapping = MPS.NetKetMap(system, order, "electron")
    x = MPS._netket_rows(system, mapping, idx)
    assert x.dtype == np.int8 and np.array_equal(mapping.to_chain(x)[0], idx)
    lo, hi = np.split(x, 2, axis=1)
    assert np.all(lo.sum(1) == dn) and np.all(hi.sum(1) == up) and np.all(lo + hi <= 1)


def test_complex_ising_product_and_biased_control(tmp_path, monkeypatch):
    inst = I.load("TFIsing/chain_10_P_1")
    ts = [np.array([1, 1j]).reshape(1, 2, 1)] + [np.ones((1, 2, 1))] * 9
    path = write_mps(str(tmp_path / "state.h5"), ts, range(10), "spin-half", energy=-9.)
    card = MPS.evaluate(inst, path, seed=0, n_samples=512, log=lambda *_: None)
    assert card["status"] == "pass"
    assert card["energy_total"] == pytest.approx(-9.) and card["variance_total"] == pytest.approx(11.)
    sampled = card["sampling"]
    assert sampled["imag_max"] == pytest.approx(1.) and abs(sampled["imag_mean"]) < 4 * sampled["imag_stderr"]
    monkeypatch.setattr(MPS, "sampling_check", lambda *a, **kw: dict(sampled, imag_mean=1.))
    bad = MPS.evaluate(inst, path, seed=0, n_samples=512, log=lambda *_: None)
    assert not bad["qualified"] and [g["name"] for g in bad["gates"] if g["status"] == "fail"] == ["sampling"]


@pytest.mark.parametrize("samples", [0, 512])
def test_undefined_v_score_keeps_energy_and_variance(tmp_path, samples):
    inst = I.load("TFIsing/chain_32_P_1")
    ts = [np.eye(2)[s].reshape(1, 2, 1) for s in [0, 0, 1, 1] * 8]
    path = write_mps(str(tmp_path / "state.h5"), ts, range(32), "spin-half", energy=0.)
    card = MPS.evaluate(inst, path, seed=1, n_samples=samples, log=lambda *_: None)
    assert card["qualified"] and card["energy_total"] == 0 and card["variance_total"] == pytest.approx(32.)
    assert card["v_score"] is None and card["v_score_reason"] == "energy equals the infinite-temperature reference"
    assert json.loads(json.dumps(card, allow_nan=False))["v_score"] is None
