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


@pytest.mark.parametrize("dtype", [float, complex])
def test_bounded_spin_sampler_preserves_energies_and_gauge(tmp_path, monkeypatch, dtype):
    from test_mps import fake_inst, random_sector_mps, row_order
    from qrec_verify import mps_blocks as B
    inst = fake_inst("J1J2", 3, 4, "PO", J1=1.0, J2=0.5)
    order = row_order(3, 4)
    ts = random_sector_mps(12, "spin-half", [6], 3, np.random.default_rng(12), dtype)
    file = write_mps(str(tmp_path / "test.h5"), ts, order, "spin-half")
    mps = MPS.load(file, inst)
    mpo = MPS.mpo_for(inst, mps)
    plan = B.Plan(mps.tensor, mps.n_sites, mpo.W, mps.basis)
    assert plan.names == ["Sz"] and not plan.rotated
    energy = MPS.contract(ts, mpo)["value"]
    system = Hm.build(inst)
    options = dict(n_samples=512, seed=123, plan=plan, system=system)
    expected = MPS.sampling_check(inst, mps, energy, **options)
    calls = []
    original = B.Sampler.amplitudes

    def record(self, rows):
        calls.append(len(rows))
        return original(self, rows)

    monkeypatch.setattr(B.Sampler, "amplitudes", record)
    connections = int(system.hamiltonian.max_conn_size)
    size = connections * 7
    got = MPS.sampling_check(inst, mps, energy, spin_rows=size, **options)
    assert 0 < max(calls) <= size and len(calls) > 512 // 7
    for k in expected.keys() - {"wall_s"}:
        assert got[k] == pytest.approx(expected[k], abs=1e-11, rel=1e-11), k
    with pytest.raises(MPS.SpinRowLimit):
        MPS.sampling_check(inst, mps, energy, spin_rows=connections - 1, **options)
    # Force a partial final batch and keep enough room for both copies and scratch.
    room = MPS.spin_check_memory(plan, 512, 0.)["gb"] * 1.01
    def score(cap):
        return MPS.evaluate(inst, file, seed=123, n_samples=512, variance="no",
                            limits=dict(max_gb_sampling=cap), log=lambda _: None)
    full = score(room)
    assert full["cost"]["spin_sampling"]["max_rows"] == 512
    plain = MPS.evaluate(inst, file, seed=123, n_samples=512, variance="no",
                         fast=False, log=lambda _: None)
    assert plain["energy_total"] == full["energy_total"]
    assert abs(plain["sector_deviation"] - full["sector_deviation"]) < 1e-12
    assert full["sampling"]["z"] == pytest.approx(plain["sampling"]["z"], abs=1e-10)
    assert full["sampling"]["mean_total"] == pytest.approx(expected["mean_total"], abs=1e-11)
    assert full["sampling"]["n_samples"] == 512
    assert abs(full["sampling"]["qr_log_norm_squared"] - full["log_norm"]) < 1e-8
    refused = score(0.5 * room)
    assert "sampling" not in refused
    assert any(g["name"] == "sampling" and g["status"] == "warn" for g in refused["gates"])


def test_block_workspace_limits_both_qr_and_samples():
    from types import SimpleNamespace
    plan = SimpleNamespace(n=128, complex=False, sectors=[{i: range(722) for i in range(5)}], stored_gb=lambda: 3.544)
    assert 2 * plan.stored_gb() + 16e-9 * 512 * 3610 * 64 > 8
    cfg = MPS.spin_check_memory(plan, 512, 8.)
    assert cfg["gb"] <= 8 and 512 <= cfg["max_rows"] < 32768
    assert MPS.spin_check_memory(plan, 32768, 8.)["gb"] > 8
    plan.sectors = [{0: range(3610)}]
    assert MPS.spin_check_memory(plan, 512, 8.)["gb"] > 8


def test_mixed_spin_blocks_budget_the_promoted_canonical_copy(tmp_path):
    """The file can store a real prefix followed by a single complex tensor."""
    import h5py
    from test_mps import fake_inst, random_sector_mps, row_order
    from qrec_verify import mps_blocks as B
    inst = fake_inst("J1J2", 3, 4, "PO", J1=1., J2=0.5)
    ts = random_sector_mps(12, "spin-half", [6], 1, np.random.default_rng(12))
    path = write_mps(str(tmp_path / "mixed.h5"), ts, row_order(3, 4), "spin-half")
    with h5py.File(path, "r+") as f:
        del f["tensors/11"]
        f["tensors/11"] = ts[-1] * np.exp(0.37j)
    mps = MPS.load(path, inst)
    plan = B.Plan(mps.tensor, 12, MPS.mpo_for(inst, mps).W, mps.basis)
    canonical = B.Sampler(plan)
    actual = sum(b.nbytes for site in canonical.B for b in site.values()) / 1e9
    assert actual > plan.stored_gb()
    # The original estimate left room for only a second copy at stored precision.
    scratch = 16 * (8 + 4 * plan.n + 16) * 512 / 1e9
    cap = 2 * plan.stored_gb() + scratch + 1e-10
    estimate = MPS.spin_check_memory(plan, 512, cap)
    assert estimate["gb"] > cap
    assert estimate["gb"] + 1e-14 >= plan.stored_gb() + actual + scratch
