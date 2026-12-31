"""A submitted kernel must actually be checked even when its Hamiltonian is factorised."""
import json
from types import SimpleNamespace

import pytest

from qrec_verify import chem, chem_large as CL, instance as I, research as R, score as SC
from research_cards import card

pytest.importorskip("pyscf")
LARGE = "Hchain/chain_10_O_R1.4_ccpvqz"
SMALL = "Hchain/chain_10_O_R1.8_ccpvtz"


def fixture(name, variant="first", submitted=True):
    inst = I.load(name)
    c = card(inst, dict(variant=variant, energy_per_site=0.1, sigma_per_site=.001, seed=1,
                        status="pass", qualified=True, state_hash="h"))
    c["integral_checks"] = dict(overlap_min=.25, overlap_max=2., coefficient_norm=2., orthogonality_error=1e-13,
                               columns=[0, 1, 2], tolerance=chem.INTEGRAL_TOL, max_coulomb_error=0.,
                               max_exchange_error=0., cd_rank=1200, cd_tol=CL.CD_TOL)
    c["research"].update(framework="flax" if submitted else "det",
                         kernel_sha256="a" * 64 if submitted else None)
    R.stamp(inst, c, c["research"])
    c["local_energy"] = SC.SUBMITTED if submitted else SC.DET_KERNEL
    for g in c["kernel_checks"]:
        g.update(n=1, estimator="chem_large.connected", rtol=SC.KERNEL_CHECK["rtol"], max_rel=0., max_abs_diff=0.)
    return inst, c


@pytest.mark.parametrize("variant", ["first", "second"])
def test_real_factorised_skip_cannot_validate_submitted_kernel(variant):
    inst, c = fixture(LARGE, variant)
    assert CL.factorised_connections(inst) == 3045876
    assert R.audit_card(inst, c, "A")  # even a purported positive check would be impossible
    system = SimpleNamespace(meta=dict(n_dn=5, n_up=5),
                             hamiltonian=SimpleNamespace(factorised=True, ints=dict(n_orb=300)))
    assert not SC.kernel_check(system, None, None, lambda *_: None, None)["pass"]
    skipped = SC.kernel_check(system, None, None, CL.DeterminantKernel(None), None)
    assert skipped["n"] == 0 and skipped["skipped"] and skipped["pass"]
    for supplied in (True, False):
        _, c = fixture(LARGE, variant, submitted=supplied)
        for g in c["kernel_checks"]:
            g.update(skipped)
        errors = R.audit_card(inst, json.loads(SC.to_json(c)), "A")
        assert bool(errors) == supplied


def test_each_checked_block_and_reduced_basis():
    inst, c = fixture(SMALL)
    assert 0 < CL.factorised_connections(inst) <= CL.MAX_CHECK_CONN
    assert not R.audit_card(inst, c, "A")
    g = c["kernel_checks"][-1]
    for key, value in (("n", 0), ("n", True), ("n", 2), ("max_rel", None), ("max_rel", float("nan")),
                       ("max_rel", 1.), ("rtol", 1.), ("max_abs_diff", float("inf")), ("estimator", "other")):
        old, g[key] = g[key], value
        assert R.audit_card(inst, c, "A"), key
        g[key] = old
    inst, c = fixture(LARGE)
    c["research"]["orbitals_sha256"] = "b" * 64
    c["orbitals"] = dict(n=10, sha256="b" * 64)
    d = c["integral_checks"]
    del d["cd_tol"], d["cd_rank"]
    d.update(min_self=.1, max_asymmetry=1e-15, overlap_min=1e-10)  # stable subspace of an ill-conditioned basis
    R.stamp(inst, c, c["research"])
    for i, g in enumerate(c["kernel_checks"]):
        del g["estimator"]
        g["n"] = SC.KERNEL_CHECK["n" if not i else "n_block"]
    assert not R.audit_card(inst, c, "A")


def test_cli_refuses_before_model_or_integral_load(capsys):
    from op_verify import main
    with pytest.raises(SystemExit) as exc:
        main(["score", "--instance-file", str(I.INSTANCES / (LARGE + ".json")), "--seed", "1",
              "--state", "flax:model.py:build", "--params", "params.msgpack", "--kernel", "kernel.py:build"])
    assert exc.value.code == 2
    assert "cannot check a submitted --kernel" in capsys.readouterr().err


def test_second_score_checks_draws_and_never_reuses_a_submission(monkeypatch):
    from qrec_verify import chem_sampled as CS
    inst, c = fixture(SMALL, "second")
    c.update(local_energy=CS.LocalEnergy.description, sampled_doubles=CS.report(True, 10, 140))
    for g in c["kernel_checks"]:
        g.update(n=CS.CHECKS, estimator=CS.CHECKED)
    assert not R.audit_card(inst, c, "B")
    assert R.audit_card(inst, dict(c, local_energy=SC.DET_KERNEL), "B")
    c["kernel_checks"][-1]["n"] = 1
    assert R.audit_card(inst, c, "B")
    sampler, submitted, built_in = SimpleNamespace(n_chains=128), object(), CL.DeterminantKernel(None)
    sampled = SimpleNamespace(rows=1, sampled_doubles=True)
    system = SimpleNamespace(n_sites=140, hamiltonian=SimpleNamespace(factorised=True), meta=dict(n_dn=5, n_up=5))
    monkeypatch.setattr(SC, "default_sampler", lambda *a, **kw: sampler)
    monkeypatch.setattr(SC, "second_sampler", lambda *a, **kw: sampler)
    monkeypatch.setattr(CS, "sampler", lambda *a, **kw: (sampler, "drawn", None))
    monkeypatch.setattr(CS, "LocalEnergy", lambda *a, **kw: sampled)
    seen = []

    class End(Exception):
        pass

    def collect(*args, **kw):
        seen.append(kw["kernel"])
        raise End

    monkeypatch.setattr(SC, "collect_adaptive", collect)
    for kernel in (submitted, built_in):
        for second in (False, True):
            with pytest.raises(End):
                SC.evaluate(inst, None, {}, system=system, seed=1, kernel=kernel, second=second)
    assert seen == [submitted, sampled, built_in, built_in]
    system.n_sites = 300
    with pytest.raises(ValueError, match="cannot check"):
        SC.evaluate(inst, None, {}, system=system, seed=1, kernel=submitted)


def test_connected_reference_uses_bounded_rows_and_keeps_complex_part():
    import numpy as np
    from qrec_verify.rowbatch import RowBatch
    rng, n = np.random.default_rng(90), 8
    h = rng.normal(size=(n, n))
    ints = dict(n_orb=n, h=h + h.T, e_nuc=1., Lp=rng.normal(size=(11, n * (n + 1) // 2)))
    system = SimpleNamespace(meta=dict(n_dn=2, n_up=3), hamiltonian=SimpleNamespace(factorised=True, ints=ints))
    x = np.r_[np.arange(n) < 2, np.arange(n) < 3].astype(np.float32)
    weight = rng.normal(size=2 * n) * (1 + 1j)
    ys, ms = CL.connected(x, ints["h"], ints["Lp"], ints["e_nuc"])
    reference = ms @ np.exp((ys - x) @ weight)
    assert abs(reference.imag) > 1.

    def apply(_, rows):
        assert len(rows) <= 23 and np.asarray(rows).dtype == x.dtype
        return np.asarray(rows) @ weight

    def run(value):
        return SC.kernel_check(system, SimpleNamespace(apply=apply), {}, None, x[None],
                               ek=np.array([value]), batch=RowBatch(23))
    assert run(reference)["pass"]
    assert not run(reference.real)["pass"]


def test_factorised_diagnostics_must_match_the_stated_frame():
    inst, c = fixture(SMALL)
    assert not R.audit_card(inst, c, "A")
    d = c["integral_checks"]
    for change in (dict(tolerance=1.), dict(max_exchange_error=1e45), dict(max_coulomb_error=float("nan")),
                   dict(cd_rank=True), dict(cd_tol=1e-6), dict(coefficient_norm=3.),
                   dict(columns=[-1, 1, 2]), dict(columns=[0, 1, 1]), dict(columns=[0, 1, 140]),
                   dict(orthogonality_error=1.), dict(overlap_min=1e-8), dict(min_self=1.)):
        bad = dict(c, integral_checks=dict(d, **change))
        assert not R.full_budget(inst, bad) and R.audit_card(inst, bad, "A"), change
    assert R.audit_card(inst, dict(c, integral_checks=None), "A")


def test_gaussian_mps_needs_recorded_integrals_and_a_real_cross_check(tmp_path):
    import numpy as np
    from copy import deepcopy
    from adapters.mps_numpy import write_mps
    from qrec_verify import mps
    inst = I.load("Hchain/chain_10_O_R1.8_sto6g")
    ts = [np.eye(4)[i].reshape(1, 4, 1) for i in [3, 0] * 5]
    path = write_mps(str(tmp_path / "m.h5"), ts, range(10), "electron")
    c = mps.evaluate(inst, path, seed=123, n_samples=0, log=lambda *_: None)
    meta = dict(instance_sha256=R.fingerprint(inst), verifier_sha256=R.source_digest(),
                dependencies={"test": "1"}, checkpoint_sha256=c["state_hash"])
    R.stamp(inst, c, meta)
    assert c["qualified"] and c["full_budget"] and not R.audit_card(inst, c, "A")
    for change in (dict(min_self=-.03), dict(max_asymmetry=1.), dict(max_exchange_error=1e45),
                   dict(cd_rank=2), dict(columns=None)):
        assert R.audit_card(inst, dict(c, integral_checks=dict(c["integral_checks"], **change)), "A")
    assert R.audit_card(inst, dict(c, second_cut=dict(c["second_cut"], energy_total=10.)), "A")
    assert R.audit_card(inst, dict(c, orbitals=dict(c["orbitals"], basis_functions=11)), "A")
    bad = deepcopy(c)
    del bad["integral_checks"]
    assert R.audit_card(inst, bad, "A")
    untested = deepcopy(c)
    del untested["second_cut"]
    for g in untested["gates"]:
        if g["name"] == "second cut":
            g.update(status="warn", detail="skipped")
    R.stamp(inst, untested, meta)
    assert untested["evidence"] == "screen" and not untested["full_budget"]
    assert R.audit_card(inst, dict(untested, full_budget=True, evidence="research"), "A")
    # An independently checked molecular sample can stand in for the second cut.
    for g in untested["gates"]:
        if g["name"] == "sampling":
            g.update(status="pass")
    s = dict(n_samples=32, seed=123, connected_per_sample=CL.n_connected(10, 5, 5), mean_total=c["energy_total"],
             stderr_total=0., imag_mean=0., imag_stderr=0., imag_max=0., z=0.)
    untested.update(n_samples=32, sampling=s)
    R.stamp(inst, untested, meta)
    assert not R.audit_card(inst, untested, "A")
    for change in (dict(mean_total=100.), dict(seed=3), dict(n_samples=1), dict(connected_per_sample=1)):
        bad = dict(untested, sampling=dict(s, **change), n_samples=change.get("n_samples", 32))
        assert R.audit_card(inst, bad, "A")


def test_repeating_the_same_cut_needs_sampling(tmp_path):
    """On three orbitals both nominal cuts are after the first orbital."""
    import numpy as np
    from adapters.mps_numpy import write_mps
    from qrec_verify import mps
    inst = I.load("Atom/B_q0_s1_sto3g")
    C = chem.loewdin(chem.molecule(inst).intor("int1e_ovlp"))[:, :3]
    ts = [np.eye(4)[s].reshape(1, 4, 1) for s in (3, 3, 1)]
    path = write_mps(str(tmp_path / "boron.h5"), ts, range(3), "electron", orbitals=C)
    for count in (0, 32):
        c = mps.evaluate(inst, path, seed=4, n_samples=count, log=lambda *_: None)
        assert c["qualified"] and c["cut"] == c["second_cut"]["cut"] == 1
        assert R.full_budget(inst, c) is bool(count)
