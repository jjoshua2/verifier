"""A submitted kernel must actually be checked even when its Hamiltonian is factorised."""
import json
from types import SimpleNamespace

import pytest

from qrec_verify import chem_large as CL, instance as I, research as R, score as SC
from research_cards import card

pytest.importorskip("pyscf")
LARGE = "Hchain/chain_10_O_R1.4_ccpvqz"
SMALL = "Hchain/chain_10_O_R1.8_ccpvtz"


def fixture(name, variant="first", submitted=True):
    inst = I.load(name)
    c = card(inst, dict(variant=variant, energy_per_site=0.1, sigma_per_site=.001, seed=1,
                        status="pass", qualified=True, state_hash="h"))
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
