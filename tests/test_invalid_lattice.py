"""Fail closed before spending more blocks on an unusable lattice run."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import op_verify as OV
from qrec_verify import measure as M, research as R, score as SC


@pytest.mark.parametrize("reason,blocks", [("kernel_mismatch", 1), ("state_not_repeatable", 2),
                                           ("non_finite_local_energy", 1), ("non_finite_sampled_logpsi", 1),
                                           ("time_cap_in_burn_in", 0), ("time_cap", 1), ("budget", 4)])
def test_lattice_failure_counts(monkeypatch, reason, blocks):
    inst = dict(model="Hubbard", instance_id="test/3x3", lattice="square", boundary="P", n_sites=9,
                params=dict(Nf=1, U=4.), rows=[])
    nc = SC.FERMION["n_chains"]
    block = SC.FERMION["block"]
    sampler = SimpleNamespace(n_chains=nc)
    calls = []
    # Keep the normal sampling loop and scorecard. Replace only the proposals
    # and local physics to control which block violates each condition.
    def sample(chain_length, **kw):
        calls.append(chain_length)
        return np.tile(np.arange(chain_length)[None, :, None] % 2, (nc, 1, 2))

    def kernel(v, x):
        values = np.full(len(x), -2.)
        if reason == "non_finite_local_energy":
            values[0] = np.nan
        return values

    def log_value(x):
        if reason == "non_finite_sampled_logpsi":
            return np.full(len(x), np.inf)
        return np.full(len(x), float(len(calls)) if reason == "state_not_repeatable" else 0.)

    vs = SimpleNamespace(sample=sample, variables={}, log_value=log_value)
    nk = SimpleNamespace(vqs=SimpleNamespace(MCState=lambda *a, **kw: vs), __version__="test")
    monkeypatch.setitem(sys.modules, "netket", nk)
    monkeypatch.setattr(SC, "default_sampler", lambda *a, **kw: sampler)
    # For the nonfinite case deliberately simulate a spot check that missed
    # the damaged row. All rows must be finite even then.
    def check(*a, **kw):
        return {"pass": reason != "kernel_mismatch", "max_abs_diff": float(reason == "kernel_mismatch")}
    monkeypatch.setattr(SC, "kernel_check", check)
    if reason.startswith("time_cap"):
        clock = iter([0., 100., 100.] if reason.endswith("_burn_in") else [0., 1., 1., 100., 100.])
        monkeypatch.setattr(SC, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    c = SC.evaluate(inst, None, {}, seed=123, kernel=kernel, min_samples=4 * nc * block, max_hours=0.01,
                    system=SimpleNamespace(hamiltonian=None), log=lambda *a: None)
    assert calls == [SC.FERMION["n_burn"]] + [block] * blocks
    assert c["n_samples"] == blocks * nc * block
    assert c["stop"] == reason
    if reason == "budget":
        assert c["qualified"] and c["energy_total"] == -2. and c["sigma_total"] == 0.
        return
    assert not c["qualified"] and c["status"] == "fail" and c["incomplete"]
    assert all(c[name] is None for name in ("energy_total", "sigma_total", "energy_per_site", "sigma_per_site"))
    assert c["gates"][0]["name"] == reason
    assert not R.full_budget(inst, c) and not R.valid_estimate(c)
    assert not OV.combine(inst, c, json.loads(M.to_json(c)))["verified"]
