"""Synthetic checks of qrec_verify.stats: every gate must pass on clean data and fire on the
failure it exists for. numpy/scipy only; runs with pytest or as `python tests/test_stats.py`."""

import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from qrec_verify import measure as MS, research as R, stats as S  # noqa: E402

M, N = 64, 2048


def ar1(rng, m, n, phi, burn=2000):
    """Stationary AR(1) chains with unit marginal variance."""
    e = rng.standard_normal((m, n + burn)) * math.sqrt(1 - phi ** 2)
    x = np.empty_like(e)
    x[:, 0] = rng.standard_normal(m)
    for t in range(1, n + burn):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x[:, burn:]


def gate(d, name):
    return next(g for g in d.gates if g.name == name).status


def test_iid_passes():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((M, N))
    d = S.diagnose(x)
    assert d.status == "pass", [(g.name, g.status, g.detail) for g in d.gates]
    assert 0.85 < d.values["iat"] < 1.2
    assert d.values["sigma_ratio_max_min"] < 1.3
    assert d.values["alpha"] > 3.0


def test_ar1_iat_and_sigma():
    rng = np.random.default_rng(2)
    phi = 0.9
    x = ar1(rng, M, 4096, phi)
    true_iat = (1 + phi) / (1 - phi)                       # 19
    e = S.ess(x)
    assert abs(e["iat"] / true_iat - 1) < 0.15, e["iat"]
    s = S.sigma_estimates(x)
    true_sigma = math.sqrt(true_iat / x.size)
    for k in ("sigma_iat", "sigma_blocking", "sigma_chain_means"):
        assert abs(s[k] / true_sigma - 1) < 0.25, (k, s[k], true_sigma)
    tau, w = S.iat_sokal(x[0])
    assert abs(tau / true_iat - 1) < 0.4, tau


def test_stuck_chains_fail_rhat():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((M, N))
    x[:8] += 3.0                                          # 8 chains in another mode
    d = S.diagnose(x)
    assert gate(d, "rhat") == "fail", d.values["e_rhat"]
    assert d.status == "fail"


def test_transient_fails_thermalisation():
    rng = np.random.default_rng(4)
    x = ar1(rng, M, N, 0.5)
    x += 5.0 * np.exp(-np.arange(N) / 300.0)              # burn-in not discarded
    d = S.diagnose(x)
    assert gate(d, "thermalisation") == "fail", (d.values["geweke_z"], d.values["mser_cut_fraction"])


def test_tails():
    rng = np.random.default_rng(5)
    heavy = S.tails(rng.standard_t(1.5, size=(M, N)))
    mid = S.tails(rng.standard_t(2.5, size=(M, N)))
    light = S.tails(rng.standard_normal((M, N)))
    assert heavy["alpha"] < 2.0, heavy
    assert 2.0 <= mid["alpha"] < 3.0, mid
    assert light["alpha"] >= 3.0, light
    d = S.diagnose(rng.standard_t(1.5, size=(M, N)))
    assert gate(d, "tails") == "warn" and "sigma unreliable" in [g.detail for g in d.gates if g.name == "tails"][0]


def test_acceptance_frozen_and_decay():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((M, N))
    acc = np.full((M, 64), 0.3)
    assert gate(S.diagnose(x, acc=acc), "acceptance") == "pass"
    frozen = acc.copy()
    frozen[3, 40:] = 0.0                                  # one chain stops moving
    assert gate(S.diagnose(x, acc=frozen), "acceptance") == "fail"
    decay = acc * np.linspace(1.0, 0.2, 64)[None, :]      # acceptance collapses over the run
    assert gate(S.diagnose(x, acc=decay), "acceptance") == "warn"


def test_modes():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((M, N))
    la = rng.standard_normal((M, N)) * 0.3
    assert gate(S.diagnose(x, logabs=la), "modes") == "pass"
    hi = la.copy()
    hi[:6] += 6.0                                         # 6 of 64 chains in a high-|psi| mode
    d = S.diagnose(x, logabs=hi)
    assert gate(d, "modes") == "fail", d.values["mode_weight"]
    small = la.copy()
    small[:2] += 1.5
    assert gate(S.diagnose(x, logabs=small), "modes") == "warn"


def test_constant_progress_uncertainty():
    # Progress is reported after four blocks, before the scorecard is made.
    for value in (0., -2., 1.1):
        s = S.sigma_estimates(np.full((64, 128), value))
        assert s["sigma"] == s["sigma_iat"] == s["sigma_blocking"] == s["sigma_chain_means"] == 0.
        assert np.isnan(s["sigma_ratio_max_min"])


def test_constant_energy_still_checks_the_sampler():
    x = np.full((M, 128), -3.)
    la = np.zeros_like(x)
    acc = np.full((M, 8), 0.6)
    ok = S.diagnose(x, logabs=la, acc=acc, sigma_target_per_site=1e-8)
    assert ok.status == "pass" and ok.sigma == 0. and gate(ok, "precision") == "pass"
    assert gate(ok, "acceptance") == "pass" and gate(ok, "modes") == "pass"
    assert not any(g.name == "rhat" for g in ok.gates)  # neither observable varies
    for frozen in (1, M):
        stuck = acc.copy()
        stuck[:frozen, -2:] = 0.
        bad = S.diagnose(x, logabs=la, acc=stuck)
        assert bad.status == "fail" and gate(bad, "acceptance") == "fail"
        assert bad.values["chains_frozen_last_quarter"] == frozen
    assert gate(S.diagnose(x[:4]), "chains") == "fail"


def test_constant_energy_separated_chains():
    rng = np.random.default_rng(211)
    x = -1. + 1e-13 * rng.standard_normal((M, 128))
    la = rng.standard_normal(x.shape) * 0.1
    assert S.diagnose(x, logabs=la).status == "pass"
    la[:5] += 7.0
    d = S.diagnose(x, logabs=la)
    assert d.status == "fail" and gate(d, "modes") == gate(d, "rhat") == "fail"
    assert d.sigma == 0. and d.values["logabs_rhat"] > 1.05
    la[0, 0] = np.nan
    with np.testing.assert_raises(FloatingPointError):
        S.diagnose(x, logabs=la)


def test_precision_gate():
    rng = np.random.default_rng(8)
    x = rng.standard_normal((M, N))
    sig = S.sigma_estimates(x)["sigma"]
    assert gate(S.diagnose(x, sigma_target_per_site=2 * sig), "precision") == "pass"
    assert gate(S.diagnose(x, sigma_target_per_site=0.5 * sig), "precision") == "fail"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failed += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failed else 0)


def test_grades_from_the_kept_numbers_are_those_of_the_gates():
    """stats.grades reads a card as diagnose wrote it: quiet and drifting series, few samples, heavy tails, constant energies"""
    rng = np.random.default_rng(3)
    seen, undefined = set(), set()
    late = np.where(np.arange(256) < 64, 0.0, 0.5)                   # no move accepted in the first quarter: an undefined ratio
    noise = rng.normal(size=(128, 256))
    chains = rng.normal(size=(128, 1))
    series = [noise, noise[:16, :64], noise + np.linspace(0, 1, 256), noise + 0.3 * chains, noise + chains, rng.standard_t(1.5, size=(128, 256)),
              np.cumsum(noise, 1), np.ones((128, 256)), np.where(np.arange(256) < 40, noise + 3, noise)]
    for e in series:
        high = (np.arange(len(e)) < len(e) // 8)[:, None]
        for logabs, acc in ((None, 0.5), (noise[: len(e), : e.shape[1]], 0.5), ((noise + 2 * chains)[: len(e), : e.shape[1]], 0.0),
                            (np.zeros_like(e), 0.5), (0.1 * noise[: len(e), : e.shape[1]] + 1.0 * high, np.linspace(0.9, 0.1, e.shape[1])),
                            (0.1 * noise[: len(e), : e.shape[1]] + 8.0 * high, 0.5), (None, np.resize(late, e.shape[1]))):
            d = S.diagnose(e, logabs, np.broadcast_to(acc, e.shape))
            said = {g.name: g.status for g in d.gates}
            want = S.grades(d.values, d.n_chains)
            assert want == {k: v for k, v in said.items() if k in S.GRADED}, (said, want)
            saved = json.loads(MS.to_json(dict(values=d.values)))              # JSON has no nan
            assert S.grades(R.finite_or_named(saved["values"], "/values/", saved.get("nonfinite_fields")), d.n_chains) == want
            undefined |= {k for k in saved.get("nonfinite_fields", {})}
            seen |= set(want.items())
    assert {("rhat", "pass"), ("rhat", "warn"), ("rhat", "fail"), ("ess", "warn"), ("tails", "warn"), ("thermalisation", "fail"), ("chains", "warn"),
            ("acceptance", "pass"), ("acceptance", "fail"), ("acceptance", "warn"), ("modes", "pass"), ("modes", "warn"), ("modes", "fail")} <= seen
    assert "/values/acceptance_last_over_first" in undefined


def test_blocking_chi2_degrees_of_freedom_iid():
    """For i.i.d. Gaussian samples, m_stat[0] has df = d (not df = 1), so blocking stops at level 0."""
    rng = np.random.default_rng(42)
    levels = [S.blocking(rng.standard_normal(2**14))["level"] for _ in range(20)]
    # At alpha=0.01, >=18 of 20 independent draws must stop at level 0 (reversed df=1 fails >90% of the time).
    assert sum(lv == 0 for lv in levels) >= 18, levels
