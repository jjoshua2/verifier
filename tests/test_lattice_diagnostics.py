"""Regression cases covering sampled energies, replay and full-budget evidence."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import lfilter

from qrec_verify import bosons as B, compare, instance as I, measure, research as R, resume, stats as S
from research_cards import card


def test_thermalisation_paired_within_chain():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(256, 256)) + .12 * rng.normal(size=(256, 1))
    x[:, :128] += .037
    d = S.diagnose(x, rng.normal(size=x.shape), np.full((256, 16), .75))
    assert abs(d.values["halves_z"]) < 3
    paired = d.values["paired_drift"]
    assert "halves" in paired["alerts"]
    assert paired["contrasts"]["halves"]["z"] == pytest.approx(4.732, abs=.002)
    assert {g.name: g.status for g in d.gates}["thermalisation"] == "warn"
    assert S.grades(d.values, d.n_chains)["thermalisation"] == "warn"
    # An exactly common shift across chains gives no spread in the difference.
    a = np.zeros((8, 10))
    assert S.paired_shift(a, a)["z"] == 0.
    assert S.paired_shift(a, a+1)["nonzero_without_spread"]
    assert np.isneginf(S._segment_z(a, a+1))
    assert S._segment_z(a, a) == 0.


@pytest.mark.parametrize("phi", (0., .5, .95))
def test_paired_contrasts_on_stationary_ar1(phi):
    rng = np.random.default_rng(73)
    alerts = 0
    for _ in range(200):
        x = lfilter([1], [1, -phi], rng.normal(size=(64, 256)), axis=1)[:, 128:]
        test = S.paired_drift(x, S.mser(x)["cut_steps"], 3.)
        alerts += bool(test["alerts"])
    assert alerts <= 5


def test_single_extreme_and_ordinary_ties():
    x = np.full((256, 256), -4.)
    x[101, 128] = -1e6
    d = S.diagnose(x)
    assert d.mean == x.mean() and d.variance == x.var(ddof=1)
    assert d.values["alpha"] is None
    assert d.values["largest_draw_variance_share"] > .99
    assert d.values["largest_chain_variance_share"] > .99
    assert d.values["max_leave_chain_out_sigma"] > .9
    assert R.unreliable_sigma(d.to_dict()) and R.unreliable_sigma(dict(values=d.values))
    assert {g.name: g.status for g in d.gates}["tails"] == "warn"
    assert S.grades(d.values, d.n_chains)["tails"] == "warn"
    ordinary = np.random.default_rng(26).choice([-1., 1.], size=x.shape)
    d = S.diagnose(ordinary)
    assert d.values["alpha"] is None and not R.unreliable_sigma(d.to_dict())
    assert S.grades(d.values, d.n_chains)["tails"] == "pass"


@pytest.mark.parametrize("separate", [False, True])
def test_imaginary_local_energy_on_a_two_site_hop(separate):
    inst = B.small_instance("BoseHubbard/chain_2_O_b1_U0")
    e, _ = B.reference_energy(inst, lambda x: 1j*np.pi*x[:, 1]/3, np.array([[1, 0], [0, 1]]))
    e = np.tile(e, (64, 128))
    series = dict(e_loc=e, logabs=np.zeros(e.shape), acc=np.full(e.shape, .5))
    if separate:                   # the representation returned by continuum scorers
        series.update(e_loc=e.real, e_loc_imag=e.imag)
    c = measure.scorecard(inst, series)
    assert c["energy_total"] == pytest.approx(-.5) and c["sigma_total"] == 0.
    assert c["variance_total"] == pytest.approx(.75)
    assert c["values"]["sampled_squared_residual"] == pytest.approx(.75)
    gates = {g["name"]: g["status"] for g in c["gates"]}
    assert "constant_real" in gates and "eigenstate" not in gates and gates["imaginary_mean"] == "pass"
    d = S.diagnose(np.ones(e.shape, complex) * 1j)
    assert d.variance == 1 and {g.name: g.status for g in d.gates}["imaginary_mean"] == "warn"


def test_tilted_hubbard_infinite_temperature_density():
    inst = I.load("Hubbard/square_16_P_4_8")
    inst = dict(inst, n_sites=18, instance_id="test/tilted", params=dict(Nf=4, U=8, V1=.25, V2=-.05), rows=[])
    pairs = 2 * 4 * 3 / (18 * 17) + 2 * 4**2 / 18**2
    assert I.expected_einf(inst) == pytest.approx(8 * 4**2 / 18 + (.25 - .05) * 36 * pairs)


def test_identity_binds_the_kernel_entry_point(tmp_path):
    inst = I.load("Hubbard/square_16_P_4_8")
    path = tmp_path / "model.py"
    path.write_text("# two entry points in the same module")
    args = SimpleNamespace(cmd="score", state=f"{path}:build", params=None, kernel=f"{path}:base", heg_burnin_refresh=False)
    first = R.provenance(inst, args)
    args.kernel = f"{path}:fast"
    second = R.provenance(inst, args)
    assert first["kernel_sha256"] == second["kernel_sha256"]
    assert first["kernel_entry_point"] != second["kernel_entry_point"]
    out = tmp_path / "card.json"
    cp = resume.Checkpoint(out, first)
    cp.path.parent.mkdir(parents=True, exist_ok=True)
    cp._write(dict(format=resume.FORMAT, identity=first), {})
    with pytest.raises(resume.CannotContinue, match="kernel_entry_point"):
        resume.Checkpoint(out, second).check()


@pytest.mark.parametrize("model,row,bad", [
    ("BoseHubbard/chain_2_O_b2_U0", [0, 2], [1, 2]),
    ("Holstein/chain_4_P_f1_w1_g1", [0, 1, 0, 0, 0, 2, 8, 127], [0, 2, 0, 0, 0, 2, 8, 127]),
    ("HubbardHolstein/chain_4_P_e2_U1_w1_g1", [0, 1, 0, 0, 1, 0, 0, 0, 0, 2, 8, 127],
     [0, 1, 0, 1, 0, 0, 0, 0, 0, 2, 8, 127]),
])
def test_replay_occupation_domain(tmp_path, model, row, bad):
    import jax.numpy as jnp
    inst = B.small_instance(model)
    state = SimpleNamespace(model=SimpleNamespace(apply=lambda v, x: jnp.zeros(len(x))), variables={})
    path = tmp_path / "data.npz"

    def replay(x):
        np.savez(path, x=np.array([x], float), logpsi=np.zeros(1))
        return compare.replay(inst, state, path, atol=0., rtol=0.)

    assert replay(row)["pass"]
    for invalid in [bad, *[row[:-1]+[v] for v in (-1, 1.5, 128)]]:
        with pytest.raises(ValueError):
            replay(invalid)


def test_full_budget_evidence_needs_each_applicable_check():
    inst = I.load("Hubbard/square_16_P_4_8")
    c = card(inst, dict(variant="second", energy_per_site=-.6, sigma_per_site=.01, seed=1, qualified=True, status="pass"))
    assert R.gate_evidence(inst, c) is None
    for name in (*R.SPREAD_GATES, "zero_mean"):
        missing = dict(c, gates=[g for g in c["gates"] if g["name"] != name])
        assert R.gate_evidence(inst, missing)
    assert R.gate_evidence(inst, dict(c, gates=c["gates"] + [c["gates"][0]]))
    assert R.gate_evidence(inst, dict(c, sigma_target_per_site=.1))
    assert R.gate_evidence(inst, dict(c, repeat_check=dict(c["repeat_check"], n=1)))
    for key, value in (("n", 1), ("max_rel", .01), ("max_abs_diff", None), ("rtol", .1)):
        checks = c["kernel_checks"].copy()
        checks[0] = dict(checks[0], **{key: value})
        assert R.gate_evidence(inst, dict(c, kernel_checks=checks))


@pytest.mark.parametrize("phase, varying", [(False, False), (False, True), (True, False), (True, True)])
def test_constant_card_requires_spread_and_applicable_checks(phase, varying):
    inst = I.load("Hubbard/square_16_P_4_8")
    x = np.ones((64, 128))
    logs = np.random.default_rng(4).normal(size=x.shape) if varying else x
    e = x + 1j*np.tile([-1., 1.], (64, 64)) if phase else x
    sample = measure.scorecard(inst, dict(e_loc=e, logabs=logs, acc=.5*x))
    c = card(inst, dict(variant="first", energy_per_site=0., sigma_per_site=0., seed=1, qualified=True, status="pass"))
    for k in ("gates", "values", "energy_total", "energy_per_site", "variance_total", "imag_max"):
        c[k] = sample[k]
    assert R.gate_evidence(inst, c) is None
    assert R.gate_evidence(inst, dict(c, values={}))
    assert R.gate_evidence(inst, dict(c, sigma_total=.2))
    for g in c["gates"]:
        assert R.gate_evidence(inst, dict(c, gates=[other for other in c["gates"] if g != other]))


def test_paired_mser_accounts_for_selecting_the_cut():
    # Make an MSER contrast that exceeds the fixed-window cutoff alone.
    x = np.zeros((64, 128))
    offset = np.arange(64.) - 31.5
    x[:, :5] = (offset + 3.7 * offset.std(ddof=1) / 8)[:, None]
    report = S.paired_drift(x, 5, 3.)
    assert report["critical"] < report["contrasts"]["mser"]["z"] < report["mser_critical"]
    assert "mser" not in report["alerts"]
