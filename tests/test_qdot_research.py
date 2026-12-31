"""Research pair checks for harmonic traps, separate from analytic controls."""
import numpy as np
import pytest

from qrec_verify import molecule as M, quantum_dot as Q, research as R


def test_dot_budget_and_burn():
    for n, samples in ((30, 2**20), (31, 2**18), (90, 2**18)):
        inst = Q.small_instance(n, 0, 0.1)
        assert R.budget(inst) == samples
        assert R.burn_floor(inst, "first") == max(4000, 100*n)
        assert R.burn_floor(inst, "second") == 1000*n
        assert R.standard_chains(inst, "first") == tuple(M.CHAINS.values())


@pytest.mark.parametrize("field,value", [("N_up", 1.25), ("N_dn", True), ("omega", float("inf")),
                                         ("omega", True), ("N_up", "1")])
def test_refuse_invalid_sector(field, value):
    inst = Q.small_instance(1, 1, 1.0)
    inst["params"][field] = value
    with pytest.raises(ValueError):
        Q.dot_of(inst)


def test_antisymmetry_nonfinite_cannot_pass():
    gate = M.antisymmetry_gate(lambda x: np.full(len(x), np.nan), 2, 2, 2,
                               np.ones((3, 4)), np.zeros(3), np.random.default_rng(5))
    assert not gate["pass"]


def test_upper_energy_and_sampler_evidence():
    inst = Q.small_instance(1, 1, 1.)
    names = ["potential", "decay", "floor", "kinetic_paths", "kinetic_estimators", "continuity",
             "gradient", "compression", "antisymmetry"]
    card = dict(energy_total=3., energy_per_site=3., sigma_total=.001, sigma_per_site=.001,
                gates=[dict(name=k, status="pass") for k in ("chains", "acceptance", "modes", *sorted(R.SPREAD_GATES))],
                physics_gates=[{"name": k, "pass": True} for k in names],
                step_bohr=.5, variant="second", moves="one", thin=50)
    assert R.gate_evidence(inst, card) is None
    for key, value in [("step_bohr", None), ("thin", 8), ("moves", "all"), ("energy_per_site", 1.5),
                       ("sigma_per_site", .0005)]:
        assert R.gate_evidence(inst, dict(card, **{key: value}))
    for name in names:
        gates = [g for g in card["physics_gates"] if g["name"] != name]
        assert R.gate_evidence(inst, dict(card, physics_gates=gates))


def test_low_frequency_scaling_also_applies_to_scored_values():
    import jax.numpy as jnp
    def zero(_):
        return lambda x: (None, jnp.zeros(len(x)), None)
    g = M.kinetic_paths(zero, np.ones((8, 4)), ("revrev", "fdpsi"),
                        recorded=np.full(8, 1e-7), unit=.01)
    assert not g["pass"] and g["mean_limit"] == pytest.approx(1e-8)


def test_timeout_is_incomplete():
    inst = Q.small_instance(1, 1, 1.)
    model, params, _ = Q.two_electron_model(1.)
    card = Q.evaluate(inst, model, params, n_chains=4, n_burn=5, seed=661,
                      min_samples=32, max_hours=1e-14)
    assert not card["qualified"] and card["stop"] == "time"
    assert card["energy_total"] is None and card["failed_stage"] == "burn"
    assert not R.full_budget(inst, card)
