"""Hydrogen solids (qrec_verify/solids.py): Ewald with protons, closed forms, both samplers, refusals.

    python -m pytest tests/test_solids.py
"""
import copy
import json
from pathlib import Path
import sys

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax.config.update("jax_enable_x64", True)
from qrec_verify import continuum as CT, external as EX, instance as I, research as R, solids as S  # noqa: E402

ROWS = [json.loads(p.read_text()) for p in sorted((ROOT / "instances" / "Solid").glob("*.json"))]
quiet = dict(log=lambda *_: None)


@pytest.mark.parametrize("inst", ROWS, ids=lambda i: i["instance_id"].split("/")[1])
def test_every_instance(inst):
    """QMBL's positions from the formula, the Coulomb sum twice, plane waves in closed form, the floor below every row."""
    cell, p = S.solid_of(inst), inst["params"]
    made = S.solid_of(S.small_instance(p["structure"], p["supercell"], p["rs"]))
    d = (made.protons[:, None] - cell.protons) @ np.linalg.inv(cell.A)
    near = np.linalg.norm((d - np.rint(d)) @ cell.A, axis=-1)
    assert np.allclose(made.A, cell.A) and near.min(0).max() < 1e-9 and near.min(1).max() < 1e-9
    e = cell.coulomb()
    x = (np.random.default_rng(1).random((2, cell.n, 3)) @ cell.A).reshape(2, -1)
    assert S.coulomb_gate(cell, e, x)["pass"]
    low = S.floor(cell)
    assert all(low < r["energy"] for r in inst["rows"])
    assert I.per_site_divisor(inst) == I.expected_dof(inst) == cell.n and EX.n_dof(inst) == 3 * cell.n
    if cell.n <= 32:                           # a uniform density does not see the protons: electron gas + proton lattice
        _, exact = S.planewave_state(cell, screen=np.inf)
        assert exact == pytest.approx(cell.n * CT.hf_energy(cell)["E_HF_per_electron"] + e.proton_energy, abs=1e-9)
        assert low < exact


@pytest.mark.parametrize("change", [dict(basis="cc-pVDZ"), dict(formula="LiH"), dict(twist=[.5, 0, 0]), dict(N_up=5), dict(rs=1.1),
                                    dict(pseudopotential="ccECP")])
def test_other_hamiltonians_are_refused(change):
    inst = S.small_instance("sc", "2x2x2", 1.0)
    inst["params"].update(change)
    with pytest.raises(ValueError):
        S.solid_of(inst)


def test_floor_ingredients():
    """Two spheres of charge 1 and radius a at distance r < 2 a repel with 1 / a - r / (4 a^2), and the Neumann level lies
    below the energy of trial functions with zero slope at the wall."""
    a, c = 0.7, np.polynomial.legendre.leggauss(400)[0]
    w = np.polynomial.legendre.leggauss(400)[1] / 2
    for r in (0.2, 0.9, 1.3):
        s = np.sqrt(a * a + r * r + 2 * a * r * c)                       # potential of a sphere: 1 / max(s, a)
        assert np.sum(w / np.maximum(s, a)) == pytest.approx(1 / a - r / (4 * a * a), abs=1e-5)
    b = 2 * a
    x = np.linspace(1e-6, b, 200001)
    phi = 1 / x - 1 / a + x / (4 * a * a)
    for q in (0.0, 0.3, 0.6, 1.0):
        f, g = 1 + q * np.cos(np.pi * x / b), -q * np.pi / b * np.sin(np.pi * x / b)
        e = np.trapezoid((g * g / 2 - phi * f * f) * x * x, x) / np.trapezoid(f * f * x * x, x)
        assert S._neumann_level(a) < e + 1e-9
    assert S._neumann_level(a) > -3


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec", [("bcc", "1x1x1", 1.4, None), ("sc", "2x2x2", 1.0, None), ("fcc", "1x1x1", 1.2, 3)])
def test_determinants_in_closed_form(spec, second):
    inst = S.small_instance(*spec)
    model, exact = S.planewave_state(S.solid_of(inst))
    card = S.evaluate(inst, model, {}, seed=3, second=second, min_samples=2 ** 14, n_burn=500, burn_paths=1.0,
                      **quiet)
    assert abs(card["energy_total"] - exact) < 4 * card["sigma_total"] and card["sigma_total"] < 0.12, (exact, card["energy_total"])
    assert all(g["pass"] for g in card["physics_gates"]), card["physics_gates"]
    assert card["energy_per_site"] == card["energy_total"] / inst["n_sites"]


def _gates(cell, build, seed=5):
    model = S.planewave_state(cell)[0]

    class Changed(nn.Module):
        @nn.compact
        def __call__(self, x):
            return build(type(model)(), x)
    lp = jax.jit(CT.logpsi_fn(Changed(), {}))
    ser = CT.collect(model, {}, cell, seed=seed, n_chains=128, n_burn=400, thin=8, block=8, min_samples=2048,
                     max_seconds=600, **quiet)
    return {g["name"]: g for g in [
        CT.compression_gate(lp, ser["compression_samples"], cell.n, 3, cell=cell, seed=seed, anchors=S.anchors(cell)),
        *CT.state_gates(lp, cell, ser["gate_samples"], seed=seed)]}


def test_wrong_states_are_refused():
    cell = S.solid_of(S.small_instance("bcc", "1x1x1", 1.4, 2))
    good = _gates(cell, lambda m, x: m(x))
    assert all(g["pass"] for g in good.values()), good
    P, A, Ainv = jnp.asarray(cell.protons), jnp.asarray(cell.A), jnp.asarray(np.linalg.inv(cell.A))

    def well(m, x):                                   # nearly all weight within 1e-4 bohr of a proton
        d = (x.reshape(len(x), -1, 1, 3) - P) @ Ainv
        r2 = jnp.sum(((d - jnp.round(d)) @ A) ** 2, -1)
        return m(x) + 40 * jnp.sum(jnp.exp(-r2 / 1e-8), (1, 2))
    assert not _gates(cell, well)["compression"]["pass"]
    assert not _gates(cell, lambda m, x: m(x).real + 0j)["antisymmetry"]["pass"]
    assert not _gates(cell, lambda m, x: m(x) - 0.01 * jnp.sum(x, 1))["twist"]["pass"]


def test_audit_asks_for_the_floor_and_the_protons():
    inst = ROWS[-1]
    gate = lambda n: {"name": n, "status": "pass", "pass": True}      # noqa: E731
    names = ["kinetic_paths", "kinetic_estimators", "continuity", "gradient", "compression", "antisymmetry", "twist", "repeat",
             "crowded_starts", "coulomb", "floor"]
    card = dict(gates=[gate(n) for n in ("chains", "acceptance", "modes")], physics_gates=[gate(n) for n in names],
                variant="first", moves="all", step_bohr=0.3, n_burn=20000, thin=8)
    assert R.gate_evidence(inst, card) is None
    for n in ("coulomb", "floor", "twist", "crowded_starts"):
        bad = copy.deepcopy(card)
        bad["physics_gates"] = [g for g in bad["physics_gates"] if g["name"] != n]
        assert R.gate_evidence(inst, bad)
    assert R.budget(inst) == CT.HEG["min_samples"] and R.standard_chains(inst, "first") == (CT.HEG["n_chains"],)
    assert R.burn_floor(inst, "second") == inst["n_sites"] * R.burn_floor(inst, "first")


def test_a_check_that_runs_out_of_time_fails_without_an_error():
    r = S.check(S.small_instance("sc", "1x1x1", 2.0, 1), max_hours=0.0)
    assert not r["pass"] and r["energy"] is None and r["status"] == "fail"
