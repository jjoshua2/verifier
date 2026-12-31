"""(v1.12) The second measurement (op_verify.py score --second): another sampler and another local-energy code,
the same energy. Needs NetKet:

    python -m pytest tests/test_second.py
"""

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import netket as nk  # noqa: E402

from qrec_verify import continuum as CT, external as EX, hamiltonians as Hm, instance as I  # noqa: E402
from qrec_verify import molecule as MOL, score as SC  # noqa: E402


def _quiet(*a, **k):
    pass


def _z(card, exact):
    return (card["energy_total"] - exact) / max(card["sigma_total"], 1e-300)


def test_spin_second_matches_first_and_full_sum():
    inst = I.load("J1J2/square_16_P_0.5")
    system = Hm.build(inst)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    variables = jax.tree_util.tree_map(lambda a: a * 3.0, model.init(jax.random.key(3), np.ones((1, 16))))
    exact = SC.exact_energy_fullsum(system, model, variables)
    # A full 4096-sweep PT burn on CPU can exceed the old 18-minute test cap.
    # Keep the sampler, counts and numerical assertions fixed. Report an
    # incomplete run before attempting arithmetic on an absent energy.
    def measure(seed, second):
        card = SC.evaluate(inst, model, variables, seed=seed, min_samples=16384, max_hours=1.5,
                           second=second)
        progress = {k: card.get(k) for k in ("variant", "stop", "n_burn", "n_samples")}
        assert not card.get("incomplete"), progress
        assert card["n_burn"] == SC.SPIN["n_burn"] and card["n_samples"] >= 16384, progress
        return card
    first = measure(3, False)
    second = measure(4, True)
    assert second["variant"] == "second" and first["variant"] == "first"
    assert "second sampler" in second["sampler"] and "own estimator" in second["local_energy"]
    assert abs(_z(first, exact)) < 4 and abs(_z(second, exact)) < 4, (_z(first, exact), _z(second, exact))
    assert second["qualified"], (second["status"], second["stop"])
    assert all(c["pass"] for c in second["kernel_checks"])


def test_own_local_energy_equals_generic():
    inst = I.load("J1J2/square_16_P_0.2")
    system = Hm.build(inst)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    variables = model.init(jax.random.key(5), np.ones((1, 16)))
    x = np.asarray(system.hilbert.random_state(jax.random.key(1), 40))
    a = SC.own_local_energy_fn(system, model, chunk=256)(variables, x)
    b = SC.generic_local_energy(system, model, variables, x)
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def test_fermion_second_sampler_vs_full_sum():
    kw = dict(U=4.0, t1=1.0, t2=-0.25, axes=("P", "A"))
    hi, H, g = Hm.hubbard(3, 4, 3, 3, **kw)
    _, Hplain, _ = Hm.hubbard(3, 4, 3, 3, jax_operator=False, **kw)
    system = Hm.System("test/3x4", hi, H, g, 12, 3, 4, {"axes": kw["axes"]})
    inst = {"instance_id": "test/3x4", "model": "Hubbard", "lattice": "rectangular-3x4", "n_sites": 12,
            "boundary": "PA", "params": {"Nf": 3, "U": 4.0, "t2": -0.25}, "rows": []}
    model = nk.models.Slater2nd(system.hilbert, param_dtype=float)
    variables = model.init(jax.random.key(5), system.hilbert.all_states()[:1])
    exact = float(np.real(nk.vqs.FullSumState(system.hilbert, model, variables=variables).expect(Hplain).mean))
    card = SC.evaluate(inst, model, variables, seed=13, min_samples=32768, max_hours=0.3, log=_quiet, second=True,
                       system=system)
    assert card["variant"] == "second" and "hop (graph distance <= 2)" in card["sampler"]
    assert abs(_z(card, exact)) < 4, (card["energy_total"], card["sigma_total"], exact)


def _heg_inst():
    return {"instance_id": "HEG3D/sc_14_P_7_7_1", "model": "HEG3D", "lattice": "sc", "n_sites": 14,
            "boundary": "P", "params": {"N_up": 7, "N_dn": 7, "rs": 1, "twist": "Gamma"}, "rows": []}


def _heg_jax_state(tmp_path):
    """A Slater determinant times a two-body Jastrow as a JAX function (sign, log|psi|): through the child."""
    inst = _heg_inst()
    cell = CT.cell_from_instance(inst)
    ku, kd, _ = CT.occupied_k(cell)
    np.savez(tmp_path / "p.npz", ku=ku, kd=kd, B=cell.B)
    (tmp_path / "state.py").write_text(
        "import jax.numpy as jnp\n"
        "def build(inst):\n"
        "    def apply_fn(p, x):\n"
        "        r = x.reshape(x.shape[0], 14, 3)\n"
        "        def sd(rs, k):\n"
        "            return jnp.linalg.slogdet(jnp.exp(1j * jnp.einsum('bnd,kd->bnk', rs, k)))\n"
        "        s1, l1 = sd(r[:, :7], p['ku'])\n"
        "        s2, l2 = sd(r[:, 7:], p['kd'])\n"
        "        d = r[:, :, None, :] - r[:, None, :, :]\n"
        "        u = 0.05 * jnp.sum(jnp.cos(jnp.einsum('bijd,kd->bijk', d, p['B'])), (1, 2, 3))\n"
        "        return s1 * s2, l1 + l2 + u\n"
        "    return apply_fn\n")
    return inst, EX.load_state(f"jax:{tmp_path / 'state.py'}:build", str(tmp_path / "p.npz"), inst)


def test_exported_continuum_laplacians_agree_with_forward_mode(tmp_path):
    """revrev (the first measurement of an exported state) and fdpsi (the second) against the forward Laplacian of
    the same function traced in this process."""
    inst, st = _heg_jax_state(tmp_path)
    assert getattr(st.model, "exported", False)
    cell = CT.cell_from_instance(inst)
    ref = EX._load_jax(f"{tmp_path / 'state.py'}:build", str(tmp_path / "p.npz"), inst)
    x = jnp.asarray((np.random.default_rng(3).uniform(size=(4, 14, 3)) @ cell.A).reshape(4, -1))
    a = MOL.kinetic_parts_batched(CT.logpsi_fn(ref.model, ref.variables), 42, "fwdlap")(x)
    b = MOL.kinetic_parts_batched(CT.logpsi_fn(st.model, st.variables), 42, "revrev")(x)
    c = MOL.kinetic_parts_batched(CT.logpsi_fn(st.model, st.variables), 42, "fdpsi", CT.fd_step(cell))(x)
    np.testing.assert_allclose(np.asarray(b[0]), np.asarray(a[0]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(b[1]), np.asarray(a[1]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(c[0]), np.asarray(a[0]), rtol=1e-5, atol=1e-5)


def test_heg_second_matches_first(tmp_path):
    inst, st = _heg_jax_state(tmp_path)
    kw = dict(seed=5, min_samples=128 * 32 * 2, log=_quiet, n_chains=128, n_burn=300, block=32)
    first = CT.evaluate(inst, st.model, st.variables, **kw)
    second = CT.evaluate(inst, st.model, st.variables, second=True, **dict(kw, seed=6))
    assert first["variant"] == "first" and second["variant"] == "second" and second["moves"] == "one"
    assert "revrev" in first["local_energy"] and "fdpsi" in second["local_energy"]
    s = np.hypot(first["sigma_total"], second["sigma_total"])
    assert abs(first["energy_total"] - second["energy_total"]) < 4 * s, (first["energy_total"], second["energy_total"], s)
    # every gate, kinetic_estimators included: it holds only for samples of |psi|^2, so it also checks that the
    # one-electron chains were burnt in (N times the moves of the all-electron sampler)
    assert all(g["pass"] for g in second["physics_gates"]), [g for g in second["physics_gates"] if not g["pass"]]


def test_hydrogen_atom_second_exact(tmp_path):
    """The 1s state exp(-r) through the child: E_loc = -1/2 at every sample in both measurements (revrev exactly,
    fdpsi to its step)."""
    (tmp_path / "h1.py").write_text(
        "import jax.numpy as jnp\n"
        "def build(inst):\n"
        "    return lambda p, x: -jnp.sqrt(jnp.sum(x.reshape(x.shape[0], 1, 3) ** 2, (1, 2)) + 0.0) * p['a']\n")
    np.savez(tmp_path / "h1.npz", a=np.float64(1.0))
    inst = MOL.small_instance("h1")
    st = EX.load_state(f"jax:{tmp_path / 'h1.py'}:build", str(tmp_path / "h1.npz"), inst)
    kw = dict(min_samples=512 * 16, log=_quiet, n_chains=512, n_burn=400, thin=10)
    first = MOL.evaluate(inst, st.model, st.variables, seed=1, **kw)
    second = MOL.evaluate(inst, st.model, st.variables, seed=2, second=True, **kw)
    assert abs(first["energy_total"] + 0.5) < 1e-10, first["energy_total"]
    assert abs(second["energy_total"] + 0.5) < 1e-5, second["energy_total"]
    gates = {g["name"]: g for g in second["physics_gates"]}
    assert gates["kinetic_paths"]["pass"], gates["kinetic_paths"]


def test_combine_records_the_second_measurement():
    import op_verify as OV
    from research_cards import card as measured
    base = {"instance_id": "J1J2/square_100_P_0.5", "model": "J1J2", "lattice": "square", "n_sites": 100,
            "boundary": "P", "params": {"J2": 0.5},
            "rows": [{"energy": -0.4975 * 400, "sigma": 2e-6 * 400, "bound_type": "variational", "method": "v"},
                     {"energy": -0.4980 * 400, "sigma": None, "bound_type": "extrapolated", "method": "e"}]}
    card = lambda seed, v: measured(base, {"seed": seed, "energy_per_site": -0.4981, "sigma_per_site": 1e-6, "qualified": True,
                            "status": "pass", "state_hash": "h", "variant": v})
    r = OV.combine(base, card(1, "first"), card(2, "first"))
    assert not r["verified"] and r["below_estimates"] and not r["second_sampler"] and not r["claim_ready"]
    assert any("one first and one second" in problem for problem in r["problems"])
    r = OV.combine(base, card(1, "first"), card(3, "second"))
    assert r["verified"] and r["second_sampler"] and r["claim_ready"] and r["variants"] == ["first", "second"]
    old = {k: v for k, v in card(1, None).items() if k != "variant"}          # a v1.11 card has no variant
    assert not OV.combine(base, old, card(3, "second"))["verified"]


def test_spaced_samples_are_every_fourth_draw():
    """Same seed, same chains: a run that keeps one draw in four holds exactly those draws of the full run."""
    inst, system = SC.small_system("j1j2:4x4:0.5")
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    variables = model.init(jax.random.key(3), np.ones((1, 16)))

    def run(block, sweeps):
        kernel = SC.own_local_energy_fn(system, model, 512)
        return SC.collect_adaptive(system, model, variables, SC.second_sampler(system, inst, spin_chains=16), seed=5,
                                   n_burn=50, block=block, min_samples=16 * 4 * block, sigma_target_total=None,
                                   max_seconds=3600, kernel=kernel, own=True, log=_quiet, sweeps=sweeps)
    full, kept = run(32, 1), run(8, 4)
    assert kept["e_loc"].shape == (16, 32) and full["e_loc"].shape == (16, 128)
    for key in ("e_loc", "logabs"):
        assert np.allclose(full[key][:, 3::4], kept[key], rtol=0, atol=1e-10), key
    assert np.array_equal(full["acc"], kept["acc"])                  # movement is counted on every sweep in both
    with pytest.raises(ValueError):
        SC.collect_adaptive(system, model, variables, SC.spin_sampler(system, 16, 4), seed=5, n_burn=50, block=8,
                            min_samples=512, sigma_target_total=None, max_seconds=3600, log=_quiet, sweeps=4)


@pytest.mark.parametrize("extra,sweeps", [({}, 4), ({"spin_sweeps": 1}, 1), ({"spin_chains": 64}, 1)])
def test_spacing_on_the_card(extra, sweeps):
    inst = I.load("TFIsing/square_36_P_3")
    model = nk.models.Jastrow(param_dtype=float)
    variables = model.init(jax.random.key(1), np.ones((1, 36)))
    card = SC.evaluate(inst, model, variables, seed=2, second=True, spin_burn=64, min_samples=4096, log=_quiet, **extra)
    assert card["sweeps_per_sample"] == sweeps and ("a sample every 4 sweeps" in card["sampler"]) is (sweeps == 4)
    assert card["n_chains"] * card["n_steps"] == card["n_samples"] >= 4096       # the kept samples alone count


def test_spacing_is_for_the_second_spin_sampler_only():
    inst = I.load("TFIsing/square_36_P_3")
    for bad in (dict(spin_sweeps=4), dict(spin_sweeps=0, second=True), dict(spin_sweeps=2.0, second=True)):
        with pytest.raises(ValueError, match="second spin sampler"):
            SC.evaluate(inst, nk.models.Jastrow(param_dtype=float), {}, seed=1, log=_quiet, **bad)
    hub, _ = SC.small_system("tj:ladder-2x5:10:P:4,4:0.5")
    with pytest.raises(ValueError, match="second spin sampler"):
        SC.evaluate(hub, nk.models.Jastrow(param_dtype=float), {}, seed=1, second=True, spin_sweeps=4, log=_quiet)


def test_settled_chains_need_the_spacing():
    """16 Ising spins with a pair state whose energy is known. Settled chains of 64 samples fail R-hat one sweep apart
    and pass four sweeps apart. Two wells that the chains can't leave fail either way."""
    from qrec_verify.stats import diagnose
    s = np.arange(1 << 16)
    z = 1.0 - 2 * ((s[:, None] >> np.arange(16)) & 1)
    bonds = [(4 * x + y, q) for x in range(4) for y in range(4) for q in (4 * ((x + 1) % 4) + y, 4 * x + (y + 1) % 4)]
    zz, m = sum(z[:, i] * z[:, j] for i, j in bonds), z.sum(1)

    def run(k, tilt, sweeps, seed):
        logpsi = k * zz + tilt * m
        e = -zz - 3.05 * sum(np.exp(logpsi[s ^ (1 << i)] - logpsi) for i in range(16))
        p = np.exp(2 * (logpsi - logpsi.max()))
        rng = np.random.default_rng(seed)
        nc, burn = SC.SECOND["spin_chains"], 400
        x, out = rng.integers(0, 1 << 16, nc), []
        for t in range(1, 16 * (burn + 64 * sweeps) + 1):
            q = x ^ (1 << rng.integers(0, 16, nc))
            x = np.where(rng.random(nc) < np.exp(np.minimum(2 * (logpsi[q] - logpsi[x]), 0)), q, x)
            if t > 16 * burn and (t - 16 * burn) % (16 * sweeps) == 0:
                out.append(x)
        x = np.array(out).T
        d = diagnose(e[x], logpsi[x])
        return next(g.status for g in d.gates if g.name == "rhat"), d, (p * e).sum() / p.sum()
    status, d, exact = run(0.2, 0.0, SC.SECOND_SWEEPS, 1)
    assert status != "fail" and abs(d.mean - exact) < 4 * d.sigma
    assert run(0.2, 0.0, 1, 2)[0] == "fail"
    assert run(0.5, 0.02, 1, 3)[0] == run(0.5, 0.02, SC.SECOND_SWEEPS, 4)[0] == "fail"
