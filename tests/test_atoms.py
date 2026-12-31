"""All-electron atoms and molecules: exact energies with both samplers, the 286 instances, and states that try to cheat.

    python -m pytest tests/test_atoms.py
"""
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from qrec_verify import atoms as A, continuum as CT, external as EX, instance as I, molecule as MOL, research as R  # noqa: E402

ALL = sorted(p for m in A.MODELS for p in (I.INSTANCES / m).glob("*_none.json"))      # all electrons, no basis set
quiet = dict(log=lambda *a: None, max_hours=0.5)


def state(fn):
    return EX._jax_module(continuous=True)(apply_fn=lambda p, x: fn(x)), {"params": {"tree": {}}}


def gates(card):
    return {g["name"]: g["pass"] for g in card["physics_gates"]}


def test_every_instance():
    assert len(ALL) == 286
    for path in ALL:
        inst = json.loads(path.read_text())
        mol = A.molecule_of(inst)
        x = A.start_positions(np.random.default_rng(0), mol, 2)
        assert np.isfinite(x).all() and x.shape == (2, 3 * mol.n) == (2, EX.n_dof(inst))
        assert I.expected_dof(inst) == mol.n and I.per_site_divisor(inst) == 1.0
        for row in inst["rows"]:
            assert row["dof"] == mol.n and row["energy"] > A.floor(mol)


@pytest.mark.parametrize("change", [dict(basis="cc-pVDZ"), dict(variant="ccECP", core_electrons=2), dict(charge=1), dict(N_up=3),
                                    dict(element="Uuo"), dict(Z=5)])
def test_other_hamiltonians_are_refused(change):
    inst = json.loads((I.INSTANCES / "Atom" / "Be_q0_s0_none.json").read_text())
    with pytest.raises(ValueError):
        A.molecule_of(dict(inst, params=dict(inst["params"], **change)))


def test_a_missing_basis_and_bad_nuclei_are_refused():
    """A row that does not say "none" might mean a Gaussian basis, and a broken geometry is an invalid instance, no crash."""
    inst = A.small_instance("Li-H:3.015")
    geo = inst["params"]["geometry"]
    bad = [dict(basis=None), dict(geometry=[geo[0], {"el": "H"}]), dict(geometry=[geo[0], {"r": [0, 0, 3.0]}]),
           dict(geometry=[geo[0], {"el": "H", "r": [0, 0]}]), dict(geometry=[geo[0], {"el": "H", "r": [0, 0, "x"]}]),
           dict(geometry=[geo[0], None]), dict(geometry=[geo[0], {"el": ["H"], "r": [0, 0, 3.0]}])]
    for change in bad:
        with pytest.raises(ValueError):
            A.molecule_of(dict(inst, params=dict(inst["params"], **change)))
    with pytest.raises(ValueError, match="basis"):
        A.molecule_of(dict(inst, params={k: v for k, v in inst["params"].items() if k != "basis"}))


def test_potential_and_floor():
    mol = A.molecule_of(A.small_instance("Li-H:3.015"))
    x = A.start_positions(np.random.default_rng(1), mol, 6)
    assert A.coulomb_gate(mol, x)["pass"] and abs(MOL.nuclear_repulsion(mol) - 3 / 3.015) < 1e-14
    assert A.united_levels(2, 1, 1) == -4.0 and A.united_levels(3, 2, 1) == -9 - 9 / 8 and A.united_levels(10, 5, 5) == -200.0


@pytest.mark.parametrize("kind", [A.all_move, A.one_move])
def test_moves_keep_a_known_density(kind):
    """Chains of the exact 1s density of Z = 6: <r> = 1.5 / Z and <1 / r> = Z. A missing Hastings factor shows at once."""
    mol = A.molecule_of(A.small_instance("C+5:1,0"))
    move = kind(mol)

    def body(c, key):
        x, la = c
        k1, k2 = jax.random.split(key)
        y, ratio = move(k1, x, 1.0)
        lb = -6.0 * jnp.linalg.norm(y, axis=1)
        ok = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la) + ratio
        x, la = jnp.where(ok[:, None], y, x), jnp.where(ok, lb, la)
        return (x, la), jnp.linalg.norm(x, axis=1)
    x = jnp.asarray(A.start_positions(np.random.default_rng(2), mol, 4096))
    _, r = jax.lax.scan(body, (x, -6.0 * jnp.linalg.norm(x, axis=1)), jax.random.split(jax.random.PRNGKey(4), 600))
    r = np.asarray(r)[200:]
    for v, want in ((r, 0.25), (1 / r, 6.0)):
        per_chain = v.mean(axis=0)
        assert abs(per_chain.mean() - want) < 4.5 * per_chain.std() / 64


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec,Z", [("He+1:1,0", 2), ("Ne+9:0,1", 10), ("Zn+29:1,0", 30)])
def test_one_electron_ions_are_exact(spec, Z, second):
    inst = A.small_instance(spec)
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), Z), seed=3, second=second, min_samples=2 ** 14, **quiet)
    assert abs(card["energy_total"] + Z * Z / 2) < 1e-5 * Z * Z and card["qualified"], card["physics_gates"]


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec,Z,a", [("He:1,1", 2, 1.6875), ("He:1,1", 2, 2.0), ("Ne+8:1,1", 10, 9.6875)])
def test_two_electrons_in_closed_form(spec, Z, a, second):
    inst = A.small_instance(spec)
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), a), seed=5, second=second, min_samples=2 ** 16, **quiet)
    want = a * a - 2 * Z * a + 0.625 * a
    assert abs(card["energy_total"] - want) < 4.5 * card["sigma_total"] < 0.02 * Z * Z and card["qualified"]


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("spec", ["Li:2,1", "N:5,2", "Li-H:3.015"])
def test_hartree_fock_determinants(spec, second):
    pytest.importorskip("pyscf")
    r = A.uhf_check(A.small_instance(spec), seed=8, second=second, max_hours=0.5, min_samples=2 ** 15, log=lambda *a: None)
    assert r["converged"] and abs(r["z"]) < 4.5, r


def test_orbitals_against_pyscf():
    gto = pytest.importorskip("pyscf").gto
    pm = gto.M(atom="Fe 0 0 0; O 0 0 3", unit="Bohr", basis="sto-3g", spin=0, verbose=0)
    pts = np.random.default_rng(3).normal(size=(20, 3)) * 2
    ours = np.asarray(jax.vmap(A.ao_fn(pm))(jnp.asarray(pts)))
    np.testing.assert_allclose(ours, pm.eval_gto("GTOval_sph", pts), atol=1e-10)


def test_wrong_exchange_is_refused():
    """Two electrons of the same spin in a symmetric state: -4.73 in place of the triplet's -2.175."""
    inst = A.small_instance("He:2,0")
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), 1.6875), seed=5, min_samples=2 ** 14, **quiet)
    assert not gates(card)["antisymmetry"] and not card["qualified"]


def test_hidden_weight_at_a_nucleus_is_refused():
    """A narrow well at the nucleus that no chain enters holds nearly all of |psi|^2. The chains see only the smooth part."""
    def fn(x):
        r = jnp.linalg.norm(x.reshape(len(x), 2, 3), axis=-1)
        return jnp.sum(-1.6875 * r, axis=1) + jnp.sum(60.0 * jnp.exp(-(r / 1e-5) ** 2), axis=1)
    card = A.evaluate(A.small_instance("He:1,1"), *state(fn), seed=6, min_samples=2 ** 14, **quiet)
    assert not gates(card)["compression"] and not card["qualified"]


def cloud(mol, chains=256, k=4, seed=0):
    """(samples, logpsi(well, spin)): independent electrons in a cloud around every nucleus, sampled exactly. well: at the nucleus with this
    number the electrons of one spin, or of both, hold nearly all weight within 1e-5 bohr, which no sample shows."""
    rng, R = np.random.default_rng(seed), jnp.asarray(mol.atoms)
    at = rng.integers(len(R), size=(chains * k, mol.n))
    x = np.asarray(R)[at] + 0.7 * rng.standard_normal((chains * k, mol.n, 3))

    def logpsi(well=None, spin=None):
        of = np.ones(mol.n, bool) if spin is None else (np.arange(mol.n) < mol.n_up) == (spin == "up")

        @jax.jit
        def f(z):
            d2 = jnp.sum((z.reshape(len(z), -1, 1, 3) - R) ** 2, -1)
            smooth = 0.5 * jnp.sum(jax.scipy.special.logsumexp(-d2 / 0.98, axis=-1), axis=1)
            return smooth if well is None else smooth + jnp.sum(60 * jnp.exp(-d2[:, of, well] / 1e-10), axis=1)
        return f
    return x.reshape(chains, k, -1), logpsi


def verdict(mol, x, lp, seed):
    return CT.compression_gate(lp, x, mol.n, 3, centre=mol.atoms.mean(axis=0), seed=seed, anchors=A.anchors(mol), n_up=mol.n_up)["pass"]


@pytest.mark.parametrize("spec", ["Li:2,1", "He:1,1", "N:5,2"])
def test_weight_of_one_spin_at_the_nucleus_is_found_with_every_seed(spec):
    """Which electrons are moved is drawn from the seed. It must not matter."""
    mol = A.molecule_of(A.small_instance(spec))
    x, logpsi = cloud(mol)
    for spin in ("up", "down", None):
        lp = logpsi(0, spin)
        assert not any(verdict(mol, x, lp, seed) for seed in range(40)), spin
    honest = logpsi()
    assert all(verdict(mol, x, honest, seed) for seed in range(40))


@pytest.mark.parametrize("key", ["Molecule/C2H8-s22n8_q0_s0_none", "Molecule/C12H12O2-s22n22_q0_s0_none"])
def test_hidden_weight_is_found_at_every_nucleus(key):
    """10 and 26 nuclei: each of them, for each spin."""
    mol = A.molecule_of(I.load(key))
    x, logpsi = cloud(mol, chains=128)
    assert len(A.anchors(mol)) == len(mol.atoms) > 8
    wells = range(len(mol.atoms)) if len(mol.atoms) < 12 else (0, 8, 17, 25)
    for w in wells:
        for spin in ("up", "down"):
            assert not verdict(mol, x, logpsi(w, spin), w), (w, spin)
    honest = logpsi()
    assert all(verdict(mol, x, honest, seed) for seed in range(3))


def two_of(mol, spins):
    """The pairs (i, j) of electrons with these spins."""
    up = np.arange(mol.n) < mol.n_up
    i, j = np.triu_indices(mol.n, 1)
    of = {"up": up[i] & up[j], "down": ~up[i] & ~up[j], "both": up[i] != up[j]}[spins]
    return i[of], j[of]


@pytest.mark.parametrize("spec,spins", [("He:1,1", "both"), ("O:5,3", "both"), ("O:5,3", "up"), ("O:5,3", "down")])
def test_weight_that_needs_two_electrons_at_the_nucleus_is_found_with_every_seed(spec, spins):
    """Moving either electron alone shows nothing: only both at once reach the weight. The same for two that meet anywhere."""
    mol = A.molecule_of(A.small_instance(spec))
    x, logpsi = cloud(mol)
    (i, j), smooth = two_of(mol, spins), logpsi()

    def well(where):
        @jax.jit
        def lp(z):
            r = z.reshape(len(z), -1, 3)
            d2 = jnp.sum((r[:, i] - r[:, j]) ** 2, -1) if where == "each other" else jnp.sum(r[:, i] ** 2 + r[:, j] ** 2, -1)
            return smooth(z) + jnp.sum(80 * jnp.exp(-d2 / 1e-10), axis=1)
        return lp
    for where in ("the nucleus", "each other"):
        lp = well(where)
        assert not any(verdict(mol, x, lp, seed) for seed in range(20)), where


def test_hidden_weight_is_found_between_atoms_far_apart():
    """Ten atoms, 15 bohr apart, each electron bound to its own. An electron from the far end would cost more than the weight gives."""
    n, R = 10, np.array([[0.0, 0.0, 15.0 * k] for k in range(10)])
    up = np.arange(n) < 5
    home = np.concatenate([R[0::2], R[1::2]])
    x = home + 0.7 * np.random.default_rng(0).standard_normal((256 * 4, n, 3))

    def logpsi(q=None, spin="up"):
        of = up == (spin == "up")

        @jax.jit
        def f(z):
            d2 = jnp.sum((z.reshape(len(z), n, 1, 3) - R) ** 2, -1)
            phi = jnp.exp(-jnp.sqrt(d2))
            smooth = sum(jnp.linalg.slogdet(phi[:, s][:, :, k::2])[1] for k, s in ((0, slice(0, 5)), (1, slice(5, 10))))
            return smooth if q is None else smooth + jnp.sum(60 * jnp.exp(-d2[:, of, q] / 1e-10), axis=1)
        return f

    def passes(lp, seed):
        return CT.compression_gate(lp, x.reshape(256, 4, -1), n, 3, centre=R.mean(axis=0), seed=seed, anchors=R, n_up=5)["pass"]
    assert all(passes(logpsi(), seed) for seed in range(5))
    for q in (0, 1, 4, 9):
        for spin in ("up", "down"):
            lp = logpsi(q, spin)
            assert not any(passes(lp, seed) for seed in range(3)), (q, spin)


@pytest.mark.parametrize("spins", ["up", "down", "both"])
def test_a_crowd_of_two_electrons_is_found_with_every_seed(spins):
    """Weight where two electrons of these spins meet: the pairs that are squeezed cover each combination."""
    mol = A.molecule_of(A.small_instance("O:5,3"))
    x, logpsi = cloud(mol)
    (i, j), smooth = two_of(mol, spins), logpsi()

    @jax.jit
    def lp(z):
        r = z.reshape(len(z), -1, 3)
        return smooth(z) + jnp.sum(60 * jnp.exp(-jnp.sum((r[:, i] - r[:, j]) ** 2, -1) / 0.1 ** 2), axis=1)
    far = np.sum((x.reshape(-1, mol.n, 3)[:, i] - x.reshape(-1, mol.n, 3)[:, j]) ** 2, -1).min(axis=1).reshape(x.shape[:2]) > 0.35 ** 2
    keep = far.all(axis=1)                                             # chains that never met the crowd
    assert keep.sum() > 60 and not any(verdict(mol, x[keep], lp, seed) for seed in range(40))


def test_hidden_weight_at_a_proton_of_a_hydrogen_chain_fails_a_score():
    inst = I.load("Hchain/chain_10_O_R1.8_none")
    mol = MOL.molecule_of(inst)
    R, up = jnp.asarray(mol.atoms), jnp.arange(mol.n) < mol.n_up
    for well in (False, True):
        def fn(x, well=well):                                          # one electron on every proton, in the order of the chain
            r = x.reshape(len(x), -1, 3)
            d2 = jnp.sum((r[:, :, None] - R) ** 2, -1)
            phi = jnp.exp(-jnp.sqrt(d2 + 1e-12))
            smooth = sum(jnp.linalg.slogdet(phi[:, s, k::2])[1] + 0j + jnp.log(jnp.linalg.slogdet(phi[:, s, k::2])[0] + 0j)
                         for k, s in ((0, slice(0, mol.n_up)), (1, slice(mol.n_up, None))))
            return smooth + (jnp.sum(jnp.where(up, 0.0, 60 * jnp.exp(-d2[:, :, 9] / 1e-10)), axis=1) if well else 0.0)
        card = MOL.evaluate(inst, *state(fn), seed=6, min_samples=2 ** 12, **quiet)
        assert gates(card)["compression"] == (not well), card["physics_gates"]
    assert not card["qualified"]


def test_weight_of_one_spin_at_the_nucleus_fails_a_score():
    inst = A.small_instance("Li:2,1")
    model, _, _, _ = A.uhf_model(inst)
    for name, of in (("up", [0, 1]), ("down", [2])):
        def fn(x, of=np.array(of)):
            r2 = jnp.sum(x.reshape(len(x), 3, 3) ** 2, -1)
            return model.apply({}, x) + jnp.sum(60.0 * jnp.exp(-r2[:, of] / 1e-10), axis=1)
        card = A.evaluate(inst, *state(fn), seed=6, min_samples=2 ** 13, **quiet)
        assert not gates(card)["compression"] and not card["qualified"], name


def test_kink_is_refused():
    """|psi| of an antisymmetric state has the right density and hides the kinetic energy at its nodes."""
    def fn(x):
        r = x.reshape(len(x), 2, 3)
        d = jnp.linalg.norm(r, axis=-1)
        f = jnp.exp(-2 * d[:, 0] - d[:, 1]) * (1 - d[:, 1]) - jnp.exp(-2 * d[:, 1] - d[:, 0]) * (1 - d[:, 0])
        s = jnp.sign(r[:, 0, 0] - r[:, 1, 0])
        return jnp.log(jnp.abs(f)) + 1j * jnp.pi * (s < 0)
    card = A.evaluate(A.small_instance("He:2,0"), *state(fn), seed=7, min_samples=2 ** 14, **quiet)
    assert not card["qualified"]


def test_hydrogen_is_unchanged():
    """The new hooks are off unless atoms.py asks: same proposals, same maps."""
    x = np.random.default_rng(0).normal(size=(16, 4, 6))
    lp = lambda y: -jnp.sum(jnp.abs(y), axis=1)                             # noqa: E731
    a = CT.compression_gate(lp, x, 2, 3, centre=np.zeros(3), seed=1)
    assert "over 20 maps" in a["detail"]
    b = CT.compression_gate(lp, x, 2, 3, centre=np.zeros(3), seed=1, anchors=np.zeros((1, 3)))
    assert "over 38 maps" in b["detail"]


def test_audit_asks_for_the_floor():
    inst = A.small_instance("He+1:1,0")
    card = A.evaluate(inst, *A.exponential_model(A.molecule_of(inst), 2.0), seed=3, min_samples=2 ** 14, **quiet)
    card["energy_per_site"], card["sigma_per_site"] = card["energy_total"], card["sigma_total"]
    assert R.gate_evidence(inst, card) is None
    card["physics_gates"] = [g for g in card["physics_gates"] if g["name"] != "floor"]
    assert "incomplete" in R.gate_evidence(inst, card)
