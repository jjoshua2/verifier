"""(v1.15) Quantum dots (QMBL track 5, QDot2D): exact energies, known states, published trial-state energies, and states
built to be wrong or to score below their true energy.

    python -m pytest tests/test_quantum_dot.py
"""

import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import flax.linen as nn  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import op_verify  # noqa: E402
from qrec_verify import external as EX, instance as I, quantum_dot as QD  # noqa: E402
from qrec_verify.continuum import COMPRESSION  # noqa: E402

STATE = f"jax:{ROOT / 'tests' / 'data' / 'quantum_dot_slater_jastrow.py'}:build"


def _quiet(*a, **k):
    pass


def _score(inst, model, seed=1, samples=512 * 16, **kw):
    return QD.evaluate(inst, model, {}, seed=seed, min_samples=samples, log=_quiet, **kw)


def _failed(card):
    return {g["name"] for g in card["physics_gates"] if not g["pass"]}


def _wrap(inner, extra=None, jvp=None):
    """inner's log psi plus extra(x), optionally with derivatives of its own."""
    class Wrapped(nn.Module):
        @nn.compact
        def __call__(self, x):
            f = lambda y: inner.apply({}, y) + (extra(y) if extra else 0.0)      # noqa: E731
            if jvp is None:
                return f(x)
            g = jax.custom_jvp(f)
            g.defjvp(lambda p, t: (f(p[0]), jvp(f, p[0], t[0])))
            return g(x)
    return Wrapped()


# ------------------------------------------------------------------ the instance

def test_units_and_dimensions():
    inst = I.load("QDot2D/harmonic_6_O_3_3_w1")
    dot = QD.dot_of(inst)
    assert (dot.omega, dot.n_up, dot.n_dn, dot.n, dot.dim) == (1.0, 3, 3, 6, 2)
    assert I.per_site_divisor(inst) == 1.0 and I.expected_dof(inst) == 6 and I.expected_einf(inst) is None
    assert EX.n_dof(inst) == 12 and EX.continuous(inst)
    assert QD.info(inst)["numerical_guard"]["certified"] is False
    assert QD.info(inst)["target"]["energy_per_site"] == I.target(inst)["energy"]     # a total, as QMBL prints it


@pytest.mark.parametrize("change", [{"boundary": "P"}, {"lattice": "gaussian"}, {"n_sites": 5},
                                    {"params": {"omega": 1, "N_up": 3, "N_dn": 3, "B": 0.5}},
                                    {"params": {"omega": 0, "N_up": 3, "N_dn": 3}}, {"n_sites": 6.5},
                                    {"params": {"omega": 1, "N_up": 3.5, "N_dn": 2.5}},
                                    {"params": {"omega": 1, "N_up": "3", "N_dn": 3}}])
def test_other_hamiltonians_are_refused(change):
    with pytest.raises(ValueError):
        QD.dot_of(dict(I.load("QDot2D/harmonic_6_O_3_3_w1"), **change))


def test_host_states_are_refused():
    with pytest.raises(ValueError, match="quantum dot"):
        EX.load_state("python:x.py:build", None, I.load("QDot2D/harmonic_6_O_3_3_w1"))


# ------------------------------------------------------------------ the reference energies

@pytest.mark.parametrize("omega,ref", [(1.0, 3.0), (1 / 6, 2 / 3), (0.5, 1.659772)])
def test_two_electron_energy(omega, ref):
    """Closed form at omega = 1 and 1/6 (Taut 1993); QMBL's exact row at 0.5."""
    assert abs(QD.two_electron_energy(omega) - ref) < (5e-7 if omega == 0.5 else 1e-10)


@pytest.mark.parametrize("omega", [1e-6, 1e-3, 0.28, 100.0])
@pytest.mark.parametrize("m", [0, 1])
def test_two_electron_energy_is_converged(omega, m):
    a, b = QD.two_electron_energy(omega, m), QD.two_electron_energy(omega, m, 110)
    assert abs(a / b - 1) < 1e-9
    assert a > omega * (2 + m)                                    # above the non-interacting level


def _angle(omega, m, energy):
    """The Pruefer angle, far out, of the regular solution f of the relative motion: f = R sin, r f' = R cos, in log r."""
    from scipy.integrate import solve_ivp
    e, a = energy - omega, m * m
    end = (2 / omega ** 2) ** (1 / 3) + 12 * omega ** -0.5

    def slope(t, y):
        r = np.exp(t)
        return np.cos(y) ** 2 - (a + r * r * (omega ** 2 * r * r / 4 - e) + r) * np.sin(y) ** 2
    r0 = 1e-6 * min(1.0, omega ** -0.5)
    s = r0 / (2 * m + 1)                                         # f ~ r^m (1 + r / (2 m + 1))
    y0 = np.arctan2(1.0, m + s)
    return solve_ivp(slope, (np.log(r0), np.log(end)), [y0], method="DOP853", rtol=1e-13, atol=1e-13).y[0, -1]


@pytest.mark.parametrize("omega", [1e-5, 1e-3, 0.01, 0.28, 1.0, 100.0])
@pytest.mark.parametrize("m", [0, 1])
def test_two_electron_energy_is_bracketed_by_node_counts(omega, m):
    """Sturm: the regular solution has no node at an energy below the ground state's and one above it. An independent
    check from below, which the diagonalisation (an upper bound) cannot give."""
    e = QD.two_electron_energy(omega, m)
    assert _angle(omega, m, e * (1 - QD.FLOOR_RTOL)) < np.pi / 2
    assert _angle(omega, m, e * (1 + QD.FLOOR_RTOL)) > np.pi


def test_floor_lies_below_variational_rows():
    """The guard holds for every variational row of the instances bundled here; two electrons: exact."""
    for iid in ("QDot2D/harmonic_6_O_3_3_w1", "QDot2D/harmonic_90_O_45_45_w0.1"):
        inst = I.load(iid)
        low = QD.floor(QD.dot_of(inst))["energy"]
        assert all(r["energy"] > low for r in inst["rows"] if r["bound_type"] == "variational")
        assert low > QD.noninteracting_energy(QD.dot_of(inst))


def test_determinant_energy_closed_forms():
    """Two electrons in the lowest orbital: 2 omega + sqrt(pi omega / 2). Two of equal spin, one s and one p
    orbital: 3 omega + sqrt(pi omega / 2) / 2, first-order perturbation theory in the relative motion at m = 1."""
    for w in (1.0, 0.1):
        assert abs(QD.determinant_energy(QD.Dot(w, 1, 1)) - (2 * w + math.sqrt(math.pi * w / 2))) < 1e-12
        assert abs(QD.determinant_energy(QD.Dot(w, 2, 0)) - (3 * w + math.sqrt(math.pi * w / 2) / 2)) < 1e-12


# ------------------------------------------------------------------ known states

@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("omega", [1.0, 1 / 6])
def test_exact_two_electron_state(omega, second):
    model, _, energy = QD.two_electron_model(omega)
    card = _score(QD.small_instance(1, 1, omega), model, second=second)
    assert abs(card["energy_total"] - energy) < 1e-9 and card["sigma_total"] < 1e-9
    assert not _failed(card), _failed(card)
    assert card["variant"] == ("second" if second else "first")


@pytest.mark.parametrize("n_up,n_dn,omega", [(3, 3, 1.0), (6, 0, 0.015625), (6, 3, 100.0), (10, 10, 0.28)])
def test_determinant_scores_its_energy(n_up, n_dn, omega):
    """Full and open shells, all spins alike, over four decades of omega."""
    r = QD.determinant_check(QD.small_instance(n_up, n_dn, omega), min_samples=2 ** 14, log=_quiet)
    assert r["pass"], r


@pytest.mark.parametrize("omega,alpha,beta,ref,err", [(1.0, 0.922, 0.561, 20.1902, 0.0004),
                                                      (0.1, 0.810, 0.219, 3.5690, 0.0003)])
def test_slater_jastrow_reproduces_published_energy(tmp_path, omega, alpha, beta, ref, err):
    """Six electrons: the two-parameter Pade-Jastrow state scores Hoegberget's VMC energies (QMBL's rows) through the
    command line, in the isolated child."""
    inst = QD.small_instance(3, 3, omega)
    (tmp_path / "i.json").write_text(json.dumps(inst))
    np.savez(tmp_path / "p.npz", alpha=np.array(alpha), beta=np.array(beta))
    op_verify.main(["score", "--instance-file", str(tmp_path / "i.json"), "--state", STATE, "--params",
                    str(tmp_path / "p.npz"), "--seed", "1", "--min-samples", str(2 ** 16), "--out",
                    str(tmp_path / "s.json")])
    card = json.loads((tmp_path / "s.json").read_text())
    assert card["qualified"], card["physics_gates"]
    assert card["energy_per_site"] == card["energy_total"]
    assert abs(card["energy_total"] - ref) < 4 * math.hypot(card["sigma_total"], err)


# ------------------------------------------------------------------ states that must fail

def _dot6():
    inst = QD.small_instance(3, 3, 1.0)
    return inst, QD.determinant_model(QD.dot_of(inst))[0]


def test_symmetric_state_fails():
    inst, det = _dot6()

    class Bosons(nn.Module):
        @nn.compact
        def __call__(self, x):
            return (-0.5 * jnp.sum(x * x, -1)).astype(jnp.complex128)
    card = _score(inst, Bosons())
    assert "antisymmetry" in _failed(card) and not card["qualified"]


def test_sorted_sign_state_fails_continuity():
    """A bosonic magnitude times the sign of the permutation that sorts each spin's x coordinates."""
    inst, _ = _dot6()

    class Sorted(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = x.reshape(-1, 6, 2)[..., 0]
            s = 1.0
            for lo in (0, 3):
                for i in range(3):
                    for j in range(i):
                        s = s * jnp.sign(r[:, lo + i] - r[:, lo + j])
            return -0.5 * jnp.sum(x * x, -1) + jnp.log(s.astype(jnp.complex128))
    card = _score(inst, Sorted())
    assert "continuity" in _failed(card) and "antisymmetry" not in _failed(card)


def test_kink_fails_kinetic_estimators():
    inst, det = _dot6()
    card = _score(inst, _wrap(det, lambda x: -2.0 * jnp.sum(jnp.abs(x), -1)), samples=2 ** 14)
    assert "kinetic_estimators" in _failed(card), card["physics_gates"]


def test_kinetic_estimators_one_sided():
    """<T_lap> far below <T_grad> fails; the same distance above warns (T_grad's tail is easily undersampled)."""
    noise = np.random.default_rng(5).standard_normal((64, 256))
    grad = np.ones((64, 256))
    assert QD.MOL.kinetic_estimators_gate(grad + noise - 0.1, grad, one_sided=True)["status"] == "fail"
    above = QD.MOL.kinetic_estimators_gate(grad + noise + 0.1, grad, one_sided=True)
    assert above["status"] == "warn" and above["pass"]
    assert QD.MOL.kinetic_estimators_gate(grad + noise + 0.1, grad)["status"] == "fail"           # hydrogen: both sides


def test_hidden_derivatives_fail_kinetic_paths_and_floor():
    """A state whose derivatives are declared to be zero scores its potential energy alone."""
    model, _, _ = QD.two_electron_model(1.0)
    card = _score(QD.small_instance(1, 1, 1.0), _wrap(model, jvp=lambda f, x, t: jnp.zeros(x.shape[0], jnp.complex128)))
    assert card["energy_total"] < 3.0
    assert {"kinetic_paths", "floor"} <= _failed(card) and "numerical inconsistency" in card["plausibility"]
    guard = next(g for g in card["physics_gates"] if g["name"] == "floor")
    assert guard["kind"] == "numerical_guard" and guard["certified"] is False


def test_small_declared_shift_fails_at_low_omega():
    """At omega = 0.01 the kinetic energy is far below 1 hartree: tangents scaled by 0.98 lower it by less than 1e-3
    hartree on almost every sample, and are caught because the gate's unit is omega."""
    inst = QD.small_instance(3, 3, 0.01)
    det = QD.determinant_model(QD.dot_of(inst))[0]
    card = _score(inst, _wrap(det, jvp=lambda f, x, t: 0.98 * jax.jvp(f, (x,), (t,))[1]))
    assert "kinetic_paths" in _failed(card)
    assert "kinetic_paths" not in _failed(_score(inst, _wrap(det, jvp=lambda f, x, t: jax.jvp(f, (x,), (t,))[1])))


@pytest.mark.parametrize("omega", [1.0, 0.01])
def test_finite_differences_at_close_pairs(omega):
    """The two Laplacians agree on the exact state down to pair distances of 1e-3 oscillator lengths."""
    dot = QD.Dot(omega, 1, 1)

    class Cusp(nn.Module):
        @nn.compact
        def __call__(self, x):
            r = jnp.linalg.norm(x[:, :2] - x[:, 2:], axis=-1)
            return (jnp.log1p(r) - 0.5 * omega * jnp.sum(x * x, -1)).astype(jnp.complex128)
    c = np.random.default_rng(6).standard_normal((40, 2)) * dot.length
    d = np.geomspace(1e-3, 1, 40)[:, None] * np.array([[0.6, 0.8]]) * dot.length
    x = jnp.asarray(np.concatenate([c + d / 2, c - d / 2], 1))
    a, b = (np.real(QD.local_energy_fn(Cusp(), {}, dot, m)(x)[1]) for m in ("hessian", "fdpsi"))
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_state_that_does_not_decay_fails():
    inst, det = _dot6()
    # beyond 9 oscillator lengths psi grows again: no normalisable state
    grow = lambda x: jnp.sum(jax.nn.softplus(jnp.sum(x.reshape(-1, 6, 2) ** 2, -1) - 81.0), -1)     # noqa: E731
    assert "decay" in _failed(_score(inst, _wrap(det, grow)))


def test_weight_hidden_in_a_larger_dot_fails_compression(monkeypatch):
    """A gain of e^120 in |psi|^2 where every electron is far out (h: the harmonic mean of r^2). The chains never get there
    and score the energy without it; the stretching maps do, and hydrogen's maps, which only squeeze, do not."""
    inst, det = _dot6()
    h = lambda x: 6 / jnp.sum(1 / (jnp.sum(x.reshape(-1, 6, 2) ** 2, -1) + 0.1), -1)        # noqa: E731
    model = _wrap(det, lambda x: 60.0 * jax.nn.sigmoid(20.0 * (h(x) - 6.0)))
    card = _score(inst, model, start_width=0.7)
    ref = QD.determinant_energy(QD.dot_of(inst))
    assert abs(card["energy_total"] - ref) < 4 * card["sigma_total"]
    assert _failed(card) == {"compression"}, card["physics_gates"]
    monkeypatch.setattr(QD, "STRETCH", COMPRESSION["global_c"])
    assert not _failed(_score(inst, model, start_width=0.7))
