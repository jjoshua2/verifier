"""Agreement tests are screens. They must not create eligible scores."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qrec_verify import compare, continuum as C, molecule as M


@pytest.mark.parametrize("dim,lattice,nup,ndn,rs", [(2,"square",5,5,30), (3,"fcc",5,2,10)])
def test_periodic_kinetic_and_gradient(dim, lattice, nup, ndn, rs):
    # A complex determinant samples phase wraps. Its exact kinetic energy is constant.
    cell = C.make_cell(dim, lattice, nup, ndn, rs, twist=[0.25]*dim)
    x = np.random.default_rng(1431).uniform(size=(8,cell.n,dim)) @ cell.A
    with jax.enable_x64():
        lp = C.logpsi_fn(C.slater_model(cell), {})
        x = jnp.asarray(x.reshape(len(x),-1))
        got, grad = jax.jit(compare.heg_stencil(lp, 4*C.fd_step(cell)))(x)
        exact = C.hf_energy(cell)["kinetic_per_electron"] * cell.n
        ref = jax.jit(lambda q: M.kinetic_parts_batched(lp,x.shape[1],"revrev")(q)[1])(x)
    np.testing.assert_allclose(got, exact, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(grad, ref, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("screen", [False, True])
def test_checks_full_energy_and_positive_gradient_norm_separately(tmp_path, screen):
    inst = dict(instance_id="test", model="HEG2D", lattice="square", n_sites=2, boundary="P",
                params=dict(N_up=1, N_dn=1, rs=3., twist="Gamma"))
    cell = C.cell_from_instance(inst)
    k = np.array([-.5, .2, .04, .7])
    state = SimpleNamespace(model=SimpleNamespace(apply=lambda p, y: 1j*(y @ jnp.asarray(k))),variables={})
    x = np.random.default_rng(5).normal(size=(5,4))
    kin = np.full(len(x), .5*k@k)
    with jax.enable_x64():
        pot = np.asarray(jax.vmap(C.Ewald.build(cell.A).energy_fn(2))(x))
        candidate = dict(logpsi=1j*(x @ k), kinetic=kin, t_grad=kin.copy(), eloc=pot+kin)
        def check():
            np.savez(tmp_path/"c.npz", x=x, **candidate)
            return compare.replay(inst, state, tmp_path/"c.npz", atol=1e-7, rtol=0, chunk=3,
                                  heg_fd_screen=screen)
        out = check()
        assert out["pass"] and out["diagnostic_only"]
        assert out["kinetic_reference"] == ("fd4_screen" if screen else "revrev")
        if screen:
            assert not out["autodiff_checked"] and not out["qualified"]
        for name in ("eloc", "t_grad", "kinetic"):
            candidate[name][-1] += .001
            report = check()
            assert not report["pass"]
            fault = report["checks"][name]
            assert fault["index"] == 4
            assert fault["mean_real"] == pytest.approx(.0002,abs=1e-8)
            assert fault["rms"] == pytest.approx(.001/np.sqrt(5),abs=1e-8)
            candidate[name][-1] -= .001
        del candidate["kinetic"]
        with pytest.raises(ValueError,match="kinetic"):
            check()


def test_finite_difference_screen_rejects_other_models(tmp_path):
    path = tmp_path/"c.npz"
    np.savez(path, x=np.ones((2,4)), logpsi=np.zeros(2))
    with pytest.raises(ValueError,match="HEG fixture"):
        compare.replay(dict(model="J1J2",n_sites=4), None, path, atol=1e-7, rtol=0, heg_fd_screen=True)


def test_largest_error_can_pass_while_a_smaller_error_fails():
    ref = dict(logpsi=np.zeros(3), kinetic=np.array([100., .01, .1]))
    got = dict(logpsi=np.zeros(3), kinetic=ref["kinetic"] + [1.e-4, 2.e-5, 3.e-5])
    r = compare.compare(ref, got, atol=1e-6, rtol=1e-5)
    k = r["checks"]["kinetic"]
    assert not r["pass"] and k["index"] == 0
    assert k["failed_count"] == 2 and k["failed_indices"] == [1, 2]
    assert k["worst_failure"]["index"] == 2
    assert k["worst_failure"]["limit"] == pytest.approx(2e-6)


def test_overflowed_tolerance_does_not_pass():
    ref = dict(logpsi=np.zeros(1), kinetic=np.array([1e308]))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite"):
        compare.compare(ref, ref, atol=0, rtol=10)
