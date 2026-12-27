"""Advisories must never replace or relax a physics gate."""
import json
from itertools import product

import numpy as np
import pytest

from qrec_verify import continuum as C, heg_diagnostics as D, molecule as M


def fixture(cell, chains=8, draws=16):
    r = np.random.default_rng(50).uniform(size=(chains, draws, cell.n, cell.dim)) @ cell.A
    return r.reshape(chains, draws, -1)


def test_cancelling_error_is_visible_without_changing_pass():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    cell = C.make_cell(2, "square", 5, 5, 10)
    x = fixture(cell).reshape(-1, cell.n*cell.dim)
    stored = np.tile([-1., 1.], len(x)//2) * cell.n * 1e-6
    def other(method):
        return lambda x: (None, jnp.zeros(len(x)), None)
    def gate(capture):
        return M.kinetic_paths(other, x, ("revrev", "fdpsi"), recorded=stored, sigma=1e-6, capture=capture)
    capture = {}
    g = gate(capture)
    assert g == gate(None) and g["pass"]
    calls = []
    def followup(xs):
        calls.append(len(xs))
        return np.zeros(len(xs))
    out = D.kinetic_report(cell, x, np.arange(len(x)), stored, **capture, followup=followup)
    r = out["comparisons"]["recorded_vs_independent"]
    assert r["rms"] == pytest.approx(1.) and r["mean_real"] == 0.
    assert out["alerts"] == ["recorded_vs_independent", "recorded_vs_fresh"]
    assert calls == [D.MAX_FOLLOWUP]
    assert out["followup"]["comparisons"]["fresh"]["rms"] == 0.
    clean = D.kinetic_report(cell, x, np.ones(len(x)), stored*0, **capture, followup=followup)
    assert clean["strata"]["logabs"]["high"] is None
    assert clean["alerts"] == [] and calls == [D.MAX_FOLLOWUP]
    json.dumps([out, clean], allow_nan=False)


def test_complex_errors_and_followup_failure_are_visible():
    cell = C.make_cell(2, "square", 1, 1, 2)
    x = np.zeros((20, 4))
    x[:, 2] = np.arange(20)/20
    z = np.zeros(len(x))
    bad = z.astype(complex)
    bad[0] = 20j*1e-6
    def broken(xs):
        raise RuntimeError()
    report = D.kinetic_report(cell, x, np.arange(20), bad, z, z, followup=broken)
    assert report["followup"]["unavailable"] == "RuntimeError"
    assert report["followup"]["indices"][0] == 0
    for v in report["strata"].values():
        assert v["high"]["recorded_vs_fresh"]["rms"] == 0.
        assert v["low"]["recorded_vs_fresh"]["max_abs"] == pytest.approx(10.)
    for y in [z[:-1], z[:, None], z+np.inf]:
        with pytest.raises(ValueError):
            D.kinetic_report(cell, x, z, bad, y, z)
    ser = dict(compression_samples=x[None], compression_logabs=z[None, :, None],
               compression_t_lap=z[None, :, None])
    out = D.diagnose(cell, ser, {}, ("revrev","fdpsi"), 4, residuals=True)
    assert out["kinetic"]["alerts"] == ["diagnostic_unavailable"]
    assert "unavailable" in out["residuals"]


@pytest.mark.parametrize("dim,lattice", [(2,"triangular"), (3,"bcc"), (3,"fcc"), (3,"rect-6x1x2")])
def test_minimum_image_and_shells(dim, lattice):
    cell = C.make_cell(dim, lattice, 1, 1, 1)
    x = fixture(cell).reshape(-1, 2*dim)
    shifts = np.array(list(product(range(-3, 4), repeat=dim))) @ cell.A
    want = np.linalg.norm((x[:, :dim]-x[:, dim:])[:, None]+shifts, axis=-1).min(1)
    np.testing.assert_allclose(D.closest_pairs(cell, x), want, atol=1e-12)
    for small, big in zip(D.reciprocal_shells(cell), D.reciprocal_shells(cell, 7)):
        np.testing.assert_allclose(small, big)


def test_step_doubling_complex_plane_wave():
    x = np.arange(30.).reshape(6, 5)/10.
    k = np.arange(5)/5.
    want = .5*(k@k)
    ans = D.fd_followup(lambda z: 1j*(z@k), x, 1e-4, 4)
    np.testing.assert_allclose(ans, want, atol=2e-7)


def test_residuals_are_held_out_by_chain_and_skip_redundant_spin():
    cell = C.make_cell(3, "sc", 2, 2, 10)
    x = fixture(cell, 12, 32)
    names, z = D.features(cell, x)
    y = z[:, names.index("spin_2")].reshape(x.shape[:2])
    res = D.residual_report(cell, x, y)
    assert res["models"]["charge_spin"]["heldout_r2"] == pytest.approx(1.)
    assert res["models"]["charge"]["heldout_r2"] < .3
    assert res["train_chains"] == 6 and res["test_chains"] == 6
    y[6:] *= -1
    flip = D.residual_report(cell, x, y)
    assert flip["models"]["charge_spin"]["heldout_r2"] < 0.
    assert flip["gradients"]["spin_2"]["train"] == res["gradients"]["spin_2"]["train"]
    assert flip["gradients"]["spin_2"]["test"] < 0
    pol = C.make_cell(3, "sc", 4, 0, 10)
    assert "charge_spin" not in D.residual_report(pol, x, y)["models"]
    assert "unavailable" in D.residual_report(cell, x, y*0)
    assert "unavailable" in D.residual_report(cell, x[:2], y[:2])
    json.dumps(res, allow_nan=False)


def test_pair_rejects_unsupported_mode(tmp_path):
    import run_pair
    f = tmp_path/"instance.json"
    for upstream, model in [(True, "HEG3D"), (False, "Hubbard")]:
        f.write_text(json.dumps(dict(model=model)))
        with pytest.raises(SystemExit, match="2"):
            run_pair.main(["--instance-file", str(f), "--state", "s", "--heg-residuals",
                           "--dir", str(tmp_path/"run")], upstream=upstream)
    assert not (tmp_path/"run").exists()


def test_square_three_particle_term_is_invariant_and_learns_closure():
    cell = C.make_cell(2, "square", 21, 0, 40)
    x = fixture(cell, 8, 16)
    triads = D.square_triads(cell)
    key = "triad_20_20_25_25"
    assert key in triads and "triad_21_18_29_29" in triads
    assert not D.square_triads(C.make_cell(2, "triangular", 21, 0, 40))
    r = x.reshape(-1, 21, 2)
    v = D._distinct_three(r,triads[key])
    for y in [r[:,::-1], r[:,:,::-1], r*[1,-1], r+[0.5,3.]]:
        np.testing.assert_allclose(D._distinct_three(y,triads[key]),v,atol=1e-12)
    # Direct distinct-particle sum on one configuration.
    ph = np.exp(1j*(r[0] @ triads[key].reshape(-1, 2).T)).reshape(21,-1,3)
    want = sum((ph[i,:,0]*ph[j,:,1]*ph[k,:,2]).real for i,j,k in product(range(21), repeat=3)
               if i!=j and j!=k and i!=k)
    np.testing.assert_allclose(want.mean()/21**1.5, v[0], atol=1e-12)
    out = D.residual_report(cell,x,v.reshape(8,16))
    assert out["models"]["with_triads"]["heldout_r2"] == pytest.approx(1.)
    assert out["models"]["extended"]["heldout_r2"] < .5
    assert out["gradients"][key]["test_chain_se"] > 0.
