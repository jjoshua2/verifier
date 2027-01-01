"""Periodic boundary, splitting and short-distance regressions on the reference path."""
import math

import numpy as np
import pytest

from qrec_verify import continuum as C


@pytest.mark.parametrize("lat", ["sc", "bcc", "fcc", "rect-3x3x2", "skew"])
def test_pruned_ewald_agrees_with_full_grid_and_bound(lat):
    """Check a generic skew cell, exact half-cell differences and translated copies."""
    import jax
    jax.config.update("jax_enable_x64", True)
    A = (np.array([[3., 0., 0.], [1.1, 4., .8], [.3, -.4, 2.4]]) if lat == "skew" else
         C.make_cell(3, lat, 3, 3, 2).A)
    small, full = C.Ewald.build(A), C.Ewald.build(A, full_images=True)
    assert len(small.images) == 27 and len(full.images) == 125
    for k in ("G", "wG", "xi", "bg", "kappa"):
        np.testing.assert_array_equal(getattr(small, k), getattr(full, k))
    f = np.random.default_rng(72).uniform(-.5, .5, (16, 3))
    f[:3] = [[.5, 0, 0], [0, -.5, .5], [.5, .5, .5]]
    m = C._grid(2, 3)
    outer = m[np.max(abs(m), axis=1) == 2]
    r = np.linalg.norm((f[:, None] + outer) @ A, axis=2)
    d_min = (2 * np.pi / np.linalg.norm(C.reciprocal(A), axis=1)).min()
    assert (small.kappa * r).min() >= 6 - 1e-12
    removed = (C._erfc(small.kappa * r) / r).sum(1)
    assert removed.max() <= 98 * math.erfc(6) / (1.5 * d_min)
    x = np.column_stack((np.zeros_like(f), (f + [1, -1, 2]) @ A))
    # Floating-point reduction order can cost more than the removed tail.
    np.testing.assert_allclose(jax.vmap(small.energy_fn(2))(x), jax.vmap(full.energy_fn(2))(x),
                               rtol=2e-13, atol=2e-13)


def test_other_splittings_keep_the_reference_grid():
    assert len(C.Ewald.build(np.eye(2)).images) == 25
    assert len(C.Ewald.build(np.eye(3), tail=4.).images) == 125
    assert len(C.Ewald.build(np.eye(3), n_img=3).images) == 343


@pytest.mark.parametrize("dim,lat,moves", [(3, "sc", "one"), (3, "fcc", "all"), (2, "triangular", "one")])
def test_uniform_periodic_state_cannot_lose_fractional_coordinates(dim, lat, moves):
    import jax.numpy as jnp

    class Uniform:
        def apply(self, _, x):
            return jnp.zeros(len(x), x.dtype)

    cell = C.make_cell(dim, lat, 1, 1, 1)
    ser = C.collect(Uniform(), {}, cell, seed=8, n_chains=16, n_burn=4000, thin=8, block=8, min_samples=128,
                    max_seconds=300, moves=moves, method="fdpsi", chunk=16)
    assert ser["stop"] == "budget" and ser["step"] == C.step_limit(cell)
    assert np.isfinite(ser["e_loc"]).all()
    f = ser["compression_samples"].reshape(-1, dim) @ np.linalg.inv(cell.A)
    assert np.ptp(f, axis=0).min() > .9


@pytest.mark.parametrize("lat,rs", [("sc", 5.), ("bcc", 100.), ("fcc", 50.), ("square", 40.)])
def test_narrow_pair_peak_without_nuclei(lat, rs):
    dim = 2 if lat == "square" else 3
    cell = C.make_cell(dim, lat, 1, 1, rs)
    rng = np.random.default_rng(35)

    def density(z, hidden):
        # A bounded periodic cusp, then an optional sharp peak at unlike-spin contact.
        f = (z[:, :dim] - z[:, dim:]) @ np.linalg.inv(cell.A)
        d = np.linalg.norm(np.sin(np.pi * f), axis=1)
        return .5 * d + (60 * np.exp(-d**2 / 1e-10) if hidden else 0)

    draws = (rng.random((16384, 2, dim)) @ cell.A).reshape(16384, -1)
    keep = rng.random(len(draws)) < np.exp(2 * density(draws, False) - np.sqrt(dim))
    samples = draws[keep][:4096].reshape(128, 32, -1)
    for hidden in (False, True):
        g = C.compression_gate(lambda z: density(z, hidden), samples, 2, dim, cell=cell, n_up=1, seed=3)
        assert g["pass"] == (not hidden), g
        if hidden:
            assert "closest two of opposite spins" in g["detail"]


def test_potential_energies_caches_jit_and_matches_energy_fn():
    """Repeated potential_energies calls reuse the compiled map and match energy_fn exactly."""
    import jax.numpy as jnp
    from qrec_verify import continuum as CT
    ew = CT.Ewald.build(np.eye(3) * 6.0)
    rng = np.random.default_rng(11)
    x = rng.uniform(0.0, 6.0, size=(8, 4 * 3))
    a = CT.potential_energies(ew, 4, x)
    fn1 = ew._map_cache[4]
    b = CT.potential_energies(ew, 4, x)
    assert ew._map_cache[4] is fn1
    np.testing.assert_array_equal(a, b)
    ref = np.array([float(ew.energy_fn(4)(jnp.asarray(row))) for row in x])
    np.testing.assert_allclose(a, ref, rtol=1e-13, atol=1e-13)
