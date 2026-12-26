"""Coverage and cross-checks for the streaming HEG verification path."""
import numpy as np
import pytest

from qrec_verify import continuum as CT, molecule as MOL


@pytest.mark.parametrize("a", [-0.25, -0.25 + 0.7j])
def test_kinetic_value_and_two_derivatives(a):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    x = np.random.default_rng(302).normal(size=(7, 6))

    def lp(y):
        return a * jnp.sum(y * y, axis=1)

    grad = 2 * a * x
    kinetic = -0.5 * (2 * a * x.shape[1] + np.sum(grad * grad, axis=1))
    norm = 0.5 * np.sum(np.abs(grad) ** 2, axis=1)
    for method, tol in (("revrev", 1e-12), ("fdpsi", 2e-6)):
        f = MOL.kinetic_parts_batched(lp, x.shape[1], method, h=1.e-4)
        lap, tg = jax.jit(f)(jnp.asarray(x))
        np.testing.assert_allclose(lap, kinetic, atol=tol, rtol=tol)
        np.testing.assert_allclose(tg, norm, atol=1e-12, rtol=1e-12)


def test_spread_matches_concatenation():
    blocks = [np.arange(3 * n * 2).reshape(3, n, 2) + k * 1000
              for k, n in enumerate([1, 4, 4, 3, 11, 4, 8, 2, 1])]
    for n in (1, 3, 32, 100):
        all_x = np.concatenate(blocks, 1)
        idx = np.unique(np.linspace(0, all_x.shape[1] - 1, min(n, all_x.shape[1])).astype(int))
        np.testing.assert_array_equal(CT._spread(blocks, n), all_x[:, idx])


@pytest.mark.parametrize("periodic", [True, False])
def test_compression_replays_every_transform(periodic):
    seed = 33
    n, dim = 5, 2
    cell = CT.make_cell(2, "triangular", 3, 2, 1) if periodic else None
    centre = np.array([1.25, -0.75])
    x = np.random.default_rng(19).normal(size=(4, 3, 10))
    seen = []

    def lp(y):
        seen.append(np.array(y))
        return np.zeros(len(y))

    gate = CT.compression_gate(lp, x, n, dim, cell=cell, centre=centre, seed=seed, chunk=5)
    assert gate["pass"] and "20 maps" in gate["detail"]
    # Include the short last chunk. Check full coordinates, ordering and RNG stream.
    rows = np.concatenate(seen).reshape(21, 12, n, dim)
    r = x.reshape(12, n, dim)
    np.testing.assert_array_equal(rows[0], r)
    if periodic:
        f = r @ np.linalg.inv(cell.A)
        f -= np.floor(f)
    for i, c in enumerate((0.98, 0.9, 0.7, 0.5), start=1):
        want = (0.5 + c * (f - 0.5)) @ cell.A if periodic else centre + c * (r - centre)
        np.testing.assert_array_equal(rows[i], want)
    rng = np.random.default_rng([seed, 0xC5])
    for p in range(8):
        i, j = rng.choice(n, 2, replace=False)
        for k, c in enumerate((0.5, 0.1)):
            want = r.copy()
            if periodic:
                d = f[:, i] - f[:, j]
                d -= np.round(d)
                want[:, i] = r[:, j] + c * (d @ cell.A)
            else:
                want[:, i] = r[:, j] + c * (r[:, i] - r[:, j])
            np.testing.assert_array_equal(rows[5 + 2 * p + k], want)


def test_kinetic_paths_replays_primary_and_checks_original_measurement():
    import jax.numpy as jnp
    x = np.arange(18, dtype=float).reshape(9, 2)
    calls = []

    def primary(z):
        calls.append(np.asarray(z))
        return None, z[:, 0], None

    def other(method):
        assert method == "fdpsi"
        return lambda z: (None, z[:, 0], None)

    def check(t):
        return MOL.kinetic_paths(other, x, ("revrev", "fdpsi"), chunk=4, sigma=1e-5,
                                 primary=primary, recorded=t)

    truth = x[:, 0]
    gate = check(truth)
    assert gate["pass"] and gate["recorded_max_diff"] == 0
    np.testing.assert_array_equal(np.concatenate(calls), x)
    # Both fresh evaluations agree. Only the recorded measurement carries the bias.
    offset = check(truth + 1e-4)
    assert offset["value"] == 0 and offset["recorded_max_diff"] < MOL.KINETIC_PATHS_RTOL_FD
    assert not offset["pass"] and offset["recorded_mean_gap"] > offset["mean_limit"]
    outlier = check(truth + np.array([0.2, -0.2] + [0.] * 7))
    assert not outlier["pass"] and outlier["recorded_mean_gap"] < outlier["mean_limit"]
    for bad in (np.full(9, np.nan), np.full(9, np.inf), truth[:1], truth[:, None]):
        assert not check(bad)["pass"]
    for bad in (lambda z: (None, jnp.ones((1,)), None), lambda z: (None, jnp.full(len(z), np.nan), None)):
        assert not MOL.kinetic_paths(other, x, ("revrev", "fdpsi"), chunk=4, primary=bad)["pass"]
