"""Independent determinant checks on the 98 by 98 pivot panels used at 196 sites."""
import numpy as np
import pytest

from qrec_verify import guided as G


def test_pivots_cross_panels_and_final_pair():
    # Pivoting the first panel exchanges rows with the final partial panel.
    # The equal first-column magnitudes also exercise the stable tie rule.
    rng = np.random.default_rng(48371)
    n = 98
    a = rng.normal(scale=.06, size=(2*n, 2*n))
    f = a + a.T
    cross = f[:n, n:]
    cross += 2.0 * np.eye(n)[:, ::-1]
    cross[-2:, 0] = (2., -2.)
    f[n:, :n] = cross.T
    x = np.tile(np.repeat([1, -1], n), (12, 1))
    i = np.arange(2*n)
    edges = np.stack([i, (i+1) % (2*n)], axis=1)
    seeds = rng.bit_generator.random_raw(len(x))
    args = (G.load_engine(), edges, f, x, np.linspace(.01, 1., len(x)), seeds)
    y, reference = G.propose(*args, mode=1)
    fast, stats = G.propose(*args)
    np.testing.assert_array_equal(fast, y)
    np.testing.assert_array_equal(stats[:, :2], reference[:, :2])
    assert np.count_nonzero(reference[:, 0]) >= 4
    start = np.linalg.slogdet(cross)[1]
    expected = [np.linalg.slogdet(f[np.ix_(r > 0, r < 0)])[1] - start for r in y]
    np.testing.assert_allclose(reference[:, 0], expected, rtol=0, atol=1.e-10)
    # Singular only at the last column. An incomplete final panel must fail.
    cross[:, -1] = 0.
    f[n:, :n] = cross.T
    for mode in (0, 1):
        with pytest.raises(ValueError, match="invalid determinant proposal"):
            G.propose(*args, mode=mode)
