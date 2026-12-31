import numpy as np
import pytest
from qrec_verify import stats


@pytest.mark.parametrize("mode", ["ordinary", "ar", "tied", "constant", "complex", "offset"])
def test_sigma_reuse(mode, monkeypatch):
    rng = np.random.default_rng(192)
    x = rng.normal(size=(32, 513))
    if mode == "ar":
        for i in range(1, x.shape[1]):
            x[:, i] += 0.8 * x[:, i - 1]
    if mode == "tied":
        x = x.round()
    if mode == "constant":
        x[:] = 7.
    if mode == "complex":
        x = x + 1j * x[:, ::-1]
    if mode == "offset":
        x += rng.normal(size=(len(x), 1))
    cached = stats.ess(x)["iat"] if mode != "constant" else 0.
    expected = stats.sigma_estimates(x, raw_iat=cached)
    monkeypatch.setattr(stats, "ess", lambda *a: pytest.fail("progress computed rank and tail ESS"))
    actual = stats.sigma_estimates(x)
    for key in expected:
        np.testing.assert_equal(actual[key], expected[key])
