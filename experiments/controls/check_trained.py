"""Check the supplied gradient by finite differences and periodic translations."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from trained import fields, setup


def check(fixture, dim):
    _, energy, gradient, x, length, up = fixture
    x = x[:16]
    d = np.random.default_rng(290608).normal(size=x.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    g = gradient(x)
    eps = .001
    direct = (energy(x+eps*d)[1]-energy(x-eps*d)[1])/(2*eps)
    predicted = (d*g).sum(1)
    np.testing.assert_allclose(predicted, direct, rtol=0, atol=1.e-7)
    y = x.copy()
    y[:, :dim] += length*np.array([1., 0.] if dim == 2 else [0., .5, .5])
    gy = gradient(y)
    shape = len(x), -1, dim
    c = fields(x.reshape(shape), g.reshape(shape), length, up)
    cy = fields(y.reshape(shape), gy.reshape(shape), length, up)
    a, b = energy(x), energy(y)
    errors = dict(directional=abs(predicted-direct).max(), grad_wrap=abs(gy-g).max(),
                  log_wrap=abs(a[1]-b[1]).max(), field_wrap=abs(cy-c).max(),
                  energy_wrap_uha_per_e=abs(a[0]-b[0]).max())
    np.testing.assert_allclose(list(errors.values()), 0., rtol=0, atol=1.e-7)
    return dict(dim=dim, positions=len(x), errors=errors)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        dim = int(sys.argv[2])
        print(json.dumps(check(setup(Path(sys.argv[1]).resolve(), tmp, dim), dim), allow_nan=False, indent=2))
