"""Check the identities separately from the held-out Monte Carlo measurements."""
import numpy as np
import pytest

from controls import compare, dot_fields, fit
from gas import C, determinant, gradient, periodic


def test_dot_fields_against_numerical_divergence():
    rng = np.random.default_rng(441)
    x, g = rng.normal(size=(2, 6, 2))

    def vector(q):
        basis = [q, np.broadcast_to(q.mean(0), q.shape)]
        for t in (.05, .25, 1., 4.):
            basis.append(q*np.exp(-t*.1*(q*q).sum(1, keepdims=True)))
        for t in (.05, .25, 1., 4.):
            for same in (True, False):
                a = np.zeros_like(q)
                for i, j in zip(*np.triu_indices(6, 1)):
                    if ((i < 3) == (j < 3)) == same:
                        d = q[i]-q[j]
                        a[i] += d/(1+t*np.sqrt(.1)*np.linalg.norm(d))
                        a[j] -= d/(1+t*np.sqrt(.1)*np.linalg.norm(d))
                basis.append(a)
        return np.array(basis)

    np.testing.assert_allclose(dot_fields(x[None], g[None], 3, .1)[0],
                               divergence(vector, x, g), atol=1e-8, rtol=0)


def divergence(vector, x, g):
    result = (2*vector(x)*g).sum((1, 2))
    for a, b in np.ndindex(x.shape):
        h = np.zeros_like(x)
        h[a, b] = 1.e-5
        result += (vector(x+h)-vector(x-h))[:, a, b]/2.e-5
    return result


def test_periodic_fields_and_wrapping():
    rng = np.random.default_rng(70)
    x = rng.random((6, 3))*10
    g = rng.normal(size=x.shape)

    def vector(q):
        basis = []
        for k in (-1, 0, 1, 2):
            for same in (True, False):
                a = np.zeros_like(q)
                for i, j in zip(*np.triu_indices(6, 1)):
                    if ((i < 3) == (j < 3)) == same:
                        d = (q[i]-q[j]+5) % 10-5
                        t = np.linalg.norm(d)/5
                        f = d*t**k*max(1-t, 0)**3
                        a[i] += f
                        a[j] -= f
                basis.append(a)
        return np.array(basis)

    ref = divergence(vector, x, g)
    x[0] += 10
    np.testing.assert_allclose(periodic(x[None], g[None], 10)[0], ref, atol=1e-8, rtol=0)


def test_free_gas_gradient_and_projection():
    cell = C.make_cell(3, "sc", 7, 7, 40.)
    k = C.occupied_k(cell)[0]
    x = determinant(np.random.default_rng(707), cell, k, 16)
    h = np.zeros_like(x)
    h[:, 3, 1] = 1.e-5

    def logdet(q):
        return np.linalg.slogdet(np.exp(1j*q@k.T))[1]

    np.testing.assert_allclose(gradient(x, k)[:, 3, 1], (logdet(x+h)-logdet(x-h))/2.e-5,
                               atol=1e-8, rtol=0)


def test_pilot_and_chain_errors():
    c = np.arange(20.)[:, None]
    coeff = fit(2-3*c[:, 0], c)
    np.testing.assert_allclose(coeff, [3.], atol=4e-5)
    raw = np.array([[1., 2.], [2., 3.], [3., 4.]])
    shift = -raw/2+1
    a = compare(raw, shift)
    b = compare(np.tile(raw, 9), np.tile(shift, 9))
    assert a["variance_factor"] == 4
    assert a["raw_se"] == b["raw_se"]
    with pytest.raises(ValueError):
        compare(raw, shift*np.nan)
    with pytest.raises(ValueError):
        compare(raw, raw*0)
    with pytest.raises(ValueError):
        fit(c[:, 0], c*np.nan)


@pytest.mark.parametrize("dim", [2, 3])
def test_trained_fields(dim):
    from itertools import product
    from trained import fields

    length = 10.
    cell = length*(np.eye(2) if dim == 2 else (1-np.eye(3))/2)
    radius = np.linalg.norm(cell[0])/2
    rng = np.random.default_rng(73)
    x = rng.random((7, dim))@cell
    g = rng.normal(size=x.shape)
    translations = np.array(list(product(range(-2, 3), repeat=dim)))@cell

    def vector(q):
        # Enumerate periodic images independently of the optimized image convention.
        out = np.zeros((2*(dim+1), len(x), dim))
        for i, j in zip(*np.triu_indices(len(x), 1)):
            images = q[i]-q[j]-translations
            d = images[np.argmin((images**2).sum(1))]
            t = np.linalg.norm(d)/radius
            for col, power in enumerate(range(2-dim, 3)):
                f = d*t**power*max(1-t, 0)**3
                a = out[2*col+int((i < 5) != (j < 5))]
                a[i] += f
                a[j] -= f
        return out

    expected = divergence(vector, x, g)
    for y in (x, x+rng.integers(-3, 4, size=x.shape)@cell):
        np.testing.assert_allclose(fields(y[None], g[None], length, 5)[0], expected, atol=1e-8, rtol=0)
    x[1] = x[0]
    with pytest.raises(ValueError):
        fields(x[None], g[None], length, 5)
