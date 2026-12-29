"""Independent rank, sector and full-cap checks for the projected residual controls."""
import numpy as np
from compressed import compress, iterate
from transfer import words
from history import path


def check():
    rng = np.random.default_rng(42)
    n = 8
    for basis in (np.arange(2**n), words(n, n//2)):
        x = rng.normal(size=len(basis))
        x /= np.linalg.norm(x)
        for cap in (2, 5, 8, 16):
            p = compress(x, n, basis, cap)
            full = np.zeros(2**n)
            full[basis] = p
            assert abs(p @ p - 1) < 1e-12
            for i in range(1, n):
                assert np.linalg.matrix_rank(full.reshape(2**i, -1), tol=1e-10) <= cap
            assert np.linalg.norm(compress(p, n, basis, cap) - p) < 1e-11
            if cap == 16:
                assert np.linalg.norm(p - x) < 1e-11
        h = rng.normal(size=(len(x), len(x)))
        h = (h+h.T)/2
        for history in (True, False):
            a = path(h, x, 'history' if history else 'line', 5)
            b = iterate(h, x, lambda v: compress(v, n, basis, 16), history, 5)
            assert abs(b['final'] - a[-1][0]) < 1e-10
    print('passed compression controls')


if __name__ == '__main__':
    check()
