"""Exact proof that a symmetric integer matrix is positive definite.

Floating point proposes, integers decide. For an integer matrix B with positive diagonal and any positive integers
s_i, C_ij = s_i B_ij s_j is congruent to B. If R is an integer matrix and D = C - R R^T is strictly diagonally
dominant with a positive diagonal, D is positive definite (Gershgorin), R R^T is positive semidefinite, and so C and
B are positive definite. A floating-point Cholesky factor, rounded, is the candidate R; a bad one can only make the
check fail.

R R^T is computed by BLAS in binary64, and is still exact: every entry of R is an integer and every row has squared
norm below 2^53, so by Cauchy-Schwarz the absolute values of the products in any entry add up to less than 2^53, and
every product and partial sum, in any order and with or without fused multiply-add, is an integer that binary64
holds. That argument assumes a matrix product which forms the ordinary sums; the identity C = R R^T + D is therefore
checked once more in int64 arithmetic modulo a prime against a random vector, without BLAS.
"""

from __future__ import annotations

import math

import numpy as np

TOP = 2 ** 52           # target of the scaled diagonal, so that C is exact in binary64
MAX_DIM = 8192
_P = 2 ** 31 - 1


def _times(A, x):
    """A x modulo _P in int64: residues below 2^31, products below 2^62, at most 2^13 terms below 2^31."""
    return ((np.mod(A, _P) * x) % _P).sum(axis=1) % _P


def positive_definite(B: np.ndarray) -> tuple[bool, str]:
    """(True, "") when B (int64, symmetric) is proved positive definite, else (False, why). False is not a proof of
    the opposite: a smallest eigenvalue within about n 2^-27 of the diagonal's size cannot be resolved."""
    n = len(B)
    if B.dtype != np.int64 or B.shape != (n, n) or not 0 < n <= MAX_DIM:
        raise ValueError(f"expected a square int64 matrix of dimension 1 to {MAX_DIM}")
    if not np.array_equal(B, B.T):
        return False, "not symmetric"
    d = [int(x) for x in np.diagonal(B)]
    if min(d) <= 0:
        return False, "a diagonal entry is not positive"
    if max(d) > TOP:
        return False, "entries too large for exact arithmetic"
    s = np.array([math.isqrt(TOP // x) for x in d], dtype=np.int64)
    # |B_ij| <= sqrt(B_ii B_jj) is necessary for positivity, and it makes every |C_ij| <= 2^52. The sizes are checked in
    # floating point (relative error 2^-51); the products are then taken in int64, whose wrap-around cannot show.
    est = np.abs(B.astype(np.float64)) * s[:, None].astype(np.float64) * s[None, :].astype(np.float64)
    if est.max() > 1.01 * TOP:
        return False, "an entry exceeds the geometric mean of its diagonal entries"
    del est
    C = (B * s[:, None]) * s[None, :]
    # Rounding R by up to 1/2 per entry leaves residual rows that sum to about n sqrt(TOP) / 3, for a few rows up to
    # their worst case; the shift covers both.
    shift = (0.5 * n + 4.0) * math.sqrt(TOP)
    F = C.astype(np.float64)
    F[np.diag_indices(n)] -= shift
    try:
        R = np.linalg.cholesky(F)
    except np.linalg.LinAlgError:
        return False, "no Cholesky factor: an eigenvalue is negative or too close to zero"
    del F
    if not np.isfinite(R).all():
        return False, "no Cholesky factor"
    np.rint(R, out=R)
    # The sum of squares carries a relative error below n 2^-52 < 2^-38: below 2^52.9 here means below 2^53 exactly.
    if float(np.einsum("ij,ij->i", R, R).max()) >= 2.0 ** 52.9:
        return False, "factor too large for exact arithmetic"
    D = C - (R @ R.T).astype(np.int64)
    x = np.random.default_rng().integers(1, _P, size=n, dtype=np.int64)
    R = R.astype(np.int64)
    if not np.array_equal(_times(C, x), (_times(R, _times(R.T, x)) + _times(D, x)) % _P):
        raise ArithmeticError("the matrix product of this numpy/BLAS build is not exact on integers")
    if max(int(D.max()), -int(D.min())) * (n + 1) >= 2 ** 62 or not np.array_equal(D, D.T):
        return False, "residual too large"
    margin = 2 * np.diagonal(D) - np.abs(D).sum(axis=1)         # D_ii - sum_{j != i} |D_ij|, if D_ii > 0
    if int(np.diagonal(D).min()) <= 0 or int(margin.min()) <= 0:
        return False, "the residual is not diagonally dominant"
    return True, ""
