// SPDX-License-Identifier: Apache-2.0
// log|psi| and Metropolis moves of one state form: 3D electron gas in the fcc cell, Gamma point, electrons that move in rounds, plane waves,
// optionally the lifts of opposite-spin pairs. The formulas are those of the packaged state (state.py of qmbl-gas-rounds-spin). Prepared by
// an AI system. Used by rounds3d.py, which works out every table from the numbers of the state. Lengths are in units of rs, the cell is a
// cube of side L with four points. Not for -ffast-math: that broke an earlier compiled version of this form on one compiler.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <utility>
#include <vector>
typedef __m512d D8;
typedef __mmask8 M8;
#define P _mm512_set1_pd
#define FM _mm512_fmadd_pd
#define FN _mm512_fnmadd_pd
#define LD(p) _mm512_loadu_pd(p)
#define ST(p, v) _mm512_storeu_pd(p, v)
extern "C" {
D8 _ZGVeN8v_cos(D8);
D8 _ZGVeN8v_sin(D8);
D8 _ZGVeN8v_exp(D8);
}
static const int GR = 6, LR = 3, NB = 3, GM = 2 * GR, LM = 2 * LR;   // radial functions of the sums, of the tensors; widths of the law
static const int UP = 16, GP = 8;                                    // intervals in the tables of the radial functions
static const int TRI = GM * (GM + 1) / 2, TRL = LM * (LM + 1) / 2;

template <class T> struct Buf { // aligned scratch that only grows
  T *p = nullptr;
  size_t m = 0;
  ~Buf() { free(p); }
  T *get(size_t n) {
    if (n > m) {
      free(p);
      m = n + n / 4 + 64;
      if (posix_memalign((void **)&p, 64, m * sizeof(T))) abort();
    }
    return p;
  }
};
struct Round { // numbers of one round; triangular ones by rows, channels l = kind of partner * GR + radial function
  double u[2][4][UP], H[TRI], V[TRI], W[TRL], e[GM], E[GM * GM], B[LM * GM], C[GM * GM], A[GM * GM], L[GM * GM], h0[GM], tw, tx;
};
struct Lift {
  int nk, nl, nc;               // empty waves, lifts, classes of (energy, sign)
  std::vector<int> K, e;        // integers of the waves; K, k, q, class of each lift
  std::vector<double> w;        // for each class exp(-b d) (1, s) for the three b, padded to 8
};
struct Net {
  int n, nup, S, C, G, nd, M, nq;
  double L, rc, rg, reach, rs, cusp[2], size[2];
  double g[GR][4][GP];
  std::vector<Round> R;
  std::vector<int> kd, orb[2];  // integers of the density waves and of the filled waves of each spin (one of each pair)
  std::vector<double> du, dm;   // weights of the density waves in U and in the first move, between two spins
  Lift lf[2];
  std::vector<double> F;        // F_b(q)
  int count(int s) const { return s ? n - nup : nup; }
};

static inline double sum(D8 a) { return _mm512_reduce_add_pd(a); }
// the sums of eight vectors
static inline D8 sums(const D8 *a) {
  D8 t[4];
  for (int i = 0; i < 4; i++) t[i] = _mm512_unpacklo_pd(a[2 * i], a[2 * i + 1]) + _mm512_unpackhi_pd(a[2 * i], a[2 * i + 1]);
  const D8 u = _mm512_shuffle_f64x2(t[0], t[1], 0x88) + _mm512_shuffle_f64x2(t[0], t[1], 0xdd);
  const D8 v = _mm512_shuffle_f64x2(t[2], t[3], 0x88) + _mm512_shuffle_f64x2(t[2], t[3], 0xdd);
  return _mm512_shuffle_f64x2(u, v, 0x88) + _mm512_shuffle_f64x2(u, v, 0xdd);
}

// Dense LU with row exchange, A by columns of length ld (a multiple of 8, rows from m on are zero). X: rows of V vectors, one for each row of A
template <int V> static inline void row8(const double *A, int ld, int k0, int k1, double *X, double *Y) { // Y (8 rows) -= A (8 rows, columns k0 .. k1) X
  D8 y[8][V];
#pragma GCC unroll 8
  for (int r = 0; r < 8; r++)
#pragma GCC unroll 3
    for (int v = 0; v < V; v++) y[r][v] = _mm512_load_pd(Y + 8 * (V * r + v));
  for (int k = k0; k < k1; k++) {
    const double *a = A + (size_t)k * ld;
    D8 x[V];
#pragma GCC unroll 3
    for (int v = 0; v < V; v++) x[v] = _mm512_load_pd(X + 8 * ((size_t)V * k + v));
#pragma GCC unroll 8
    for (int r = 0; r < 8; r++) {
      const D8 f = P(a[r]);
#pragma GCC unroll 3
      for (int v = 0; v < V; v++) y[r][v] = FN(f, x[v], y[r][v]);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < 8; r++)
#pragma GCC unroll 3
    for (int v = 0; v < V; v++) _mm512_store_pd(Y + 8 * (V * r + v), y[r][v]);
}
template <int V> static void lower(const double *A, int ld, int m, double *X) { // X <- (unit lower part of A)^-1 X
  for (int i = 0; i < m; i += 8) {
    row8<V>(A + i, ld, 0, i, X, X + (size_t)8 * V * i);
    for (int k = i; k < std::min(m, i + 8); k++) for (int r = k + 1; r < i + 8; r++) {
      const D8 f = P(A[(size_t)k * ld + r]);
      for (int v = 0; v < V; v++) { double *y = X + 8 * ((size_t)V * r + v); _mm512_store_pd(y, FN(f, _mm512_load_pd(X + 8 * ((size_t)V * k + v)), _mm512_load_pd(y))); }
    }
  }
}
template <int V> static void upper(const double *A, int ld, int m, double *X) { // X <- (upper part of A)^-1 X
  for (int i = (m - 1) / 8 * 8; i >= 0; i -= 8) {
    if (i + 8 < m) row8<V>(A + i, ld, i + 8, m, X, X + (size_t)8 * V * i);
    for (int k = std::min(m, i + 8) - 1; k >= i; k--) {
      const D8 d = P(1 / A[(size_t)k * ld + k]);
      for (int v = 0; v < V; v++) { double *x = X + 8 * ((size_t)V * k + v); _mm512_store_pd(x, d * _mm512_load_pd(x)); }
      for (int r = i; r < k; r++) {
        const D8 f = P(A[(size_t)k * ld + r]);
        for (int v = 0; v < V; v++) { double *y = X + 8 * ((size_t)V * r + v); _mm512_store_pd(y, FN(f, _mm512_load_pd(X + 8 * ((size_t)V * k + v)), _mm512_load_pd(y))); }
      }
    }
  }
}
static bool factor(double *A, int ld, int m, int *pv, double *X) { // X: scratch of 8 ld numbers
  for (int j = 0; j < m; j += 8) {
    const int w = std::min(8, m - j);
    for (int c = 0; c < w; c++) { double *a = A + (size_t)(j + c) * ld; for (int k = 0; k < j; k++) std::swap(a[k], a[pv[k]]); }
    if (j) {
      memset(X, 0, (size_t)8 * (j + 8) * sizeof(double));
      for (int c = 0; c < w; c++) { const double *a = A + (size_t)(j + c) * ld; for (int k = 0; k < j; k++) X[8 * k + c] = a[k]; }
      lower<1>(A, ld, j, X);
      for (int c = 0; c < w; c++) { double *a = A + (size_t)(j + c) * ld; for (int k = 0; k < j; k++) a[k] = X[8 * k + c]; }
      for (int i = j; i < ld; i += 24) { // the rest of these columns, 24 rows at a time
        const int V = std::min(3, (ld - i) / 8);
        D8 y[8][3];
        for (int c = 0; c < 8; c++) for (int v = 0; v < 3; v++) y[c][v] = c < w && v < V ? _mm512_load_pd(A + (size_t)(j + c) * ld + i + 8 * v) : _mm512_setzero_pd();
        for (int k = 0; k < j; k++) {
          const double *a = A + (size_t)k * ld + i, *x = X + 8 * k;
          const D8 a0 = _mm512_load_pd(a), a1 = V > 1 ? _mm512_load_pd(a + 8) : a0, a2 = V > 2 ? _mm512_load_pd(a + 16) : a0;
#pragma GCC unroll 8
          for (int c = 0; c < 8; c++) { const D8 f = P(x[c]); y[c][0] = FN(f, a0, y[c][0]), y[c][1] = FN(f, a1, y[c][1]), y[c][2] = FN(f, a2, y[c][2]); }
        }
        for (int c = 0; c < w; c++) for (int v = 0; v < V; v++) _mm512_store_pd(A + (size_t)(j + c) * ld + i + 8 * v, y[c][v]);
      }
    }
    for (int k = j; k < j + w; k++) {
      double *a = A + (size_t)k * ld, big = -1;
      D8 top = _mm512_setzero_pd();
      for (int i = k & ~7; i < ld; i += 8) top = _mm512_max_pd(top, _mm512_maskz_mov_pd(i < k ? 255 << (k & 7) : 255, _mm512_abs_pd(_mm512_load_pd(a + i))));
      big = _mm512_reduce_max_pd(top);
      if (!(big > 0) || !std::isfinite(big)) return false;
      int p = k;
      for (int i = k & ~7;; i += 8) {
        const int e = _mm512_mask_cmp_pd_mask(i < k ? 255 << (k & 7) : 255, _mm512_abs_pd(_mm512_load_pd(a + i)), P(big), _CMP_EQ_OQ);
        if (e) { p = i + __builtin_ctz(e); break; }
      }
      pv[k] = p;
      if (p != k) for (int c = 0; c < j + w; c++) std::swap(A[(size_t)c * ld + k], A[(size_t)c * ld + p]);
      const D8 d = P(1 / a[k]);
      const M8 first = (k & 7) == 7 ? 0 : 254 << (k & 7);
      for (int i = k & ~7; i < ld; i += 8) _mm512_mask_store_pd(a + i, i < k + 1 ? ((i <= k && k < i + 8) ? first : 255) : 255, d * _mm512_load_pd(a + i));
      for (int c = k + 1; c < j + w; c++) {
        double *b = A + (size_t)c * ld;
        const D8 f = P(b[k]);
        for (int i = k & ~7; i < ld; i += 8) _mm512_mask_store_pd(b + i, (k >= i && k < i + 8) ? first : 255, FN(f, _mm512_load_pd(a + i), _mm512_load_pd(b + i)));
      }
    }
  }
  return true;
}

struct Walk {
  const Net &N;
  const int n, nb, S;           // electrons, blocks of 8, padded length
  double sg = 1;
  Buf<double> bz, bs, bl, bp, bw, ba, bf, bt, bx, br;
  Buf<int> bi;
  Buf<M8> bm;
  Buf<int> bv;
  M8 up[128], in[128];          // electrons of a block: with spin up, at all

  Walk(const Net &N) : N(N), n(N.n), nb((N.n + 7) / 8), S(nb * 8) {
    for (int b = 0; b < nb; b++) {
      const int u = N.nup - 8 * b, a = n - 8 * b;
      up[b] = u >= 8 ? 255 : u <= 0 ? 0 : (1 << u) - 1;
      in[b] = a >= 8 ? 255 : (1 << a) - 1;
    }
  }

  // exp(2 pi i m z / L) for m = -M .. M and the three axes: cos and sin
  double *phases(const double *z, int M) {
    double *t = bp.get((size_t)3 * (2 * M + 1) * 2 * S);
    const D8 f = P(2 * M_PI / N.L);
    const size_t row = 2 * S;
    for (int c = 0; c < 3; c++) {
      double *o = t + (size_t)c * (2 * M + 1) * row + M * row;
      for (int i = 0; i < S; i += 8) {
        const D8 a = f * LD(z + c * S + i), x = _ZGVeN8v_cos(a), y = _ZGVeN8v_sin(a), zero = _mm512_setzero_pd();
        D8 u = P(1), v = zero;
        ST(o + i, u), ST(o + S + i, v);
        for (int m = 1; m <= M; m++) {
          const D8 p = u * x - v * y, q = u * y + v * x;
          u = p, v = q;
          ST(o + m * row + i, u), ST(o + m * row + S + i, v), ST(o - m * row + i, u), ST(o - m * row + S + i, zero - v);
        }
      }
    }
    return t;
  }
  // cos and sin of a wave with the integers g at the electrons lo .. lo + m, from the table
  void wave(const double *t, int M, const int *g, int lo, int m, double *c, double *s) const {
    const size_t row = 2 * S, axis = (2 * M + 1) * row;
    const double *a = t + (M + g[0]) * row + lo, *b = t + axis + (M + g[1]) * row + lo, *d = t + 2 * axis + (M + g[2]) * row + lo;
    for (int i = 0; i < m; i += 8) {
      const M8 k = m - i >= 8 ? 255 : (1 << (m - i)) - 1;
      const D8 a0 = _mm512_maskz_loadu_pd(k, a + i), a1 = _mm512_maskz_loadu_pd(k, a + S + i), b0 = _mm512_maskz_loadu_pd(k, b + i),
               b1 = _mm512_maskz_loadu_pd(k, b + S + i), d0 = _mm512_maskz_loadu_pd(k, d + i), d1 = _mm512_maskz_loadu_pd(k, d + S + i);
      const D8 p = a0 * b0 - a1 * b1, q = a0 * b1 + a1 * b0;
      _mm512_mask_storeu_pd(c + i, k, p * d0 - q * d1), _mm512_mask_storeu_pd(s + i, k, p * d1 + q * d0);
    }
  }

  // one round: its part of U, and the coordinates z moved in place
  double round(int s, double *z) {
    const Round &Q = N.R[s];
    const int C = N.C, G = N.G, Lt = C * LR, np = n > N.nup ? 2 : 1;
    // sums over the neighbours, what the partners are told, the moves
    double *h = bs.get((size_t)S * (G * (1 + 3) + Lt * 6 + G * 7 + 3)), *v = h + G * S, *q = v + 3 * G * S, *pH = q + 6 * Lt * S, *pA = pH + G * S,
           *pL = pA + 3 * G * S, *xi = pL + 3 * G * S;
    // neighbours within reach: separations and radial functions, one list for each electron and spin of the partner
    const size_t most = (size_t)n * (n + 16);
    int *at = bi.get(2 * n + 1);
    M8 *mk = bm.get((size_t)n * nb);
    double *pool = bl.get(most * (4 + GR)), *pd[3] = {pool, pool + most, pool + 2 * most}, *pr = pool + 3 * most, *pg = pool + 4 * most;
    const D8 L = P(N.L), iL = P(1 / N.L), half = P(N.L / 2), rc = P(N.rc), irc2 = P(1 / (N.rc * N.rc)), two = P(2), one = P(1), zero = _mm512_setzero_pd();
    const D8 reach = P(N.reach), irg2 = P(1 / (N.rg * N.rg));
    D8 U = zero;
    int k = 0;
    for (int i = 0; i < n; i++) {
      const D8 xi_ = P(z[i]), yi = P(z[S + i]), zi = P(z[2 * S + i]);
      const bool mine = i < N.nup;
      const int bi_ = i / 8;
      M8 near[128];
      alignas(64) double dx[1024], dy[1024], dz[1024], rr[1024];
      for (int b = 0; b < nb; b++) {
        D8 a = xi_ - LD(z + 8 * b), c = yi - LD(z + S + 8 * b), d = zi - LD(z + 2 * S + 8 * b);
        a = FN(L, _mm512_roundscale_pd(a * iL, 8), a), c = FN(L, _mm512_roundscale_pd(c * iL, 8), c), d = FN(L, _mm512_roundscale_pd(d * iL, 8), d);
        // the other candidate for the nearest copy: half a side along the two longest components
        const D8 a1 = _mm512_abs_pd(a), c1 = _mm512_abs_pd(c), d1 = _mm512_abs_pd(d), low = _mm512_min_pd(a1, _mm512_min_pd(c1, d1));
        const M8 far = _mm512_cmp_pd_mask(a1 + c1 + d1 - low, half, _CMP_GT_OQ);
        const M8 lx = _mm512_cmp_pd_mask(a1, low, _CMP_EQ_OQ), ly = _mm512_cmp_pd_mask(c1, low, _CMP_EQ_OQ) & ~lx, lz = ~(lx | ly);
        const D8 sgn = P(-0.0);
        a = _mm512_mask_sub_pd(a, far & ~lx, a, _mm512_or_pd(half, _mm512_and_pd(sgn, a)));
        c = _mm512_mask_sub_pd(c, far & ~ly, c, _mm512_or_pd(half, _mm512_and_pd(sgn, c)));
        d = _mm512_mask_sub_pd(d, far & ~lz, d, _mm512_or_pd(half, _mm512_and_pd(sgn, d)));
        const D8 r2 = a * a + c * c + d * d, r = _mm512_sqrt_pd(r2);
        _mm512_store_pd(dx + 8 * b, a), _mm512_store_pd(dy + 8 * b, c), _mm512_store_pd(dz + 8 * b, d), _mm512_store_pd(rr + 8 * b, r);
        near[b] = _mm512_cmp_pd_mask(r, reach, _CMP_LT_OQ) & in[b];
        if (b > bi_) continue;
        // the pair function, partners before i
        const M8 on = _mm512_cmp_pd_mask(r, rc, _CMP_LT_OQ) & (b == bi_ ? (1 << (i & 7)) - 1 : 255);
        if (!on) continue;
        const D8 w = one - r2 * irc2, w3 = w * w * w, t = r * two;
        const __m512i j = _mm512_cvttpd_epi64(t);
        const D8 y = t - _mm512_roundscale_pd(t, 11);
        const M8 same = mine ? up[b] : ~up[b];
        auto coef = [&](int m) {
          const double *p = Q.u[0][m];
          D8 o = _mm512_permutex2var_pd(LD(p), j, LD(p + 8));
          if (C == 2 && (M8)~same) {
            p = Q.u[1][m];
            o = _mm512_mask_blend_pd(same, _mm512_permutex2var_pd(LD(p), j, LD(p + 8)), o);
          }
          return o;
        };
        D8 f = FM(FM(FM(coef(3), y, coef(2)), y, coef(1)), y, coef(0));
        if (!s) {
          const D8 iz = _mm512_mask_blend_pd(same, P(-1 / N.size[1]), P(-1 / N.size[0])), sl = _mm512_mask_blend_pd(same, P(-N.cusp[1] * N.size[1]), P(-N.cusp[0] * N.size[0]));
          f = FM(sl, _ZGVeN8v_exp(r * iz), f);
        }
        U = _mm512_mask_add_pd(U, on, U, f * w3);
      }
      near[bi_] &= ~(1 << (i & 7));
      for (int part = 0; part < np; part++) {
        at[2 * i + part] = k;
        const int b0 = part ? N.nup / 8 : 0, b1 = part ? nb : (N.nup + 7) / 8;
        for (int b = b0; b < b1; b++) {
          const M8 m = near[b] & (part ? ~up[b] : up[b]);
          if (!m) continue;
          ST(pd[0] + k, _mm512_maskz_compress_pd(m, _mm512_load_pd(dx + 8 * b)));
          ST(pd[1] + k, _mm512_maskz_compress_pd(m, _mm512_load_pd(dy + 8 * b)));
          ST(pd[2] + k, _mm512_maskz_compress_pd(m, _mm512_load_pd(dz + 8 * b)));
          ST(pr + k, _mm512_maskz_compress_pd(m, _mm512_load_pd(rr + 8 * b)));
          k += __builtin_popcount(m);
        }
        while (k & 7) pd[0][k] = pd[1][k] = pd[2][k] = 0, pr[k++] = N.rg; // fills up the last vector: the functions vanish there
      }
      if (np == 1) at[2 * i + 1] = k;
      memcpy(mk + (size_t)i * nb, near, nb);
      // the radial functions and the sums h, v, Q
      for (int part = 0; part < np; part++) {
        const int from = at[2 * i + part], to = part || np == 1 ? k : at[2 * i + 1], ch = C == 1 ? 0 : (mine != (part == 0)) * GR, tl = C == 1 ? 0 : (mine != (part == 0)) * LR;
        D8 a0[GR], a1[GR], a2[GR], a3[GR], T[LR][6];
        for (int l = 0; l < GR; l++) a0[l] = a1[l] = a2[l] = a3[l] = zero;
        for (int l = 0; l < LR; l++) for (int m = 0; m < 6; m++) T[l][m] = zero;
        for (int p = from; p < to; p += 8) {
          const D8 r = LD(pr + p), X = LD(pd[0] + p), Y = LD(pd[1] + p), Z = LD(pd[2] + p), w = _mm512_max_pd(one - r * r * irg2, zero), w3 = w * w * w, t = r * two;
          const __m512i j = _mm512_cvttpd_epi64(t);
          const D8 y = t - _mm512_roundscale_pd(t, 11);
          D8 f[GR];
          for (int l = 0; l < GR; l++) {
            const double *c = N.g[l][0];
            f[l] = w3 * FM(FM(FM(_mm512_permutexvar_pd(j, LD(c + 3 * GP)), y, _mm512_permutexvar_pd(j, LD(c + 2 * GP))), y, _mm512_permutexvar_pd(j, LD(c + GP))), y, _mm512_permutexvar_pd(j, LD(c)));
            ST(pg + (size_t)p * GR + 8 * l, f[l]);
          }
          for (int l = 0; l < GR; l++) a0[l] = a0[l] + f[l], a1[l] = FM(f[l], X, a1[l]), a2[l] = FM(f[l], Y, a2[l]), a3[l] = FM(f[l], Z, a3[l]);
          const D8 xx = X * X, xy = X * Y, xz = X * Z, yy = Y * Y, yz = Y * Z, zz = Z * Z;
          for (int l = 0; l < LR; l++)
            T[l][0] = FM(f[l], xx, T[l][0]), T[l][1] = FM(f[l], xy, T[l][1]), T[l][2] = FM(f[l], xz, T[l][2]), T[l][3] = FM(f[l], yy, T[l][3]),
            T[l][4] = FM(f[l], yz, T[l][4]), T[l][5] = FM(f[l], zz, T[l][5]);
        }
        // h (6), v (18) and Q (18) in one go
        alignas(64) double o[48];
        D8 all[48];
        for (int l = 0; l < GR; l++) all[l] = a0[l], all[6 + 3 * l] = a1[l], all[7 + 3 * l] = a2[l], all[8 + 3 * l] = a3[l];
        for (int l = 0; l < LR; l++) for (int m = 0; m < 6; m++) all[24 + 6 * l + m] = T[l][m];
        for (int l = 42; l < 48; l++) all[l] = zero;
        for (int l = 0; l < 48; l += 8) _mm512_store_pd(o + l, sums(all + l));
        for (int l = 0; l < GR; l++) h[(ch + l) * S + i] = o[l] - Q.h0[ch + l];
        for (int l = 0; l < 3 * GR; l++) v[(3 * ch + l) * S + i] = o[6 + l];
        for (int l = 0; l < 6 * LR; l++) q[(6 * tl + l) * S + i] = o[24 + l];
      }
      if (C == 2 && np == 1) { // no electron of the other spin
        for (int l = 0; l < GR; l++) h[(GR + l) * S + i] = -Q.h0[GR + l], v[3 * (GR + l) * S + i] = v[(3 * (GR + l) + 1) * S + i] = v[(3 * (GR + l) + 2) * S + i] = 0;
        for (int l = 0; l < LR; l++) for (int m = 0; m < 6; m++) q[((LR + l) * 6 + m) * S + i] = 0;
      }
    }
    at[2 * n] = k;
    double u = sum(U);
    for (int a = 0; a < G * 4 + Lt * 6; a++) for (int i = n; i < S; i++) h[a * S + i] = 0;

    // what each electron adds to U by itself, its own part of the move, and what it tells its partners
    const D8 iw2 = P(1 / (Q.tw * Q.tw));
    D8 Uw = zero;
    for (int b = 0; b < nb; b++) {
      D8 H[GM], V[GM][3], T[LM][6], w = zero, X[3] = {zero, zero, zero};
      for (int l = 0; l < G; l++) { H[l] = LD(h + l * S + 8 * b); for (int c = 0; c < 3; c++) V[l][c] = LD(v + (3 * l + c) * S + 8 * b); }
      for (int l = 0; l < Lt; l++) for (int m = 0; m < 6; m++) T[l][m] = LD(q + (6 * l + m) * S + 8 * b);
      for (int l = 0, m = 0; l < G; l++) {
        D8 t = zero, y[3] = {zero, zero, zero};
        for (int j = l; j < G; j++, m++) { t = FM(P(Q.H[m]), H[j], t); for (int c = 0; c < 3; c++) y[c] = FM(P(Q.V[m]), V[j][c], y[c]); }
        w = w + t * H[l] + y[0] * V[l][0] + y[1] * V[l][1] + y[2] * V[l][2];
      }
      for (int l = 0, m = 0; l < Lt; l++) {
        D8 y[6] = {zero, zero, zero, zero, zero, zero};
        for (int j = l; j < Lt; j++, m++) for (int c = 0; c < 6; c++) y[c] = FM(P(Q.W[m]), T[j][c], y[c]);
        w = w + y[0] * T[l][0] + y[3] * T[l][3] + y[5] * T[l][5] + two * (y[1] * T[l][1] + y[2] * T[l][2] + y[4] * T[l][4]);
      }
      Uw = Uw + _mm512_maskz_mov_pd(in[b], w / _mm512_sqrt_pd(one + w * w * iw2));
      for (int l = 0; l < G; l++) {
        D8 t = P(Q.e[l]), f = zero, g[3] = {zero, zero, zero}, m[3] = {zero, zero, zero};
        for (int j = 0; j < G; j++) {
          const int e = l * G + j;
          t = FM(P(Q.E[e]), H[j], t), f = FM(P(Q.C[e]), H[j], f);
          for (int c = 0; c < 3; c++) g[c] = FM(P(Q.A[e]), V[j][c], g[c]), m[c] = FM(P(Q.L[e]), V[j][c], m[c]);
        }
        for (int c = 0; c < 3; c++) X[c] = FM(t, V[l][c], X[c]), ST(pA + (3 * l + c) * S + 8 * b, g[c]), ST(pL + (3 * l + c) * S + 8 * b, m[c]);
        ST(pH + l * S + 8 * b, f);
      }
      for (int l = 0; l < Lt; l++) {
        D8 y[3] = {zero, zero, zero};
        for (int j = 0; j < G; j++) for (int c = 0; c < 3; c++) y[c] = FM(P(Q.B[l * G + j]), V[j][c], y[c]);
        X[0] = X[0] + T[l][0] * y[0] + T[l][1] * y[1] + T[l][2] * y[2];
        X[1] = X[1] + T[l][1] * y[0] + T[l][3] * y[1] + T[l][4] * y[2];
        X[2] = X[2] + T[l][2] * y[0] + T[l][4] * y[1] + T[l][5] * y[2];
      }
      for (int c = 0; c < 3; c++) ST(xi + c * S + 8 * b, X[c]);
    }
    u += sum(Uw);

    // electron j tells its partners: xi_i += sum_l g_l ((pH_l + pL_l . d) d + pA_l), d = z_i - z_j, the lists of j hold -d
    alignas(64) double o[3][1040];
    for (int j = 0; j < n; j++) {
      const M8 *near = mk + (size_t)j * nb;
      for (int part = 0; part < np; part++) {
        const int from = at[2 * j + part], to = at[2 * j + part + 1], ch = C == 1 ? 0 : ((j < N.nup) != (part == 0)) * GR;
        D8 a[GR][7];
        for (int l = 0; l < GR; l++) {
          const int m = ch + l;
          a[l][0] = P(pH[m * S + j]);
          for (int c = 0; c < 3; c++) a[l][1 + c] = P(pL[(3 * m + c) * S + j]), a[l][4 + c] = P(pA[(3 * m + c) * S + j]);
        }
        for (int p = from; p < to; p += 8) {
          const double *g = pg + (size_t)p * GR;
          D8 t[7];
          { const D8 f = LD(g); for (int c = 0; c < 7; c++) t[c] = f * a[0][c]; }
          for (int l = 1; l < GR; l++) { const D8 f = LD(g + 8 * l); for (int c = 0; c < 7; c++) t[c] = FM(f, a[l][c], t[c]); }
          const D8 X = LD(pd[0] + p), Y = LD(pd[1] + p), Z = LD(pd[2] + p), f = t[0] - t[1] * X - t[2] * Y - t[3] * Z;
          ST(o[0] + p - from, FN(f, X, t[4])), ST(o[1] + p - from, FN(f, Y, t[5])), ST(o[2] + p - from, FN(f, Z, t[6]));
        }
        int m = 0;
        const int b0 = part ? N.nup / 8 : 0, b1 = part ? nb : (N.nup + 7) / 8;
        for (int b = b0; b < b1; b++) {
          const M8 w = near[b] & (part ? ~up[b] : up[b]);
          for (int c = 0; c < 3; c++) { double *y = xi + c * S + 8 * b; ST(y, LD(y) + _mm512_maskz_expandloadu_pd(w, o[c] + m)); }
          m += __builtin_popcount(w);
        }
      }
    }
    double *add = nullptr;
    if (!s) u += density(z, &add);
    const D8 ix2 = P(1 / (Q.tx * Q.tx));
    for (int b = 0; b < nb; b++) {
      const D8 a = LD(xi + 8 * b), c = LD(xi + S + 8 * b), d = LD(xi + 2 * S + 8 * b), f = one / _mm512_sqrt_pd(one + (a * a + c * c + d * d) * ix2);
      ST(z + 8 * b, FM(a, f, LD(z + 8 * b))), ST(z + S + 8 * b, FM(c, f, LD(z + S + 8 * b))), ST(z + 2 * S + 8 * b, FM(d, f, LD(z + 2 * S + 8 * b)));
    }
    if (add) for (int i = 0; i < 3 * S; i += 8) ST(z + i, LD(z + i) + LD(add + i));
    return u;
  }

  // density waves of the coordinates z, between the two spins: their part of U, and the move they give
  double density(const double *z, double **add) {
    if (!N.nd) return 0;
    int M = 1;
    for (int g : N.kd) M = std::max(M, std::abs(g));
    const double *t = phases(z, M), f = 2 * M_PI / N.L;
    double *mv = bw.get(5 * S), *c = mv + 3 * S, *s = c + S, u = 0;
    memset(mv, 0, 3 * S * sizeof(double));
    for (int k = 0; k < N.nd; k++) {
      wave(t, M, &N.kd[3 * k], 0, n, c, s);
      D8 A[2] = {_mm512_setzero_pd(), _mm512_setzero_pd()}, B[2] = {A[0], A[0]};
      for (int b = 0; b < nb; b++) {
        const D8 x = _mm512_maskz_loadu_pd(in[b], c + 8 * b), y = _mm512_maskz_loadu_pd(in[b], s + 8 * b);
        A[0] = _mm512_mask_add_pd(A[0], up[b], A[0], x), B[0] = _mm512_mask_add_pd(B[0], up[b], B[0], y);
        A[1] = _mm512_mask_add_pd(A[1], ~up[b], A[1], x), B[1] = _mm512_mask_add_pd(B[1], ~up[b], B[1], y);
      }
      const double a[2] = {sum(A[0]), sum(A[1])}, d[2] = {sum(B[0]), sum(B[1])}, *w = &N.du[4 * k], *m = &N.dm[4 * k];
      double X[2], Y[2];
      for (int i = 0; i < 2; i++) {
        u += a[i] * (w[2 * i] * a[0] + w[2 * i + 1] * a[1]) + d[i] * (w[2 * i] * d[0] + w[2 * i + 1] * d[1]);
        X[i] = m[2 * i] * a[0] + m[2 * i + 1] * a[1], Y[i] = m[2 * i] * d[0] + m[2 * i + 1] * d[1];
      }
      const int *g = &N.kd[3 * k];
      for (int b = 0; b < nb; b++) {
        const D8 y = _mm512_mask_blend_pd(up[b], P(X[1]), P(X[0])) * _mm512_maskz_loadu_pd(in[b], s + 8 * b) - _mm512_mask_blend_pd(up[b], P(Y[1]), P(Y[0])) * _mm512_maskz_loadu_pd(in[b], c + 8 * b);
        for (int e = 0; e < 3; e++) if (g[e]) { double *o = mv + e * S + 8 * b; ST(o, FM(P(f * g[e]), y, LD(o))); }
      }
    }
    *add = mv;
    return u;
  }

  // the determinants of the plane waves at the last coordinates, and the lifts
  double determinants(const double *z) {
    double val = 0;
    sg = 1;
    const double *t = phases(z, N.M);
    double *past[2] = {nullptr, nullptr};
    if (N.nq) { past[0] = bt.get((size_t)2 * 8 * N.nq); past[1] = past[0] + (size_t)8 * N.nq; memset(past[0], 0, (size_t)2 * 8 * N.nq * sizeof(double)); }
    for (int s = 0; s < (N.nup < n ? 2 : 1); s++) {
      const int m = N.count(s), lo = s ? N.nup : 0, H = N.orb[s].size() / 3, Sm = (m + 7) / 8 * 8;
      double *A = ba.get((size_t)Sm * m);
      for (int i = 0; i < m; i++) A[i] = 1;
      for (int h = 0; h < H; h++) wave(t, N.M, &N.orb[s][3 * h], lo, m, A + (size_t)(1 + h) * Sm, A + (size_t)(1 + H + h) * Sm);
      for (int j = 0; j < m; j++) for (int i = m; i < Sm; i++) A[(size_t)j * Sm + i] = 0;
      int *pv = bv.get(Sm);
      double *X = bx.get((size_t)24 * (Sm + 8));
      if (!factor(A, Sm, m, pv, X)) { sg = 0; return -INFINITY; }
      double p = 1;
      int e = 0;
      for (int i = 0; i < m; i++) { // the product in ranges that cannot overflow
        const double d = A[(size_t)i * Sm + i];
        if ((d < 0) != (pv[i] != i)) sg = -sg;
        int x;
        p = std::frexp(p * std::fabs(d), &x), e += x;
      }
      val += std::log(p) + e * M_LN2;
      if (!N.nq) continue;
      const Lift &l = N.lf[s];
      double *F = bf.get((size_t)2 * l.nk * Sm);
      for (int k = 0; k < l.nk; k++) wave(t, N.M, &l.K[3 * k], lo, m, F + (size_t)2 * k * Sm, F + (size_t)(2 * k + 1) * Sm);
      // K at the electrons is a sum of the filled waves 1, cos, sin. Its weights, twelve K at a time, and from them those of the waves
      // exp(i k y), k = 0, +h, -h: real and imaginary part. x: cos K then sin K, for each of two K
      const int width = 2 * m;
      double *r = br.get((size_t)(l.nk + 12) * width);
      for (int k0 = 0; k0 < l.nk; k0 += 12) {
        const int most = std::min(24, 2 * (l.nk - k0));
        memset(X, 0, (size_t)24 * Sm * sizeof(double));
        for (int c = 0; c < most; c++) { const double *f = F + (size_t)(2 * k0 + c) * Sm; for (int i = 0; i < m; i++) X[24 * i + c] = f[i]; }
        for (int i = 0; i < m; i++) if (pv[i] != i) for (int c = 0; c < 24; c += 8) {
          double *a = X + 24 * i + c, *b = X + 24 * pv[i] + c;
          const D8 u = _mm512_load_pd(a), v = _mm512_load_pd(b);
          _mm512_store_pd(a, v), _mm512_store_pd(b, u);
        }
        lower<3>(A, Sm, m, X), upper<3>(A, Sm, m, X);
        auto put = [&](int col, const double *v) { for (int c = 0; c < 12; c++) _mm_storeu_pd(r + (size_t)(k0 + c) * width + 2 * col, _mm_loadu_pd(v + 2 * c)); };
        put(0, X);
        const D8 half = P(.5);
        for (int h = 0; h < H; h++) {
          alignas(64) double a[24], b[24];
          for (int v = 0; v < 24; v += 8) {
            // of cos h: (cos K, sin K) stays, of sin h: times -i, that is (sin K, -cos K)
            const D8 c = half * _mm512_load_pd(X + 24 * (1 + h) + v), d = half * _mm512_permute_pd(_mm512_load_pd(X + 24 * (1 + H + h) + v), 0x55);
            _mm512_store_pd(a + v, _mm512_fmsubadd_pd(P(1), c, d)), _mm512_store_pd(b + v, _mm512_fmaddsub_pd(P(1), c, d));
          }
          put(1 + h, a), put(1 + H + h, b);
        }
      }
      const int *x = l.e.data();
      const double *w = l.w.data();
      for (int k = 0; k < l.nl; k++, x += 3) {
        double *o = past[s] + (size_t)8 * x[1];
        ST(o, FM(_mm512_broadcast_f64x2(_mm_loadu_pd(r + x[0])), LD(w + 8 * x[2]), LD(o)));
      }
    }
    if (N.nq) {
      double y = 1;
      const double *a = past[0], *b = past[1], *F = N.F.data();
      D8 t = _mm512_setzero_pd();
      for (int q = 0; q < N.nq; q++) t = t + LD(F + 8 * q) * LD(a + 8 * q) * LD(b + 8 * q);
      y += sum(t);
      if (y < 0) sg = -sg;
      val += std::log(std::fabs(y));
    }
    return val;
  }

  double value(const double *x) { // x in bohr
    double *z = bz.get(3 * S), u = 0;
    const double a = 1 / N.rs;
    for (int c = 0; c < 3; c++) { for (int i = 0; i < n; i++) z[c * S + i] = x[3 * i + c] * a; for (int i = n; i < S; i++) z[c * S + i] = 0; }
    for (int s = 0; s < N.S; s++) u += round(s, z);
    return u + determinants(z);
  }
};

struct Reader { // the numbers and tables from rounds3d.py, in this order
  const double *d;
  const int *i;
  template <int K> void take(double (&o)[K]) { memcpy(o, d, sizeof o), d += K; }
  void take(std::vector<double> &o, size_t n) { o.assign(d, d + n), d += n; }
  void take(std::vector<int> &o, size_t n) { o.assign(i, i + n), i += n; }
};
extern "C" void *rounds_new(const int *ints, const double *doubles) {
  Net *N = new Net;
  Reader r = {doubles, ints};
  int *o[] = {&N->n, &N->nup, &N->S, &N->C, &N->nd, &N->M, &N->nq};
  for (int *p : o) *p = *r.i++;
  N->G = N->C * GR;
  double *q[] = {&N->L, &N->rc, &N->rg, &N->reach, &N->rs, &N->cusp[0], &N->cusp[1], &N->size[0], &N->size[1]};
  for (double *p : q) *p = *r.d++;
  for (int l = 0; l < GR; l++) for (int m = 0; m < 4; m++) r.take(N->g[l][m]);
  for (int s = 0; s < N->S; s++) {
    Round R = {};
    const int G = N->G, L = N->C * LR;
    for (int c = 0; c < N->C; c++) for (int m = 0; m < 4; m++) r.take(R.u[c][m]);
    auto some = [&](double *o, int n) { memcpy(o, r.d, n * sizeof(double)), r.d += n; };
    some(R.H, G * (G + 1) / 2), some(R.V, G * (G + 1) / 2), some(R.W, L * (L + 1) / 2), some(R.e, G), some(R.E, G * G), some(R.B, L * G);
    some(R.C, G * G), some(R.A, G * G), some(R.L, G * G), some(R.h0, G), some(&R.tw, 1), some(&R.tx, 1);
    N->R.push_back(R);
  }
  r.take(N->kd, 3 * N->nd), r.take(N->du, 4 * N->nd), r.take(N->dm, 4 * N->nd);
  for (int s = 0; s < 2; s++) { const int h = *r.i++; r.take(N->orb[s], 3 * h); }
  if (N->nq) {
    for (Lift &l : N->lf) l.nk = *r.i++, l.nl = *r.i++, l.nc = *r.i++, r.take(l.K, 3 * l.nk), r.take(l.e, 3 * l.nl), r.take(l.w, 8 * l.nc);
    r.take(N->F, 8 * N->nq);
  }
  return N;
}
extern "C" void rounds_free(void *net) { delete (Net *)net; }
extern "C" void rounds_logs(const void *net, int nw, const double *x, double *la, double *sg) {
  const Net &N = *(const Net *)net;
#pragma omp parallel
  {
    Walk w(N);
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nw; k++) la[k] = w.value(x + (size_t)k * 3 * N.n), sg[k] = w.sg;
  }
}
// Metropolis moves with given draws, as heg_kernels.Kernel.moves. A, Ai: the rows of the cell (bohr) and its inverse
extern "C" void rounds_moves(const void *net, const double *A, const double *Ai, int nw, double *R, double *la, int nt, double step, int one,
                             const int *e, const double *d, const double *lu, int *acc) {
  const Net &N = *(const Net *)net;
  const int n = N.n, D = 3 * n;
  auto wrap = [&](double *r) {
    double f[3];
    for (int a = 0; a < 3; a++) f[a] = r[0] * Ai[a] + r[1] * Ai[3 + a] + r[2] * Ai[6 + a], f[a] -= std::floor(f[a]);
    for (int a = 0; a < 3; a++) r[a] = f[0] * A[a] + f[1] * A[3 + a] + f[2] * A[6 + a];
  };
#pragma omp parallel
  {
    Walk w(N);
    std::vector<double> y(D);
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nw; k++) {
      double *r = R + (size_t)k * D, l = la[k];
      int a = 0;
      for (int t = 0; t < nt; t++) {
        const size_t q = (size_t)t * nw + k;
        memcpy(y.data(), r, D * sizeof(double));
        if (one) for (int c = 0; c < 3; c++) y[3 * e[q] + c] += step * d[3 * q + c];
        else for (int i = 0; i < D; i++) y[i] += step * d[q * D + i];
        for (int i = 0; i < D; i += 3) wrap(&y[i]);
        const double m = w.value(y.data());
        if (lu[q] < 2 * (m - l)) memcpy(r, y.data(), D * sizeof(double)), l = m, a++;
      }
      la[k] = l, acc[k] = a;
    }
  }
}
