// The state of state.py compiled: log|psi|, its gradient and its derivatives over the numbers, plain and drifted moves, local energies.
// Double precision, one walker at a time, walkers spread over threads. g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -DDIM=3
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>
using std::vector;
constexpr int D = DIM, D2 = D * (D + 1) / 2; // coordinates, different entries of a symmetric tensor
constexpr double H_ = 0.5;                   // STEP of state.py
constexpr int MF = 24;                       // most sums over neighbours of one kind
constexpr int MS = 4;                        // most stars of the lattice
constexpr int NB = 3, NS = 4;                // LIFT_B, LIFT_S of state.py: times and widths in the law of the lifts
constexpr int NW = 3, MQ = NW * MS;          // WINDOWS of state.py, most sums over the lattice as an electron sees it
constexpr int NT = 3;                        // numbers for the share of the higher waves of an orbital: factors of exp(-x / 6), exp(-x / 3), exp(-x / 1.5), less exp(-x / 0.75)
#define IVDEP _Pragma("GCC ivdep")

#ifndef REAL
#define REAL double
#endif
typedef REAL real; // of the matrices in the Laplacian
template <class T> struct Wide { typedef T type __attribute__((vector_size(64), aligned(sizeof(T)))); enum { lanes = 64 / sizeof(T) }; };
template <class T> int pad(int n) { const int l = Wide<T>::lanes; return (n + l - 1) / l * l; }

struct Round { // numbers of one round; h0, q0: means of the scalars, top: limits of w and of the move
  vector<double> u, H, V, W, e, E, B, C, A, L, J, N, O, x, X, Y, h0, q0; double tw, tx;
};
struct Net {
  int n, nup, S, C, K, G, L, first, ns; // electrons, up, rounds, 1 or 2 kinds of partners, radial functions of u, scalars and vectors, tensors, density-wave shells
  int gr, lr; bool dense;               // radial functions per kind of partner; whether most electrons are within reach of each other
  double box[D], rc, rg, rs;
  vector<double> pts;                 // points of the box
  int np, nw;                         // number of points, density waves
  vector<double> kw; vector<int> ks;  // density waves and their shells
  struct Orb { int nq, ne; vector<double> q, ec, es, w, w0, dw; vector<int> iq, col; } orb[2]; // orbitals of each spin: waves q; entries, sorted by wave: wave, orbital, factors of its cos and sin, its share w = w0 + sum_j t_j dw_j
  bool moves; double Gm[D * D], Pm[D * D], zd[D]; // waves of the lattice, its vectors over 2 pi, sign of the down spins
  double pb, pq; vector<double> po;   // pull towards order: strength, limit, waves with the sign of the down spins
  int nps, npw; vector<int> ps, pm; vector<double> pk, f, m; // stars of these waves: number of stars and waves, star of each wave, waves in a star, D / (waves k^2); factors and moves that depend on their order, 3 numbers each
  vector<double> t, c, b, cs, bs; int nx = 0; vector<Round> R; // cs, bs: the same waves of the spin density, numbers for charge times spin and for spin times spin (nx: shells, 0 without)
  void weights(const vector<double> &c, const vector<double> &x, int k, double (&w)[2][2]) const { const double a = c[k], u = nx ? 2 * x[k] : 0, y = nx ? x[nx + k] : 0; w[0][0] = a + u + y, w[1][1] = a - u + y, w[0][1] = w[1][0] = a - y; } // of a shell between the electrons of two spins
  // t: numbers for the share of the higher waves of an orbital
  int wq = 0; double wide;            // the lattice as each electron sees it: number of sums (stars x windows), where the windows end
  struct Lift { int nk; vector<double> K, w; vector<int> e; } lf[2]; // lifts of one electron, for each spin: empty waves; lifts: positions of the empty and the occupied wave and of the transfer, sign; weights exp(-b d)
  int nq = 0; vector<double> Fs, cq;  // transfers; for each width exp(-s q^2) 2 / volume; numbers of the law
  double kap, self; vector<double> gw; vector<int> gi; int gmax[D]; // Ewald
  vector<double> tab; double tabh;    // erfc(kap r)
  int nsp(int s) const { return s ? n - nup : nup; }
  int round_size() const { return C * K + G * (G + 1) + L * (L + 1) / 2 + G + 4 * G * G + L * G + wq * (wq + 1) / 2 + 3 * wq * G + wq * (wq + 2); }
  double reach() const { return std::max(std::min(rg, (first + gr + 1) * H_), wq ? wide : 0.); } // of the sums over neighbours
  int before() const { return NT + 2 * ns + 4 * nx + 3 * nps * (2 * S + 1) + (nq ? NB * NS : 0); }
  int size() const { return before() + S * round_size(); }
};
// polynomial of a sum of cubic B-splines on every interval of width H_, even at 0: value = c0 + c1 t + c2 t^2 + c3 t^3
static vector<double> pieces(const double *w, int K, int m) {
  vector<double> o(4 * (m + 3), 0.);
  auto get = [&](int k) { k = std::abs(k); return k < K ? w[k] : 0.; };
  for (int i = 0; i < m + 3; i++) {
    double a = get(i - 1), b = get(i), c = get(i + 1), d = get(i + 2); // splines centred at i-1 .. i+2
    if (i == 0) b = get(0);
    o[4 * i] = (a + 4 * b + c) / 6, o[4 * i + 1] = (c - a) / 2, o[4 * i + 2] = (a - 2 * b + c) / 2, o[4 * i + 3] = (d - a + 3 * (b - c)) / 6;
  }
  return o;
}

// C = A B^T for the rows [0,m) of A and [0,q) of B, rows of length l padded to 64 bytes; if sym only one half is computed. B in blocks that stay in the cache
template <class T> static void mulT(const T *A, int la, int m, const T *B, int lb, int q, int l, T *C, int lc, bool sym) {
  typedef typename Wide<T>::type V; const int W = Wide<T>::lanes, block = std::max(4, std::min(256, (int)(400000 / (l * sizeof(T)))) / 4 * 4);
  for (int j0 = 0; j0 < q; j0 += block)
    for (int i = 0; i < m; i += 4)
      for (int j = sym ? std::max(i, j0) : j0; j < std::min(q, j0 + block); j += 4) {
        const int mi = std::min(4, m - i), mj = std::min(4, q - j); V s[4][4] = {}; const T *a[4], *b[4];
        for (int k = 0; k < 4; k++) a[k] = A + (size_t)(i + std::min(k, mi - 1)) * la, b[k] = B + (size_t)(j + std::min(k, mj - 1)) * lb;
        for (int k = 0; k < l; k += W) {
          V b0 = *(const V *)(b[0] + k), b1 = *(const V *)(b[1] + k), b2 = *(const V *)(b[2] + k), b3 = *(const V *)(b[3] + k);
          for (int r = 0; r < 4; r++) { V x = *(const V *)(a[r] + k); s[r][0] += x * b0, s[r][1] += x * b1, s[r][2] += x * b2, s[r][3] += x * b3; }
        }
        for (int r = 0; r < mi; r++) for (int t = 0; t < mj; t++) { T v = 0; for (int k = 0; k < W; k++) v += s[r][t][k]; C[(size_t)(i + r) * lc + j + t] = v; if (sym) C[(size_t)(j + t) * lc + i + r] = v; }
      }
}

// inverse of M (n x n, row stride l) in place by Gauss-Jordan with row exchange; log|det| and sign
static double invert(double *M, int n, int l, double &sign, vector<int> &piv) {
  double la = 0; sign = 1; piv.resize(n);
  for (int k = 0; k < n; k++) {
    int p = k; double m = std::fabs(M[k * l + k]);
    for (int i = k + 1; i < n; i++) if (std::fabs(M[i * l + k]) > m) m = std::fabs(M[i * l + k]), p = i;
    piv[k] = p;
    if (m == 0 || !(m < 1e300)) return -INFINITY;
    if (p != k) { sign = -sign; std::swap_ranges(M + k * l, M + k * l + n, M + p * l); }
    double d = M[k * l + k], e = 1 / d;
    la += std::log(std::fabs(d)); if (d < 0) sign = -sign;
    M[k * l + k] = 1;
    double *a = M + k * l;
#pragma GCC ivdep
    for (int j = 0; j < n; j++) a[j] *= e;
    for (int i = 0; i < n; i++) if (i != k) {
      double f = M[i * l + k]; if (f == 0) continue;
      M[i * l + k] = 0; double *b = M + i * l;
#pragma GCC ivdep
      for (int j = 0; j < n; j++) b[j] -= f * a[j];
    }
  }
  for (int k = n - 1; k >= 0; k--) if (piv[k] != k)
    for (int i = 0; i < n; i++) std::swap(M[i * l + k], M[i * l + piv[k]]);
  return la;
}
// log|det| and sign alone (destroys M)
static double logdet(double *M, int n, int l, double &sign) {
  double la = 0; sign = 1;
  for (int k = 0; k < n; k++) {
    int p = k; double m = std::fabs(M[k * l + k]);
    for (int i = k + 1; i < n; i++) if (std::fabs(M[i * l + k]) > m) m = std::fabs(M[i * l + k]), p = i;
    if (m == 0 || !(m < 1e300)) return -INFINITY;
    if (p != k) { sign = -sign; std::swap_ranges(M + k * l + k, M + k * l + n, M + p * l + k); }
    double d = M[k * l + k], e = 1 / d;
    la += std::log(std::fabs(d)); if (d < 0) sign = -sign;
    const double *a = M + k * l;
    for (int i = k + 1; i < n; i++) {
      double f = M[i * l + k] * e; double *b = M + i * l;
#pragma GCC ivdep
      for (int j = k + 1; j < n; j++) b[j] -= f * a[j];
    }
  }
  return la;
}

struct Walk {
  const Net &N; int n, S; // S: row stride, n padded to 8
  struct Stage { // of one round: coordinates, separations and distances, sums over neighbours (one after the other, each for all electrons), their weights in log|psi|
    vector<double> z, R, r, h, v, Q, fh, fv, fQ, w, xi, mu; vector<double> pu[2];
    vector<double> qs, qv, fq, fp;     // the same for the lattice as an electron sees it: scalars, vectors, their weights
    vector<double> gv, gd, pH, pA, pL; // the radial functions of the neighbours; what an electron tells its partners: C h, A v, L v
    vector<int> nb, cnt; vector<double> nr, ne; // neighbours within reach of the sums: number, distance, separation; for electron i and block 0 from i S on, block 1 after it
  };
  vector<Stage> st; vector<double> x, Y, F, lam, T, tmp; vector<double> M[2], A[2], W[2]; vector<int> piv;
  vector<double> wc, ws; // cos and sin of the density waves
  struct Order { vector<double> c, s, l, A, B, P, R; double Q[MS], W[MS], f1[MS], f2[MS], b0[MS], b1[MS], b2[MS]; }; // of the waves of the lattice, at the coordinates of a round
  vector<Order> od;
  double sg, sh[D], cth[D];
  Walk(const Net &N) : N(N), n(N.n), S((N.n + 7) / 8 * 8), st(N.S), od(N.S + 1) {
    int m = (int)std::ceil(N.rc / H_) + 1;
    for (int s = 0; s < N.S; s++) { Stage &q = st[s];
      q.z.resize(D * S), q.R.resize(D * n * S), q.r.resize(n * S), q.h.resize(N.G * S), q.v.resize(N.G * D * S), q.Q.resize(N.L * D2 * S), q.fh.resize(N.G * S), q.fv.resize(N.G * D * S), q.fQ.resize(N.L * D2 * S);
      q.nb.resize(n * S + 8), q.cnt.assign(2 * n, 0), q.nr.resize(n * S + 8), q.ne.resize(D * (n * S + 8)), q.gv.resize(N.gr * (n * S + 8)), q.gd.resize(N.gr * (n * S + 8)), q.pH.resize(N.G * S), q.pA.resize(N.G * D * S), q.pL.resize(N.G * D * S); q.qs.resize(N.wq * S), q.qv.resize(N.wq * D * S), q.fq.resize(N.wq * S), q.fp.resize(N.wq * D * S), q.w.resize(n), q.xi.resize(D * n), q.mu.resize(D * n); for (int c = 0; c < N.C; c++) q.pu[c] = pieces(&N.R[s].u[c * N.K], N.K, m); }
    x.resize(D * S), Y.resize(D * S), F.resize(D * S), lam.resize(D * S);
  }
  bool same(int i, int j) const { return (i < N.nup) == (j < N.nup); }
  double cusp(int i, int j) const { return N.rs * (same(i, j) ? (D == 3 ? 1. / 4 : 1. / 3) : (D == 3 ? 1. / 2 : 1.)); }
  double csize(int i, int j) const { return (same(i, j) ? 2.4 : 1.5) / std::sqrt(N.rs); }
  int kind(int i, int part) const { return N.C == 1 ? 0 : ((i >= N.nup) != part); } // of partners in block `part`
  struct Near { int at, ct; const int *id; const double *nr, *ne[D]; };
  Near near(const Stage &q, int i, int part) const { // partners in one block: the short list, or everybody where most are within reach
    Near o; const int lo = part ? N.nup : 0, hi = part ? n : N.nup, off = n * S + 8;
    if (N.dense) { o.at = i * S + lo, o.ct = hi - lo, o.id = nullptr, o.nr = &q.r[o.at]; for (int c = 0; c < D; c++) o.ne[c] = &q.R[(c * n + i) * S + lo]; }
    else { o.at = i * S + (part ? q.cnt[2 * i] : 0), o.ct = q.cnt[2 * i + part], o.id = &q.nb[o.at], o.nr = &q.nr[o.at]; for (int c = 0; c < D; c++) o.ne[c] = &q.ne[c * off + o.at]; }
    return o;
  }
  static int ix(int a, int b) { return a <= b ? a * D - a * (a - 1) / 2 + b - a : ix(b, a); }

  void pairs(Stage &q) {
    const double *z = q.z.data();
    for (int i = 0; i < n; i++) {
      double *ri = &q.r[i * S], *e[D]; for (int c = 0; c < D; c++) e[c] = &q.R[(c * n + i) * S];
      IVDEP for (int j = 0; j < n; j++) ri[j] = 1e30;
      for (int a = 0; a < N.np; a++) {
        const double *pt = &N.pts[a * D];
        IVDEP for (int j = 0; j < n; j++) {
          double d[D], s = 0;
          for (int c = 0; c < D; c++) { double t = z[c * S + i] - z[c * S + j] - pt[c]; t -= N.box[c] * std::rint(t / N.box[c]); d[c] = t; s += t * t; }
          bool b = s < ri[j];
          for (int c = 0; c < D; c++) e[c][j] = b ? d[c] : e[c][j];
          ri[j] = b ? s : ri[j];
        }
      }
      IVDEP for (int j = 0; j < n; j++) ri[j] = std::sqrt(ri[j]);
      ri[i] = 2 * N.rc; // no pair with itself
      if (!N.G) continue;
      const double reach = N.reach(); int k = i * S, *id = q.nb.data(); double *a = q.nr.data(), *b = q.ne.data(); const int off = n * S + 8;
      for (int part = 0; part < 2; part++) { const int k0 = k; for (int j = part ? N.nup : 0; j < (part ? n : N.nup); j++) { id[k] = j, a[k] = ri[j]; for (int c = 0; c < D; c++) b[c * off + k] = e[c][j]; k += ri[j] < reach; } q.cnt[2 * i + part] = k - k0; }
    }
  }
  // sum of a radial function: f, f' / r, f'' at distances r
  template <int LV> static inline void piece(const double *P, double r, double irc2, double &f, double &d1, double &d2) {
    double t = r * (1 / H_); int k = (int)t; double y = t - k;
    double c0 = P[4 * k], c1 = P[4 * k + 1], c2 = P[4 * k + 2], c3 = P[4 * k + 3];
    double s = c0 + y * (c1 + y * (c2 + y * c3)), q = 1 - r * r * irc2, q2 = q * q;
    f = s * q2 * q;
    if (LV) {
      double s1 = (c1 + y * (2 * c2 + y * 3 * c3)) / H_, s2 = (2 * c2 + 6 * c3 * y) / (H_ * H_), C1 = -6 * irc2 * q2; // C' / r
      d1 = s1 / r * q2 * q + s * C1;
      d2 = s2 * q2 * q + 2 * s1 * C1 * r + s * (C1 + 24 * irc2 * irc2 * r * r * q);
    }
  }
  static inline double bump(double t) { t = std::fabs(t); double a = 2 - t; return t < 1 ? 2. / 3 - t * t + t * t * t / 2 : t < 2 ? a * a * a / 6 : 0.; }
  static inline double bump1(double t) { double s = t < 0 ? -1. : 1.; t = std::fabs(t); double a = 2 - t; return s * (t < 1 ? -2 * t + 1.5 * t * t : t < 2 ? -a * a / 2 : 0.); }
  static inline double bump2(double t) { t = std::fabs(t); return t < 1 ? -2 + 3 * t : t < 2 ? 2 - t : 0.; }

  // radial function k and its derivative over r, zero from rc on
  static inline void shape(double r, int k, double irc2, double &f, double &d) { // d = f' / r
    double t = r * (1 / H_), z = 1 - r * r * irc2; z = z > 0 ? z : 0; double B = bump(t - k), B1 = bump1(t - k);
    if (k == 1) B += bump(t + 1), B1 += bump1(t + 1);
    f = B * z * z * z, d = B1 / (H_ * r) * z * z * z - 6 * irc2 * z * z * B;
  }
  static inline double shape0(double r, int k, double irc2) { double t = r * (1 / H_), z = 1 - r * r * irc2; z = z > 0 ? z : 0; return (bump(t - k) + (k == 1 ? bump(t + 1) : 0.)) * z * z * z; }
  static inline void shape2(double r, int k, double irc2, double &f, double &d1, double &d2) { // f, f' / r, f''
    double t = r / H_, z = 1 - r * r * irc2; if (z <= 0) { f = d1 = d2 = 0; return; }
    double b = bump(t - k), b1 = bump1(t - k) / H_, b2 = bump2(t - k) / (H_ * H_); if (k == 1) b += bump(t + 1), b1 += bump1(t + 1) / H_, b2 += bump2(t + 1) / (H_ * H_);
    double z3 = z * z * z, z1 = -6 * irc2 * z * z * r, z2 = -6 * irc2 * z * z + 24 * irc2 * irc2 * r * r * z;
    f = b * z3, d1 = (b1 * z3 + b * z1) / r, d2 = b2 * z3 + 2 * b1 * z1 + b * z2;
  }

  void phases(bool jac) { // where the lattice sits
    for (int a = 0; a < D; a++) sh[a] = 0; if (jac) T.assign(D * D * S, 0.); // T: d shift_a / d x_kc
    if (!N.moves) return;
    tmp.resize(4 * S); double *cs = &tmp[0], *sn = &tmp[S];
    for (int m = 0; m < D; m++) {
      double C = 0, Sn = 0;
      IVDEP for (int k = 0; k < n; k++) { double t = 0; for (int c = 0; c < D; c++) t += N.Gm[m * D + c] * x[c * S + k]; cs[k] = std::cos(t), sn[k] = std::sin(t); }
      for (int k = 0; k < n; k++) { double z = k < N.nup ? 1. : N.zd[m]; C += z * cs[k], Sn += z * sn[k]; }
      double th = std::atan2(Sn, C), q = C * C + Sn * Sn;
      for (int a = 0; a < D; a++) sh[a] += th * N.Pm[m * D + a];
      if (!jac) continue;
      double c2 = 0, s2 = 0, g2 = 0;
      for (int c = 0; c < D; c++) g2 += N.Gm[m * D + c] * N.Gm[m * D + c];
      for (int k = 0; k < n; k++) {
        double z = k < N.nup ? 1. : N.zd[m], t = z * (C * cs[k] + Sn * sn[k]) / q;
        for (int a = 0; a < D; a++) for (int c = 0; c < D; c++) T[(a * D + c) * S + k] += N.Pm[m * D + a] * N.Gm[m * D + c] * t;
        c2 += cs[k] * cs[k] - sn[k] * sn[k], s2 += 2 * cs[k] * sn[k];
      }
      cth[m] = g2 * (s2 * (C * C - Sn * Sn) - c2 * 2 * C * Sn) / (q * q); // Laplacian of the phase
    }
  }
  // orbital j of electron i: sum over its waves q of mix(x) cos(q y_i + phase); derivatives over y
  vector<double> oc[2], os[2]; // cos and sin of the waves
  void orbitals(int s, int lv, vector<double> &M, vector<double> *d1, vector<double> *d2) {
    const Net::Orb &q = N.orb[s]; const int m = N.nsp(s), lo = s ? N.nup : 0, Sm = (m + 7) / 8 * 8, n1 = lv ? D : 0, n2 = lv > 1 ? D2 : 0;
    static thread_local vector<double> t; t.assign((1 + n1 + n2) * m * Sm, 0.); oc[s].resize(q.nq * Sm), os[s].resize(q.nq * Sm); // rows: orbitals
    for (int u = 0, e = 0; u < q.nq; u++) {
      const double *K = &q.q[u * D]; double *cs = &oc[s][u * Sm], *sn = &os[s][u * Sm];
      IVDEP for (int i = 0; i < m; i++) { double a = 0; for (int c = 0; c < D; c++) a += K[c] * Y[c * S + lo + i]; cs[i] = std::cos(a), sn[i] = std::sin(a); }
      for (; e < q.ne && q.iq[e] == u; e++) {
        const double a = q.w[e] * q.ec[e], b = q.w[e] * q.es[e];
        double *o = &t[q.col[e] * Sm]; const size_t next = (size_t)m * Sm; IVDEP for (int i = 0; i < m; i++) o[i] += a * cs[i] + b * sn[i];
        for (int c = 0; c < n1; c++) { double *g = o + (1 + c) * next; const double x1 = K[c] * b, x2 = -K[c] * a; IVDEP for (int i = 0; i < m; i++) g[i] += x1 * cs[i] + x2 * sn[i]; }
        if (n2) for (int c = 0, l = 0; c < D; c++) for (int d = c; d < D; d++, l++) { double *g = o + (1 + D + l) * next; const double x1 = -K[c] * K[d] * a, x2 = -K[c] * K[d] * b; IVDEP for (int i = 0; i < m; i++) g[i] += x1 * cs[i] + x2 * sn[i]; }
      }
    }
    M.assign(m * Sm, 0.); if (n1) d1->assign(n1 * m * Sm, 0.); if (n2) d2->assign(n2 * m * Sm, 0.);
    for (int l = 0; l < 1 + n1 + n2; l++) { const double *in = &t[(size_t)l * m * Sm]; double *out = l == 0 ? &M[0] : l <= n1 ? &(*d1)[(l - 1) * m * Sm] : &(*d2)[(l - 1 - n1) * m * Sm];
      for (int a = 0; a < m; a += 16) for (int j = 0; j < m; j++) for (int i = a; i < std::min(m, a + 16); i++) out[i * Sm + j] = in[j * Sm + i]; }
  }
  void mixing(int s, double *o) const { // derivatives of log|det| over the mixing numbers; M: the inverse
    const Net::Orb &q = N.orb[s]; const int m = N.nsp(s), Sm = (m + 7) / 8 * 8;
    for (int e = 0; e < q.ne; e++) if (q.w0[e] < 1) { const double *cs = &oc[s][q.iq[e] * Sm], *sn = &os[s][q.iq[e] * Sm], *y = &M[s][q.col[e] * Sm], a = q.ec[e], b = q.es[e]; double t = 0; IVDEP for (int i = 0; i < m; i++) t += (a * cs[i] + b * sn[i]) * y[i];
      for (int j = 0; j < NT; j++) o[j] += q.dw[e * NT + j] * t; }
  }

  struct Two { double C[2], S[2]; };
  Two two(const double *cs, const double *sn) const { Two t = {}; for (int i = 0; i < n; i++) t.C[i >= N.nup] += cs[i], t.S[i >= N.nup] += sn[i]; return t; } // sums over the electrons of each spin

  // one round forwards: returns its part of U, writes the moved coordinates
  double forward(int s, double *out) {
    Stage &q = st[s]; const Round &P = N.R[s]; const int G = N.G, L = N.L; const double irc2 = 1 / (N.rc * N.rc), irg2 = 1 / (N.rg * N.rg), rc = N.rc; double U = 0;
    pairs(q), around(s); std::fill(q.h.begin(), q.h.end(), 0.), std::fill(q.v.begin(), q.v.end(), 0.), std::fill(q.Q.begin(), q.Q.end(), 0.);
    for (int i = 0; i < n; i++) for (int part = 0; part < 2; part++) {
      const int lo = part ? N.nup : 0, hi = part ? n : N.nup, kd = kind(i, part); if (lo == hi) continue;
      const double *ri = &q.r[i * S], *e[D], *pu = q.pu[kd].data(); for (int c = 0; c < D; c++) e[c] = &q.R[(c * n + i) * S];
      const double cz = csize(i, lo), sl = s ? 0. : -cusp(i, lo) * cz; double t0 = 0;
      IVDEP for (int j = lo; j < hi; j++) {
        bool on = ri[j] < rc; double rr = on ? ri[j] : 0.5 * rc, f, d1, d2, z = 1 - rr * rr * irc2; piece<0>(pu, rr, irc2, f, d1, d2);
        t0 += on ? f + sl * std::exp(-rr / cz) * z * z * z : 0.;
      }
      U += t0 / 2;
      const Near nn = near(q, i, part); const int at = nn.at, ct = N.G ? nn.ct : 0, off = n * S + 8; const double *nr = nn.nr, *const *ne = nn.ne;
      for (int l = 0; l < N.gr; l++) {
        const int k = N.first + l, a = kd * N.gr + l, b = kd * N.lr + l; double s0 = 0, s1[D] = {}, s2[D2] = {}, *gv = &q.gv[l * off + at], *gd = &q.gd[l * off + at];
        if (slopes) IVDEP for (int j = 0; j < ct; j++) shape(nr[j], k, irg2, gv[j], gd[j]); else IVDEP for (int j = 0; j < ct; j++) gv[j] = shape0(nr[j], k, irg2);
        if (l < N.lr) {
          IVDEP for (int j = 0; j < ct; j++) { double f = gv[j]; s0 += f; for (int c = 0; c < D; c++) s1[c] += f * ne[c][j]; for (int c = 0, m = 0; c < D; c++) for (int d = c; d < D; d++, m++) s2[m] += f * ne[c][j] * ne[d][j]; }
          for (int m = 0; m < D2; m++) q.Q[(b * D2 + m) * S + i] += s2[m];
        } else
          IVDEP for (int j = 0; j < ct; j++) { double f = gv[j]; s0 += f; for (int c = 0; c < D; c++) s1[c] += f * ne[c][j]; }
        q.h[a * S + i] += s0; for (int c = 0; c < D; c++) q.v[(a * D + c) * S + i] += s1[c];
      }
    }
    std::copy(q.z.begin(), q.z.end(), out);
    if (G) { // what the partners are told
      std::fill(q.pH.begin(), q.pH.end(), 0.), std::fill(q.pA.begin(), q.pA.end(), 0.), std::fill(q.pL.begin(), q.pL.end(), 0.);
      for (int l = 0; l < G; l++) for (int m = 0; m < G; m++) { const double a = P.C[l * G + m], b = P.A[l * G + m], c = P.L[l * G + m]; double *o = &q.pH[l * S]; const double *h = &q.h[m * S];
        IVDEP for (int i = 0; i < n; i++) o[i] += a * (h[i] - P.h0[m]);
        for (int d = 0; d < D; d++) { double *y = &q.pA[(l * D + d) * S], *z = &q.pL[(l * D + d) * S]; const double *v = &q.v[(m * D + d) * S]; IVDEP for (int i = 0; i < n; i++) y[i] += b * v[i], z[i] += c * v[i]; } }
    }
    for (int i = 0; i < n && G; i++) {
      double h[MF], v[MF][D], Q[MF][D][D]; load(q, P, i, h, v, Q); double w = 0, xi[D] = {}, x2 = 0;
      for (int l = 0, k = 0; l < G; l++) for (int m = l; m < G; m++, k++) { double t = 0; for (int c = 0; c < D; c++) t += v[l][c] * v[m][c]; w += P.H[k] * h[l] * h[m] + P.V[k] * t; }
      for (int l = 0, k = 0; l < L; l++) for (int m = l; m < L; m++, k++) { double t = 0; for (int c = 0; c < D; c++) for (int d = 0; d < D; d++) t += Q[l][c][d] * Q[m][c][d]; w += P.W[k] * t; }
      for (int l = 0; l < G; l++) { double t = P.e[l]; for (int m = 0; m < G; m++) t += P.E[l * G + m] * h[m]; for (int c = 0; c < D; c++) xi[c] += t * v[l][c]; }
      for (int l = 0; l < L; l++) for (int c = 0; c < D; c++) { double t = 0; for (int m = 0; m < G; m++) t += P.B[l * G + m] * v[m][c]; for (int d = 0; d < D; d++) xi[d] += Q[l][d][c] * t; }
      if (const int M = N.wq) { double y[MF + MQ], p[MQ][D]; view(q, P, i, h, y, p); const double *a = y + G; // the lattice around the electron
        for (int l = 0, k = 0; l < M; l++) { double t = P.J[l], u = P.x[l]; for (int m = 0; m < G; m++) t += P.O[l * G + m] * h[m]; for (int m = l; m < M; m++, k++) t += P.N[k] * a[m]; w += t * a[l];
          for (int m = 0; m < G + M; m++) u += P.X[l * (G + M) + m] * y[m]; for (int c = 0; c < D; c++) xi[c] += u * p[l][c]; }
        for (int l = 0; l < G; l++) { double t = 0; for (int m = 0; m < M; m++) t += P.Y[l * M + m] * a[m]; for (int c = 0; c < D; c++) xi[c] += t * v[l][c]; } }
      for (int part = 0; part < 2; part++) { // from the partners
        const int kd = kind(i, part), off = n * S + 8, lo = part ? N.nup : 0; const Near nn = near(q, i, part); const int ct = nn.ct, *id = nn.id; const double *const *ne = nn.ne;
        auto run = [&](auto dense) {
          for (int l = 0; l < N.gr; l++) { const int a = kd * N.gr + l; const double *g = &q.gv[l * off + nn.at], *pH = &q.pH[a * S], *pA = &q.pA[a * D * S], *pL = &q.pL[a * D * S]; double y[D] = {};
            IVDEP for (int j = 0; j < ct; j++) { const int J = dense.value ? lo + j : id[j]; double t = pH[J]; for (int c = 0; c < D; c++) t += pL[c * S + J] * ne[c][j]; for (int c = 0; c < D; c++) y[c] += g[j] * (t * ne[c][j] + pA[c * S + J]); }
            for (int c = 0; c < D; c++) xi[c] += y[c]; } };
        if (N.dense) run(std::true_type{}); else run(std::false_type{});
      }
      for (int c = 0; c < D; c++) x2 += xi[c] * xi[c], q.xi[i * D + c] = xi[c];
      q.w[i] = w, U += w / std::sqrt(1 + w * w / (P.tw * P.tw)); x2 = 1 / std::sqrt(1 + x2 / (P.tx * P.tx)); for (int c = 0; c < D; c++) out[c * S + i] += xi[c] * x2;
    }
    if (!s) for (int k = 0; k < N.nw; k++) { // density waves
      double C = 0, Sn = 0; wc.resize(N.nw * S), ws.resize(N.nw * S); double *cs = &wc[k * S], *sn = &ws[k * S]; const double *K_ = &N.kw[k * D];
      IVDEP for (int i = 0; i < n; i++) { double t = 0; for (int c = 0; c < D; c++) t += K_[c] * q.z[c * S + i]; cs[i] = std::cos(t), sn[i] = std::sin(t); C += cs[i], Sn += sn[i]; }
      if (!N.nx) {
        U += N.c[N.ks[k]] / n * (C * C + Sn * Sn); const double w = N.b[N.ks[k]] / n;
        for (int c = 0; c < D; c++) for (int i = 0; i < n; i++) out[c * S + i] += w * K_[c] * (sn[i] * C - cs[i] * Sn);
      } else {
        double u[2][2], w[2][2]; N.weights(N.c, N.cs, N.ks[k], u), N.weights(N.b, N.bs, N.ks[k], w); const Two t = two(cs, sn);
        for (int a = 0; a < 2; a++) { double x = 0, y = 0; for (int b = 0; b < 2; b++) U += u[a][b] / n * (t.C[a] * t.C[b] + t.S[a] * t.S[b]), x += w[a][b] / n * t.C[b], y += w[a][b] / n * t.S[b];
          for (int c = 0; c < D; c++) for (int i = a ? N.nup : 0; i < (a ? n : N.nup); i++) out[c * S + i] += K_[c] * (sn[i] * x - cs[i] * y); }
      }
    }
    return U;
  }
  void load(const Stage &q, const Round &P, int i, double *h, double (*v)[D], double (*Q)[D][D]) const {
    for (int l = 0; l < N.G; l++) { h[l] = q.h[l * S + i] - P.h0[l]; for (int c = 0; c < D; c++) v[l][c] = q.v[(l * D + c) * S + i]; }
    for (int l = 0; l < N.L; l++) for (int c = 0, m = 0; c < D; c++) for (int d = c; d < D; d++, m++) Q[l][c][d] = Q[l][d][c] = q.Q[(l * D2 + m) * S + i];
  }
  // The lattice as each electron sees it around itself: q_l = sum_j w_m(r) c_t(d) and vectors p_l = -sum_j w_m(r) s_t(d), l = (star t, window m), w_m = t^3 (1 - t)^m with t = 1 - (r / wide)^2,
  // c_t the mean of cos(k d) over the star with the signs of the spins, s_t = sum_k D / (waves k^2) k sin(k d). cc, sn: the products of cos and sin of electron i and the partners, one row for each wave
  template <int LV> void window(const double *r, int ct, double *w) const { // rows: w_m, w_m' / r, (w_m'' - w_m' / r) / r^2, functions of u = (r / wide)^2: w = (1 - u)^3 u^m
    const double iw = 1 / (N.wide * N.wide);
    IVDEP for (int j = 0; j < ct; j++) { const double u = r[j] * r[j] * iw, t = u < 1 ? 1 - u : 0., t2 = t * t, t3 = t2 * t; w[j] = t3, w[S + j] = t3 * u, w[2 * S + j] = t3 * u * u;
      if (LV) w[3 * S + j] = -6 * iw * t2, w[4 * S + j] = 2 * iw * (t3 - 3 * t2 * u), w[5 * S + j] = 2 * iw * (2 * t3 * u - 3 * t2 * u * u); // 2 w'(u) / wide^2
      if (LV > 1) w[6 * S + j] = 24 * iw * iw * t, w[7 * S + j] = 4 * iw * iw * (6 * t * u - 6 * t2), w[8 * S + j] = 4 * iw * iw * (2 * t3 - 12 * t2 * u + 6 * t * u * u); } // 4 w''(u) / wide^4
  }
  void products(const Order &o, int i, int lo, int ct, const int *id, double *cc, double *sn) const {
    for (int k = 0; k < N.npw; k++) if (N.ps[k] < N.wq / NW) { const double *a = &o.c[k * S], *b = &o.s[k * S], ai = a[i], bi = b[i]; double *c = cc + k * S, *s = sn + k * S;
      if (id) { IVDEP for (int j = 0; j < ct; j++) { const int J = id[j]; c[j] = ai * a[J] + bi * b[J], s[j] = bi * a[J] - ai * b[J]; } } else { a += lo, b += lo; IVDEP for (int j = 0; j < ct; j++) c[j] = ai * a[j] + bi * b[j], s[j] = bi * a[j] - ai * b[j]; } }
  }
  void around(int s) {
    if (!N.wq) return;
    Stage &q = st[s]; const Order &o = od[s]; static thread_local vector<double> buf; buf.resize((2 * N.npw + 9) * S); double *cc = buf.data(), *sn = cc + N.npw * S, *w = sn + N.npw * S; std::fill(q.qs.begin(), q.qs.end(), 0.), std::fill(q.qv.begin(), q.qv.end(), 0.);
    for (int i = 0; i < n; i++) for (int part = 0; part < 2; part++) { const Near nn = near(q, i, part); if (!nn.ct) continue; window<0>(nn.nr, nn.ct, w), products(o, i, part ? N.nup : 0, nn.ct, nn.id, cc, sn);
      for (int k = 0; k < N.npw; k++) if (N.ps[k] < N.wq / NW) { const double *c = cc + k * S, *e = sn + k * S, *G = &N.po[k * (D + 1)];
        for (int m = 0; m < NW; m++) { const double *f = w + m * S; double x = 0, y = 0; IVDEP for (int j = 0; j < nn.ct; j++) x += f[j] * c[j], y += f[j] * e[j]; const int l = N.ps[k] * NW + m; q.qs[l * S + i] += x / N.pm[N.ps[k]]; for (int a = 0; a < D; a++) q.qv[(l * D + a) * S + i] -= N.pk[k] * G[a] * y; } } }
  }
  void view(const Stage &q, const Round &P, int i, const double *h, double *y, double (*p)[D]) const { // of electron i: the scalars h and q in one row, the vectors
    std::copy(h, h + N.G, y); for (int l = 0; l < N.wq; l++) { y[N.G + l] = q.qs[l * S + i] - P.q0[l]; for (int c = 0; c < D; c++) p[l][c] = q.qv[(l * D + c) * S + i]; }
  }
  void around_back(int s, double *add) { // from the weights of the sums to the coordinates
    if (!N.wq) return;
    Stage &q = st[s]; const Order &o = od[s]; const int ns = N.wq / NW; static thread_local vector<double> buf; buf.resize((2 * N.npw + 9 + 2 * (1 + D)) * S); double *cc = buf.data(), *sn = cc + N.npw * S, *w = sn + N.npw * S, *U = w + 9 * S, *U1 = U + (1 + D) * S;
    for (int i = 0; i < n; i++) for (int part = 0; part < 2; part++) { const Near nn = near(q, i, part); const int ct = nn.ct, *id = nn.id, lo = part ? N.nup : 0; if (!ct) continue; window<1>(nn.nr, ct, w), products(o, i, lo, ct, id, cc, sn);
      for (int t = 0; t < ns; t++) { std::fill(U, U + 2 * (1 + D) * S, 0.); // sum_m w_m (weights of i and j), and with w_m' / r; for the scalars (sum of both) and the vectors (difference)
        for (int m = 0; m < NW; m++) for (int a = 0; a <= D; a++) { const int l = t * NW + m; const double *f = w + m * S, *f1 = f + NW * S, *g = a ? &q.fp[(l * D + a - 1) * S] : &q.fq[l * S], gi = g[i], sg = a ? -1. : 1.; double *u = U + a * S, *u1 = U1 + a * S;
          if (id) { IVDEP for (int j = 0; j < ct; j++) { const double y = gi + sg * g[id[j]]; u[j] += f[j] * y, u1[j] += f1[j] * y; } } else { g += lo; IVDEP for (int j = 0; j < ct; j++) { const double y = gi + sg * g[j]; u[j] += f[j] * y, u1[j] += f1[j] * y; } } }
        for (int k = 0; k < N.npw; k++) if (N.ps[k] == t) { const double *c = cc + k * S, *e = sn + k * S, *G = &N.po[k * (D + 1)], x = 1. / N.pm[t], y = N.pk[k]; double g = 0, r[D] = {};
          IVDEP for (int j = 0; j < ct; j++) { double v = 0, v1 = 0; for (int a = 0; a < D; a++) v += G[a] * U[(1 + a) * S + j], v1 += G[a] * U1[(1 + a) * S + j]; g -= x * U[j] * e[j] + y * v * c[j]; const double z = x * U1[j] * c[j] - y * v1 * e[j]; for (int a = 0; a < D; a++) r[a] += z * nn.ne[a][j]; }
          for (int a = 0; a < D; a++) add[a * S + i] += r[a] + g * G[a]; } } }
  }
  // one round backwards: lam comes in as the derivatives of log|psi| over the moved coordinates and leaves as those over the coordinates before; o: over the numbers
  void backward(int s, double *o) {
    Stage &q = st[s]; const Round &P = N.R[s]; const int G = N.G, L = N.L, K = N.K; const double irc2 = 1 / (N.rc * N.rc), irg2 = 1 / (N.rg * N.rg), rc = N.rc; static thread_local vector<double> add; add.assign(D * S, 0.);
    double *oc = nullptr, *ob = nullptr, *ou = nullptr, *oH, *oV, *oW, *oe, *oE, *oB, *oC, *oA, *oL, *oJ, *oN, *oO, *ox, *oX, *oY;
    if (o) { oc = o + NT, ob = oc + N.ns, ou = o + N.before() + s * N.round_size(), oH = ou + N.C * K, oV = oH + G * (G + 1) / 2, oW = oV + G * (G + 1) / 2, oe = oW + L * (L + 1) / 2, oE = oe + G, oB = oE + G * G, oC = oB + L * G, oA = oC + G * G, oL = oA + G * G, oJ = oL + G * G, oN = oJ + N.wq, oO = oN + N.wq * (N.wq + 1) / 2, ox = oO + N.wq * G, oX = ox + N.wq, oY = oX + N.wq * (G + N.wq); }
    order_back(s, lam.data(), add.data(), o ? o + NT + 2 * N.ns + 4 * N.nx : nullptr, o ? o + NT + 2 * N.ns + 4 * N.nx + 3 * N.nps * (N.S + 1) : nullptr);
    std::fill(q.fh.begin(), q.fh.end(), 0.), std::fill(q.fv.begin(), q.fv.end(), 0.), std::fill(q.fQ.begin(), q.fQ.end(), 0.);
    for (int i = 0; i < n && G; i++) {
      double h[MF], v[MF][D], Q[MF][D][D], fh[MF] = {}, fv[MF][D] = {}, fQ[MF][D][D] = {}, mu[D]; load(q, P, i, h, v, Q);
      double t = q.w[i] / P.tw, C1 = 1 / std::sqrt(1 + t * t), x2 = 0, lx = 0; C1 = C1 * C1 * C1;
      for (int c = 0; c < D; c++) x2 += q.xi[i * D + c] * q.xi[i * D + c], lx += q.xi[i * D + c] * lam[c * S + i];
      double k1 = 1 / std::sqrt(1 + x2 / (P.tx * P.tx)), k3 = k1 * k1 * k1 / (P.tx * P.tx); for (int c = 0; c < D; c++) q.mu[i * D + c] = mu[c] = k1 * lam[c * S + i] - k3 * lx * q.xi[i * D + c];
      for (int l = 0, k = 0; l < G; l++) for (int m = l; m < G; m++, k++) {
        fh[l] += C1 * P.H[k] * h[m], fh[m] += C1 * P.H[k] * h[l]; double t = 0; for (int c = 0; c < D; c++) { fv[l][c] += C1 * P.V[k] * v[m][c], fv[m][c] += C1 * P.V[k] * v[l][c]; t += v[l][c] * v[m][c]; }
        if (o) oH[k] += C1 * h[l] * h[m], oV[k] += C1 * t; }
      for (int l = 0, k = 0; l < L; l++) for (int m = l; m < L; m++, k++) { double t = 0; for (int c = 0; c < D; c++) for (int d = 0; d < D; d++) { fQ[l][c][d] += C1 * P.W[k] * Q[m][c][d], fQ[m][c][d] += C1 * P.W[k] * Q[l][c][d]; t += Q[l][c][d] * Q[m][c][d]; } if (o) oW[k] += C1 * t; }
      for (int l = 0; l < G; l++) { double t = P.e[l], y = 0; for (int c = 0; c < D; c++) y += mu[c] * v[l][c]; for (int m = 0; m < G; m++) { t += P.E[l * G + m] * h[m], fh[m] += P.E[l * G + m] * y; if (o) oE[l * G + m] += h[m] * y; }
        for (int c = 0; c < D; c++) fv[l][c] += t * mu[c]; if (o) oe[l] += y; }
      for (int l = 0; l < L; l++) { double a[D] = {}, b[D] = {}; for (int c = 0; c < D; c++) { for (int d = 0; d < D; d++) a[c] += Q[l][c][d] * mu[d]; for (int m = 0; m < G; m++) b[c] += P.B[l * G + m] * v[m][c]; }
        for (int m = 0; m < G; m++) { double t = 0; for (int c = 0; c < D; c++) fv[m][c] += P.B[l * G + m] * a[c], t += a[c] * v[m][c]; if (o) oB[l * G + m] += t; }
        for (int c = 0; c < D; c++) for (int d = 0; d < D; d++) fQ[l][c][d] += (mu[c] * b[d] + mu[d] * b[c]) / 2; }
      if (const int M = N.wq) { double y[MF + MQ], p[MQ][D], fy[MF + MQ] = {}; view(q, P, i, h, y, p); const double *a = y + G; double *fa = fy + G;
        for (int l = 0, k = 0; l < M; l++) { double t = P.J[l], u = P.x[l], z = 0; for (int c = 0; c < D; c++) z += mu[c] * p[l][c];
          for (int m = 0; m < G; m++) { t += P.O[l * G + m] * h[m], fy[m] += C1 * P.O[l * G + m] * a[l]; if (o) oO[l * G + m] += C1 * a[l] * h[m]; } fa[l] += C1 * t; if (o) oJ[l] += C1 * a[l], ox[l] += z;
          for (int m = l; m < M; m++, k++) { fa[l] += C1 * P.N[k] * a[m], fa[m] += C1 * P.N[k] * a[l]; if (o) oN[k] += C1 * a[l] * a[m]; }
          for (int m = 0; m < G + M; m++) { u += P.X[l * (G + M) + m] * y[m], fy[m] += P.X[l * (G + M) + m] * z; if (o) oX[l * (G + M) + m] += y[m] * z; } for (int c = 0; c < D; c++) q.fp[(l * D + c) * S + i] = u * mu[c]; }
        for (int l = 0; l < G; l++) { double t = 0, z = 0; for (int c = 0; c < D; c++) z += mu[c] * v[l][c]; for (int m = 0; m < M; m++) { t += P.Y[l * M + m] * a[m], fa[m] += P.Y[l * M + m] * z; if (o) oY[l * M + m] += a[m] * z; } for (int c = 0; c < D; c++) fv[l][c] += t * mu[c]; }
        for (int l = 0; l < G; l++) fh[l] += fy[l]; for (int l = 0; l < M; l++) q.fq[l * S + i] = fa[l]; }
      for (int l = 0; l < G; l++) { q.fh[l * S + i] = fh[l]; for (int c = 0; c < D; c++) q.fv[(l * D + c) * S + i] = fv[l][c]; }
      for (int l = 0; l < L; l++) for (int c = 0, m = 0; c < D; c++) for (int d = c; d < D; d++, m++) q.fQ[(l * D2 + m) * S + i] = fQ[l][c][d];
    }
    around_back(s, add.data());
    static thread_local vector<double> al, mus; mus.resize(D * S); // the partners' part: a = sum_k g mu_k.d_ki, b = sum_k g mu_k, c = sum_k g (mu_k.d_ki) d_ki over those who listen
    for (int i = 0; i < n && G; i++) for (int c = 0; c < D; c++) mus[c * S + i] = q.mu[i * D + c];
    if (G) { al.assign((1 + 2 * D) * G * S, 0.);
      for (int i = 0; i < n; i++) for (int part = 0; part < 2; part++) {
        const int kd = kind(i, part), off = n * S + 8, lo = part ? N.nup : 0; const Near nn = near(q, i, part); const int ct = nn.ct, *id = nn.id; const double *const *ne = nn.ne;
        auto run = [&](auto dense) {
          for (int l = 0; l < N.gr; l++) { const int a = kd * N.gr + l; const double *g = &q.gv[l * off + nn.at]; double sa = 0, sb[D] = {}, sc[D] = {};
            IVDEP for (int j = 0; j < ct; j++) { const int J = dense.value ? lo + j : id[j]; double t = 0; for (int c = 0; c < D; c++) t += mus[c * S + J] * ne[c][j]; t *= g[j]; sa -= t; for (int c = 0; c < D; c++) sb[c] += g[j] * mus[c * S + J], sc[c] += t * ne[c][j]; }
            al[a * S + i] += sa; for (int c = 0; c < D; c++) al[(G + a * D + c) * S + i] += sb[c], al[(G * (1 + D) + a * D + c) * S + i] += sc[c]; } };
        if (N.dense) run(std::true_type{}); else run(std::false_type{});
      }
      for (int l = 0; l < G; l++) for (int m = 0; m < G; m++) { const double a = P.C[l * G + m], b = P.A[l * G + m], c = P.L[l * G + m]; const double *A_ = &al[l * S], *h = &q.h[m * S]; double *fh = &q.fh[m * S], t = 0, u = 0, y = 0;
        IVDEP for (int i = 0; i < n; i++) fh[i] += a * A_[i], t += A_[i] * (h[i] - P.h0[m]);
        for (int d = 0; d < D; d++) { const double *B_ = &al[(G + l * D + d) * S], *C_ = &al[(G * (1 + D) + l * D + d) * S], *v = &q.v[(m * D + d) * S]; double *fv = &q.fv[(m * D + d) * S]; IVDEP for (int i = 0; i < n; i++) fv[i] += b * B_[i] + c * C_[i], u += B_[i] * v[i], y += C_[i] * v[i]; }
        if (o) oC[l * G + m] += t, oA[l * G + m] += u, oL[l * G + m] += y; }
    }
    static thread_local vector<double> buf; buf.resize((1 + 2 * D + 2 * D2) * S); double *a0 = &buf[0], *b0 = a0 + S, *b1 = b0 + D * S, *g0 = b1 + D * S, *g1 = g0 + D2 * S;
    for (int i = 0; i < n; i++) for (int part = 0; part < 2; part++) {
      const int lo = part ? N.nup : 0, hi = part ? n : N.nup, kd = kind(i, part); if (lo == hi) continue;
      const double *ri = &q.r[i * S], *e[D], *pu = q.pu[kd].data(); for (int c = 0; c < D; c++) e[c] = &q.R[(c * n + i) * S];
      const double cz = csize(i, lo), sl = s ? 0. : -cusp(i, lo) * cz; double sum[D] = {};
      IVDEP for (int j = lo; j < hi; j++) {
        bool on = ri[j] < rc; double rr = on ? ri[j] : 0.5 * rc, f, d1, d2, z = 1 - rr * rr * irc2; piece<1>(pu, rr, irc2, f, d1, d2);
        double E = sl * std::exp(-rr / cz), z2 = z * z, t = on ? d1 - E * z2 * z / (cz * rr) - 6 * irc2 * E * z2 : 0.; for (int c = 0; c < D; c++) sum[c] += t * e[c][j];
      }
      const Near nn = near(q, i, part); const int ct = G ? nn.ct : 0, *id = nn.id, off = n * S + 8; const double *const *ne = nn.ne;
      if (ct) {
        for (int k = 0; k < ct; k++) a0[k] = 0;
        for (int c = 0; c < D; c++) for (int k = 0; k < ct; k++) b0[c * S + k] = b1[c * S + k] = 0;
        for (int m = 0; m < D2; m++) for (int k = 0; k < ct; k++) g0[m * S + k] = g1[m * S + k] = 0;
        auto run = [&](auto dense) {
        for (int l = 0; l < N.gr; l++) {
          const int k = N.first + l, a = kd * N.gr + l, b = kd * N.lr + l; const double *hj = &q.fh[a * S], *vj = &q.fv[a * D * S], *Hj = &q.pH[a * S], *Aj = &q.pA[a * D * S], *Lj = &q.pL[a * D * S], *Qj = l < N.lr ? &q.fQ[b * D2 * S] : nullptr;
          double vi[D], mi[D], Ai[D], Li[D], Qi[D2] = {}; const double hi_ = hj[i], Hi = Hj[i]; for (int c = 0; c < D; c++) vi[c] = vj[c * S + i], mi[c] = mus[c * S + i], Ai[c] = Aj[c * S + i], Li[c] = Lj[c * S + i];
          if (Qj) for (int m = 0; m < D2; m++) Qi[m] = Qj[m * S + i];
          const double *f = &q.gv[l * off + nn.at], *d = &q.gd[l * off + nn.at];
          IVDEP for (int j = 0; j < ct; j++) { const int J = dense.value ? lo + j : id[j]; a0[j] += d[j] * (hi_ + hj[J]); }
          for (int c = 0; c < D; c++) { const double *A_ = Aj + c * S, *m_ = &mus[c * S], *v_ = vj + c * S, vc = vi[c], mc = mi[c], ac = Ai[c]; double *p0 = b0 + c * S, *p1 = b1 + c * S;
            IVDEP for (int j = 0; j < ct; j++) { const int J = dense.value ? lo + j : id[j]; const double t = vc - v_[J] + Hj[J] * mc - Hi * m_[J]; a0[j] += d[j] * (mc * A_[J] + ac * m_[J]), p0[j] += f[j] * t, p1[j] += d[j] * t; } }
          for (int c = 0, m = 0; c < D; c++) for (int e = c; e < D; e++, m++) { const double *lc = Lj + c * S, *le = Lj + e * S, *mc = &mus[c * S], *me = &mus[e * S], x1 = 0.5 * mi[e], x2 = 0.5 * mi[c], x3 = 0.5 * Li[c], x4 = 0.5 * Li[e], q0 = Qi[m]; double *p0 = g0 + m * S, *p1 = g1 + m * S;
            if (Qj) { const double *Qm = Qj + m * S; IVDEP for (int j = 0; j < ct; j++) { const int J = dense.value ? lo + j : id[j]; const double t = lc[J] * x1 + le[J] * x2 + x3 * me[J] + x4 * mc[J] + q0 + Qm[J]; p0[j] += f[j] * t, p1[j] += d[j] * t; } }
            else IVDEP for (int j = 0; j < ct; j++) { const int J = dense.value ? lo + j : id[j]; const double t = lc[J] * x1 + le[J] * x2 + x3 * me[J] + x4 * mc[J]; p0[j] += f[j] * t, p1[j] += d[j] * t; } }
        }
        };
        if (N.dense) run(std::true_type{}); else run(std::false_type{});
        IVDEP for (int j = 0; j < ct; j++) {
          double t = a0[j], y[D]; for (int c = 0; c < D; c++) t += b1[c * S + j] * ne[c][j], y[c] = b0[c * S + j];
          for (int c = 0, m = 0; c < D; c++) for (int d = c; d < D; d++, m++) { t += (c == d ? 1. : 2.) * g1[m * S + j] * ne[c][j] * ne[d][j]; y[c] += 2 * g0[m * S + j] * ne[d][j]; if (c != d) y[d] += 2 * g0[m * S + j] * ne[c][j]; }
          for (int c = 0; c < D; c++) sum[c] += t * ne[c][j] + y[c];
        }
      }
      for (int c = 0; c < D; c++) add[c * S + i] += sum[c];
    }
    if (ou) for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) {
      double rr = q.r[i * S + j]; if (rr >= rc) continue; double t = rr / H_, z = 1 - rr * rr * irc2; z = z * z * z; double *w = ou + (N.C == 2 && !same(i, j) ? K : 0);
      for (int k = std::max(0, (int)t - 1); k <= std::min(K - 1, (int)t + 2); k++) w[k] += (bump(t - k) + (k ? bump(t + k) : 0.)) * z;
    }
    if (!s) for (int k = 0; k < N.nw; k++) {
      const double *cs = &wc[k * S], *sn = &ws[k * S], *K_ = &N.kw[k * D]; double C = 0, Sn = 0, a = 0, b = 0, t = 0; // move_i = w k (sin_i C - cos_i S)
      if (N.nx) {
        double u[2][2], w[2][2], a[2] = {}, b[2] = {}; const int m = N.ks[k]; N.weights(N.c, N.cs, m, u), N.weights(N.b, N.bs, m, w); const Two t = two(cs, sn); static thread_local vector<double> kl; kl.assign(n, 0.);
        for (int i = 0; i < n; i++) { for (int c = 0; c < D; c++) kl[i] += K_[c] * lam[c * S + i]; a[i >= N.nup] += kl[i] * cs[i], b[i >= N.nup] += kl[i] * sn[i]; }
        if (o) { auto add2 = [&](double *p, double *q, double d0, double d1, double all, double dif) { p[m] += all / n, q[m] += 2 * (d0 - d1) / n, q[N.nx + m] += dif / n; }; auto sq = [](double x, double y) { return x * x + y * y; }; double *x = oc + 2 * N.ns;
          add2(oc, x, sq(t.C[0], t.S[0]), sq(t.C[1], t.S[1]), sq(t.C[0] + t.C[1], t.S[0] + t.S[1]), sq(t.C[0] - t.C[1], t.S[0] - t.S[1]));
          add2(ob, x + 2 * N.nx, b[0] * t.C[0] - a[0] * t.S[0], b[1] * t.C[1] - a[1] * t.S[1], (b[0] + b[1]) * (t.C[0] + t.C[1]) - (a[0] + a[1]) * (t.S[0] + t.S[1]), (b[0] - b[1]) * (t.C[0] - t.C[1]) - (a[0] - a[1]) * (t.S[0] - t.S[1])); }
        for (int p = 0; p < 2; p++) { double x = 0, y = 0, X = 0, Y = 0, A = 0, B = 0; for (int q = 0; q < 2; q++) x += 2 * u[p][q] / n * t.C[q], y += 2 * u[p][q] / n * t.S[q], X += w[p][q] / n * t.C[q], Y += w[p][q] / n * t.S[q], A += w[p][q] / n * a[q], B += w[p][q] / n * b[q];
          for (int i = p ? N.nup : 0; i < (p ? n : N.nup); i++) { const double g = y * cs[i] - x * sn[i] + kl[i] * (cs[i] * X + sn[i] * Y) - B * sn[i] - A * cs[i]; for (int c = 0; c < D; c++) add[c * S + i] += K_[c] * g; } }
        continue;
      }
      for (int i = 0; i < n; i++) { double kl = 0; for (int c = 0; c < D; c++) kl += K_[c] * lam[c * S + i]; C += cs[i], Sn += sn[i], a += kl * cs[i], b += kl * sn[i]; }
      const double w = N.b[N.ks[k]] / n, u = N.c[N.ks[k]] / n; t = b * C - a * Sn; if (o) oc[N.ks[k]] += (C * C + Sn * Sn) / n, ob[N.ks[k]] += t / n;
      for (int i = 0; i < n; i++) { double kl = 0; for (int c = 0; c < D; c++) kl += K_[c] * lam[c * S + i]; double g = 2 * u * (Sn * cs[i] - C * sn[i]) + w * (kl * (cs[i] * C + sn[i] * Sn) - b * sn[i] - a * cs[i]); for (int c = 0; c < D; c++) add[c * S + i] += K_[c] * g; }
    }
    for (int c = 0; c < D * S; c++) lam[c] += add[c];
  }

  // The order of the crystal: A_k = sum_i s_i cos(k z_i) / n, B_k with sin, Q the mean of A^2 + B^2 over a star. At every round n (f1 Q + f2 Q^2 + f3 Q^3) in U and
  // the move (m1 + m2 Q + m3 Q^2) v_i, v_i = -sum_k D / (waves k^2) k (sin_i A_k - cos_i B_k), towards the planes that all electrons form together.
  void waves(int r, const double *z) { // their cos and sin at every electron, with the sign of its spin
    Order &q = od[r]; q.c.resize(N.npw * S), q.s.resize(N.npw * S);
    for (int k = 0; k < N.npw; k++) { const double *G = &N.po[k * (D + 1)]; double *a = &q.c[k * S], *b = &q.s[k * S]; IVDEP for (int i = 0; i < n; i++) { double t = 0, y = i < N.nup ? 1. : G[D]; for (int c = 0; c < D; c++) t += G[c] * z[c * S + i]; a[i] = y * std::cos(t), b[i] = y * std::sin(t); } }
  }
  double order(int r, double *out) {
    if (!N.nps) return 0;
    Order &q = od[r]; const int K = N.npw; q.l.assign(K * S, 0.), q.A.assign(K, 0.), q.B.assign(K, 0.), q.P.assign(K, 0.), q.R.assign(K, 0.); double U = 0;
    for (int t = 0; t < N.nps; t++) q.Q[t] = q.W[t] = 0;
    for (int k = 0; k < K; k++) { const double *a = &q.c[k * S], *b = &q.s[k * S]; double c0 = 0, s0 = 0;
      IVDEP for (int i = 0; i < n; i++) c0 += a[i], s0 += b[i];
      q.A[k] = c0 / n, q.B[k] = s0 / n, q.Q[N.ps[k]] += (q.A[k] * q.A[k] + q.B[k] * q.B[k]) / N.pm[N.ps[k]]; }
    for (int t = 0; t < N.nps; t++) { const double Q = q.Q[t], *f = &N.f[(r * N.nps + t) * 3], *m = r < N.S ? &N.m[(r * N.nps + t) * 3] : nullptr;
      U += n * Q * (f[0] + Q * (f[1] + Q * f[2])), q.f1[t] = n * (f[0] + Q * (2 * f[1] + Q * 3 * f[2])), q.f2[t] = n * (2 * f[1] + Q * 6 * f[2]);
      q.b0[t] = m ? m[0] + Q * (m[1] + Q * m[2]) : 0, q.b1[t] = m ? m[1] + Q * 2 * m[2] : 0, q.b2[t] = m ? 2 * m[2] : 0; }
    if (r < N.S) for (int k = 0; k < K; k++) { const double *G = &N.po[k * (D + 1)], w = -N.pk[k] * q.b0[N.ps[k]], *a = &q.c[k * S], *b = &q.s[k * S]; if (w == 0) continue;
      for (int c = 0; c < D; c++) IVDEP for (int i = 0; i < n; i++) out[c * S + i] += w * G[c] * (b[i] * q.A[k] - a[i] * q.B[k]); }
    return U;
  }
  void order_back(int r, const double *la, double *add, double *of, double *om) { // la: over the moved coordinates (null at the end)
    if (!N.nps) return;
    Order &q = od[r]; const int K = N.npw;
    if (la) for (int k = 0; k < K; k++) { const double *G = &N.po[k * (D + 1)], *a = &q.c[k * S], *b = &q.s[k * S]; double *l = &q.l[k * S], p0 = 0, r0 = 0;
      IVDEP for (int i = 0; i < n; i++) { double t = 0; for (int c = 0; c < D; c++) t += G[c] * la[c * S + i]; l[i] = t, p0 += t * b[i], r0 += t * a[i]; }
      q.P[k] = p0, q.R[k] = r0, q.W[N.ps[k]] -= N.pk[k] * (p0 * q.A[k] - r0 * q.B[k]); }
    if (of) for (int t = 0; t < N.nps; t++) { double Q = q.Q[t], y = n * Q, z = q.W[t]; for (int e = 0; e < 3; e++, y *= Q, z *= Q) { of[(r * N.nps + t) * 3 + e] += y; if (la) om[(r * N.nps + t) * 3 + e] += z; } }
    for (int k = 0; k < K; k++) { const int t = N.ps[k]; const double *G = &N.po[k * (D + 1)], *a = &q.c[k * S], *b = &q.s[k * S], *l = &q.l[k * S], w = q.b0[t] * N.pk[k], u = (q.b1[t] * q.W[t] + q.f1[t]) * 2 / (N.pm[t] * n);
      const double x1 = w * q.P[k] / n - u * q.A[k], x2 = w * q.R[k] / n + u * q.B[k], x3 = w * q.A[k], x4 = w * q.B[k];
      for (int c = 0; c < D; c++) IVDEP for (int i = 0; i < n; i++) add[c * S + i] += G[c] * (x1 * b[i] + x2 * a[i] - l[i] * (x3 * a[i] + x4 * b[i])); }
  }
  // its part of the Laplacian; J: d(coordinates of the round) / dx, null for the unit matrix; dJ: what the move adds to J, null at the end
  double order_lap(int r, const real *J, int SD, real *dJ) {
    if (!N.nps) return 0;
    Order &q = od[r]; const int K = N.npw, nD = n * D; static thread_local vector<real> v; v.assign((4 * K + 2 * N.nps) * SD, 0); double sum = 0, q2[MS] = {}, w2[MS] = {}; static thread_local vector<double> pj; pj.assign(D * D * S, 0.);
    for (int a = 0; a < D; a++) for (int b = a; b < D; b++) for (int i = 0; i < n; i++) { double t = a == b; if (J) { real y = 0; const real *p = &J[(size_t)(a * n + i) * SD], *o = &J[(size_t)(b * n + i) * SD]; IVDEP for (int x = 0; x < nD; x++) y += p[x] * o[x]; t = y; } pj[(a * D + b) * S + i] = pj[(b * D + a) * S + i] = t; }
    bool moves = false; for (int t = 0; t < N.nps; t++) moves |= q.b0[t] != 0 || q.b1[t] != 0;
    real *vQ = &v[4 * K * SD], *vW = vQ + N.nps * SD; auto dot = [&](const real *a, const real *b) { real t = 0; IVDEP for (int x = 0; x < nD; x++) t += a[x] * b[x]; return (double)t; };
    for (int k = 0; k < K; k++) { const int t = N.ps[k]; const double *G = &N.po[k * (D + 1)], *a = &q.c[k * S], *b = &q.s[k * S], *l = &q.l[k * S], A = q.A[k], B = q.B[k], P = q.P[k], R = q.R[k], in = 1. / n, ka = N.pk[k];
      real *v1 = &v[4 * k * SD], *v2 = v1 + SD, *v3 = v2 + SD, *v4 = v3 + SD; // of A, B, P, R
      for (int c = 0; c < D; c++) for (int i = 0; i < n; i++) { const real g1 = -b[i] * G[c] * in, g2 = a[i] * G[c] * in, g3 = l[i] * a[i] * G[c], g4 = -l[i] * b[i] * G[c];
        if (!J) { v1[c * n + i] = g1, v2[c * n + i] = g2, v3[c * n + i] = g3, v4[c * n + i] = g4; continue; }
        const real *p = &J[(size_t)(c * n + i) * SD]; if (moves) { IVDEP for (int x = 0; x < nD; x++) v1[x] += g1 * p[x], v2[x] += g2 * p[x], v3[x] += g3 * p[x], v4[x] += g4 * p[x]; } else IVDEP for (int x = 0; x < nD; x++) v1[x] += g1 * p[x], v2[x] += g2 * p[x]; }
      double lA = 0, lB = 0, lP = 0, lR = 0; for (int i = 0; i < n; i++) { double y = 0; for (int c = 0; c < D; c++) for (int d = 0; d < D; d++) y += G[c] * G[d] * pj[(c * D + d) * S + i]; lA -= a[i] * y * in, lB -= b[i] * y * in, lP -= l[i] * b[i] * y, lR -= l[i] * a[i] * y; }
      const double f = 2. / N.pm[t]; q2[t] += f * (dot(v1, v1) + dot(v2, v2) + A * lA + B * lB); { real *o = vQ + t * SD; const real x1 = f * A, x2 = f * B; IVDEP for (int x = 0; x < nD; x++) o[x] += x1 * v1[x] + x2 * v2[x]; }
      if (moves) { w2[t] -= ka * (lP * A + P * lA + 2 * dot(v3, v1) - lR * B - R * lB - 2 * dot(v4, v2)); real *o = vW + t * SD; const real x1 = -ka * P, x2 = ka * R, x3 = -ka * A, x4 = ka * B; IVDEP for (int x = 0; x < nD; x++) o[x] += x1 * v1[x] + x2 * v2[x] + x3 * v3[x] + x4 * v4[x]; } }
    for (int t = 0; t < N.nps; t++) { const real *a = vQ + t * SD, *b = vW + t * SD; sum += (q.b1[t] * q.W[t] + q.f1[t]) * q2[t] + (q.b2[t] * q.W[t] + q.f2[t]) * dot(a, a); if (moves) sum += q.b0[t] * w2[t] + 2 * q.b1[t] * dot(a, b); }
    if (dJ && moves) for (int i = 0; i < n; i++) { double M_[D][D] = {}, V[MS][D] = {};
      for (int k = 0; k < K; k++) { const int t = N.ps[k]; const double *G = &N.po[k * (D + 1)], a = q.c[k * S + i], b = q.s[k * S + i], w = -N.pk[k] * q.b0[t], y = w * (a * q.A[k] + b * q.B[k]); for (int c = 0; c < D; c++) { V[t][c] -= N.pk[k] * G[c] * (b * q.A[k] - a * q.B[k]); for (int d = 0; d < D; d++) M_[c][d] += y * G[c] * G[d]; } }
      for (int c = 0; c < D; c++) { real *o = &dJ[(size_t)(c * n + i) * SD];
        for (int d = 0; d < D; d++) { const real m = M_[c][d]; if (!J) { o[d * n + i] += m; continue; } const real *p = &J[(size_t)(d * n + i) * SD]; IVDEP for (int x = 0; x < nD; x++) o[x] += m * p[x]; }
        for (int k = 0; k < K; k++) { const real w = -N.pk[k] * q.b0[N.ps[k]] * N.po[k * (D + 1) + c], x1 = w * q.s[k * S + i], x2 = -w * q.c[k * S + i], *p1 = &v[4 * k * SD], *p2 = p1 + SD; IVDEP for (int x = 0; x < nD; x++) o[x] += x1 * p1[x] + x2 * p2[x]; }
        for (int t = 0; t < N.nps; t++) { const real w = V[t][c] * q.b1[t], *p = vQ + t * SD; IVDEP for (int x = 0; x < nD; x++) o[x] += w * p[x]; } } }
    return sum;
  }

  // pull towards the waves of the lattice (its first star) that are far weaker than in a crystal: -b n mean_k (1 - q_k / q0)^3, q_k = |rho_k|^2 / n^2
  double pl; vector<double> pg; bool pt; // Laplacian, gradient, whether any wave is so weak
  double pull(bool jac) {
    pt = false, pl = 0; if (!N.pb) return 0;
    static thread_local vector<double> cs, sn; cs.resize(S), sn.resize(S); double *a = cs.data(), *b = sn.data(), val = 0; const double f = 1. / (double(n) * n), w = N.pb * n / N.pm[0]; if (jac) pg.assign(D * S, 0.);
    for (int k = 0; k < N.npw; k++) if (!N.ps[k]) { const double *K = &N.po[k * (D + 1)]; double C = 0, Z = 0;
      IVDEP for (int i = 0; i < n; i++) { double t = 0, z = i < N.nup ? 1. : K[D]; for (int c = 0; c < D; c++) t += K[c] * x[c * S + i]; a[i] = z * std::cos(t), b[i] = z * std::sin(t); C += a[i], Z += b[i]; }
      const double t = 1 - (C * C + Z * Z) * f / N.pq; if (t <= 0) continue;
      pt = true, val -= w * t * t * t; if (!jac) continue;
      const double d1 = 3 * w * t * t / N.pq, d2 = -6 * w * t / (N.pq * N.pq); double k2 = 0, own = 0, g2 = 0; for (int c = 0; c < D; c++) k2 += K[c] * K[c]; // over q_k
      for (int i = 0; i < n; i++) { double y = 2 * f * (Z * a[i] - C * b[i]); for (int c = 0; c < D; c++) pg[c * S + i] += d1 * y * K[c]; own += a[i] * a[i] + b[i] * b[i], g2 += y * y * k2; }
      pl += d1 * 2 * f * k2 * (own - C * C - Z * Z) + d2 * g2; }
    return val;
  }

  // Lifts of two electrons of opposite spin from occupied to empty waves (state.py): x = 1 + sum over times b and transfers q of F_b(q) Re[P_b(q) conj P'_b(q)], P and P' the sums over the lifts
  // of one electron, each r = sum_i exp(i K y_i) E_ki, E the inverse of the determinant's matrix for the waves exp(i k y). dr / dy_i = E_ki R_Ki, R the gradient of exp(i K y) less its share of occupied waves
  struct Lifts { vector<double> E[2], Et[2], f[2], ft[2], r[2], T[2], V[2], Vt[2], Z, wt, it, past, g; } lw[2]; double lx; vector<double> Fl;
  static void add(vector<double> &out, double c, const vector<double> &A, int m, const vector<double> &B, int q, int l, int Sl, int So) { // out += c A B^T, rows of length l
    static thread_local vector<double> t; t.resize(m * So); mulT(A.data(), Sl, m, B.data(), Sl, q, l, t.data(), So, false); for (int i = 0; i < m; i++) for (int j = 0; j < q; j++) out[i * So + j] += c * t[i * So + j]; }
  double lifts(int lv, double *o) {
    const int nq = N.nq; Fl.assign(NB * nq, 0.); for (int b = 0; b < NB; b++) for (int s = 0; s < NS; s++) for (int k = 0; k < nq; k++) Fl[b * nq + k] += N.cq[b * NS + s] * N.Fs[s * nq + k];
    for (int s = 0; s < 2; s++) { Lifts &q = lw[s]; const Net::Lift &l = N.lf[s]; const int m = N.nsp(s), H = (m - 1) / 2, Sm = (m + 7) / 8 * 8, lo = s ? N.nup : 0; const double *I = M[s].data();
      for (int c = 0; c < 2; c++) q.E[c].assign(m * Sm, 0.), q.Et[c].assign(m * Sm, 0.), q.f[c].assign(l.nk * Sm, 0.), q.r[c].assign(l.nk * Sm, 0.); q.past.assign(2 * NB * nq, 0.);
      for (int i = 0; i < m; i++) { q.E[0][i] = I[i]; for (int h = 1; h <= H; h++) { const double a = I[(2 * h - 1) * Sm + i] / 2, b = I[2 * h * Sm + i] / 2; q.E[0][h * Sm + i] = q.E[0][(h + H) * Sm + i] = a, q.E[1][h * Sm + i] = -b, q.E[1][(h + H) * Sm + i] = b; } }
      for (int k = 0; k < l.nk; k++) { const double *K = &l.K[k * D]; double *a = &q.f[0][k * Sm], *b = &q.f[1][k * Sm]; IVDEP for (int i = 0; i < m; i++) { double t = 0; for (int c = 0; c < D; c++) t += K[c] * Y[c * S + lo + i]; a[i] = std::cos(t), b[i] = std::sin(t); } }
      add(q.r[0], 1, q.f[0], l.nk, q.E[0], m, m, Sm, Sm), add(q.r[0], -1, q.f[1], l.nk, q.E[1], m, m, Sm, Sm), add(q.r[1], 1, q.f[0], l.nk, q.E[1], m, m, Sm, Sm), add(q.r[1], 1, q.f[1], l.nk, q.E[0], m, m, Sm, Sm);
      const int *e = l.e.data(); const double *w = l.w.data(); for (size_t k = 0; k < l.e.size() / 4; k++, e += 4, w += NB) for (int b = 0; b < NB; b++) { double *p = &q.past[2 * (b * nq + e[2])]; p[0] += w[b] * q.r[0][e[0] * Sm + e[1]], p[1] += w[b] * e[3] * q.r[1][e[0] * Sm + e[1]]; }
    }
    lx = 1; const double *p0 = lw[0].past.data(), *p1 = lw[1].past.data(); for (int k = 0; k < NB * nq; k++) lx += Fl[k] * (p0[2 * k] * p1[2 * k] + p0[2 * k + 1] * p1[2 * k + 1]);
    if (o) for (int b = 0; b < NB; b++) for (int s = 0; s < NS; s++) { double t = 0; for (int k = 0; k < nq; k++) { const int j = 2 * (b * nq + k); t += N.Fs[s * nq + k] * (p0[j] * p1[j] + p0[j + 1] * p1[j + 1]); } o[N.before() - NB * NS + b * NS + s] += t / lx; }
    for (int s = 0; s < 2 && lv; s++) { Lifts &q = lw[s]; const Net::Lift &l = N.lf[s]; const int m = N.nsp(s), Sm = (m + 7) / 8 * 8, Sk = (l.nk + 7) / 8 * 8, lo = s ? N.nup : 0; const double *op = lw[1 - s].past.data();
      for (int c = 0; c < 2; c++) q.T[c].assign(l.nk * Sm, 0.), q.V[c].assign(l.nk * Sm, 0.), q.Vt[c].assign(m * Sk, 0.), q.ft[c].assign(m * Sk, 0.); q.Z.assign(m * Sm, 0.), q.wt.assign(D * m * Sm, 0.), q.it.assign(m * Sm, 0.), q.g.assign(D * Sm, 0.);
      const int *e = l.e.data(); const double *w = l.w.data(); for (size_t k = 0; k < l.e.size() / 4; k++, e += 4, w += NB) for (int b = 0; b < NB; b++) { const int j = b * nq + e[2], c = e[0] * Sm + e[1]; q.T[0][c] += w[b] * Fl[j] * op[2 * j], q.T[1][c] -= w[b] * e[3] * Fl[j] * op[2 * j + 1]; } // x changes by Re sum T dr
      for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) q.it[i * Sm + j] = M[s][j * Sm + i], q.Et[0][i * Sm + j] = q.E[0][j * Sm + i], q.Et[1][i * Sm + j] = q.E[1][j * Sm + i];
      add(q.V[0], 1, q.T[0], l.nk, q.Et[0], m, m, Sm, Sm), add(q.V[0], -1, q.T[1], l.nk, q.Et[1], m, m, Sm, Sm), add(q.V[1], 1, q.T[0], l.nk, q.Et[1], m, m, Sm, Sm), add(q.V[1], 1, q.T[1], l.nk, q.Et[0], m, m, Sm, Sm); // V = T E
      for (int c = 0; c < 2; c++) for (int k = 0; k < l.nk; k++) for (int i = 0; i < m; i++) q.Vt[c][i * Sk + k] = q.V[c][k * Sm + i], q.ft[c][i * Sk + k] = q.f[c][k * Sm + i];
      add(q.Z, 1, q.ft[0], m, q.Vt[0], m, l.nk, Sk, Sm), add(q.Z, -1, q.ft[1], m, q.Vt[1], m, l.nk, Sk, Sm); // Z_ij = Re sum_K f_Ki V_Kj
      for (int c = 0; c < D; c++) { mulT(&W[s][c * m * Sm], Sm, m, q.it.data(), Sm, m, m, &q.wt[c * m * Sm], Sm, false); // gradients of the occupied waves at electron i, times the inverse at j
        double *g = &q.g[c * Sm]; for (int k = 0; k < l.nk; k++) { const double K = l.K[k * D + c], *a = &q.f[0][k * Sm], *b = &q.f[1][k * Sm], *u = &q.V[0][k * Sm], *v = &q.V[1][k * Sm]; IVDEP for (int i = 0; i < m; i++) g[i] -= K * (a[i] * v[i] + b[i] * u[i]); }
        for (int i = 0; i < m; i++) { double t = 0; for (int j = 0; j < m; j++) t += q.Z[j * Sm + i] * q.wt[(c * m + i) * Sm + j]; g[i] -= t; F[c * S + lo + i] += g[i] / lx; } } }
    if (lx < 0) sg = -sg;
    return std::log(std::fabs(lx));
  }
  // (second derivatives of x over the moved coordinates contracted with G = J J^T) / x - |J^T grad x|^2 / x^2; Q2: second derivatives of the orbitals
  double lifts_lap(const real *J, int SD, const vector<double> *Q2) {
    const int nD = n * D, nq = N.nq; double sum = 0; static thread_local vector<real> G, dP[2], H; static thread_local vector<double> S1, t1, t2, Zt, iZ, R[2]; const int m0 = N.nup, m1 = n - N.nup;
    for (int s = 0; s < 2; s++) { Lifts &q = lw[s]; const Net::Lift &l = N.lf[s]; const int m = N.nsp(s), Sm = (m + 7) / 8 * 8, Sk = (l.nk + 7) / 8 * 8, Sr = pad<real>(m), lo = s ? N.nup : 0, SP = pad<real>(D * m); G.resize(D * D * m * Sr);
      for (int a = 0; a < D; a++) for (int c = a; c < D; c++) { real *g = &G[(a * D + c) * m * Sr]; mulT(J + (size_t)(a * n + lo) * SD, SD, m, J + (size_t)(c * n + lo) * SD, SD, m, nD, g, Sr, a == c); if (a != c) { real *h = &G[(c * D + a) * m * Sr]; for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) h[j * Sr + i] = g[i * Sr + j]; } }
      Zt.assign(m * Sm, 0.), iZ.assign(m * Sm, 0.); for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) Zt[j * Sm + i] = q.Z[i * Sm + j]; mulT(Zt.data(), Sm, m, M[s].data(), Sm, m, m, iZ.data(), Sm, false); // iZ[i][j] = sum_k inverse_jk Z_ki
      for (int a = 0, e = 0; a < D; a++) for (int c = a; c < D; c++, e++) { const real *g = &G[(a * D + c) * m * Sr]; const double w = a == c ? 1 : 2; // second derivatives over one electron
        for (int i = 0; i < m; i++) { double t = 0; const double *u = &q.ft[0][i * Sk], *v = &q.ft[1][i * Sk], *x = &q.Vt[0][i * Sk], *y = &q.Vt[1][i * Sk], *z = &Q2[s][(e * m + i) * Sm], *y2 = &iZ[i * Sm]; IVDEP for (int k = 0; k < l.nk; k++) t += l.K[k * D + a] * l.K[k * D + c] * (u[k] * x[k] - v[k] * y[k]); IVDEP for (int j = 0; j < m; j++) t += z[j] * y2[j]; sum -= w * t * g[i * Sr + i]; } }
      for (int a = 0; a < D; a++) { S1.assign(m * Sm, 0.), t1.assign(m * Sk, 0.), t2.assign(m * Sk, 0.); for (int i = 0; i < m; i++) for (int k = 0; k < l.nk; k++) t1[i * Sk + k] = l.K[k * D + a] * q.ft[0][i * Sk + k], t2[i * Sk + k] = l.K[k * D + a] * q.ft[1][i * Sk + k];
        add(S1, -1, t1, m, q.Vt[1], m, l.nk, Sk, Sm), add(S1, -1, t2, m, q.Vt[0], m, l.nk, Sk, Sm); t1.assign(&q.wt[a * m * Sm], &q.wt[a * m * Sm] + m * Sm), add(S1, -1, t1, m, Zt, m, m, Sm, Sm); // S1_ij = Re sum_K R_Ki V_Kj
        for (int c = 0; c < D; c++) { const real *g = &G[(a * D + c) * m * Sr]; double t = 0; for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) t += g[i * Sr + j] * q.wt[(c * m + j) * Sm + i] * S1[i * Sm + j]; sum -= 2 * t; } }
      // gradients of the sums P over the electrons of this spin: real parts, then imaginary parts
      dP[s].assign((size_t)2 * NB * nq * SP, 0); const size_t half = (size_t)NB * nq * SP; for (int c = 0; c < 2; c++) R[c].assign(D * l.nk * Sm, 0.);
      for (int a = 0; a < D; a++) { t1.assign(&q.wt[a * m * Sm], &q.wt[a * m * Sm] + m * Sm); for (int c = 0; c < 2; c++) { static thread_local vector<double> t; t.assign(l.nk * Sm, 0.), add(t, -1, q.f[c], l.nk, t1, m, m, Sm, Sm); double *r = &R[c][a * l.nk * Sm]; for (int k = 0; k < l.nk; k++) for (int i = 0; i < m; i++) r[k * Sm + i] = t[k * Sm + i] + (c ? 1 : -1) * l.K[k * D + a] * q.f[1 - c][k * Sm + i]; } }
      const int *e = l.e.data(); const double *w = l.w.data(); static thread_local vector<real> br, bi; br.resize(SP), bi.resize(SP);
      for (size_t k = 0; k < l.e.size() / 4; k++, e += 4, w += NB) { const double *er = &q.E[0][e[1] * Sm], *ei = &q.E[1][e[1] * Sm];
        for (int a = 0; a < D; a++) { const double *rr = &R[0][(a * l.nk + e[0]) * Sm], *ri = &R[1][(a * l.nk + e[0]) * Sm]; real *u = &br[a * m], *v = &bi[a * m]; IVDEP for (int i = 0; i < m; i++) u[i] = er[i] * rr[i] - ei[i] * ri[i], v[i] = er[i] * ri[i] + ei[i] * rr[i]; }
        for (int b = 0; b < NB; b++) { real *u = &dP[s][(size_t)(b * nq + e[2]) * SP], *v = u + half; const real x = w[b], y = w[b] * e[3]; IVDEP for (int i = 0; i < D * m; i++) u[i] += x * br[i], v[i] += y * bi[i]; } }
    }
    // one electron of each spin: 2 sum F_b(q) (dP G dP')
    const int S0 = pad<real>(D * m0), S1_ = pad<real>(D * m1); G.assign((size_t)D * m1 * S0, 0); static thread_local vector<real> Ju, Jd; Ju.resize((size_t)D * m0 * SD), Jd.resize((size_t)D * m1 * SD);
    for (int a = 0; a < D; a++) std::copy(J + (size_t)a * n * SD, J + (size_t)(a * n + m0) * SD, &Ju[(size_t)a * m0 * SD]), std::copy(J + (size_t)(a * n + m0) * SD, J + (size_t)(a * n + n) * SD, &Jd[(size_t)a * m1 * SD]);
    mulT(Jd.data(), SD, D * m1, Ju.data(), SD, D * m0, nD, G.data(), S0, false); H.assign((size_t)2 * NB * nq * S1_, 0); mulT(dP[0].data(), S0, 2 * NB * nq, G.data(), S0, D * m1, D * m0, H.data(), S1_, false);
    for (int c = 0; c < 2; c++) for (int k = 0; k < NB * nq; k++) { const real *a = &H[(size_t)(c * NB * nq + k) * S1_], *b = &dP[1][(size_t)(c * NB * nq + k) * S1_]; real t = 0; IVDEP for (int j = 0; j < D * m1; j++) t += a[j] * b[j]; sum += 2 * Fl[k] * t; }
    static thread_local vector<double> gx; gx.assign(SD, 0.); double g2 = 0; for (int s = 0; s < 2; s++) { const int m = N.nsp(s), Sm = (m + 7) / 8 * 8, lo = s ? N.nup : 0; for (int a = 0; a < D; a++) for (int i = 0; i < m; i++) { const real *p = J + (size_t)(a * n + lo + i) * SD; const double t = lw[s].g[a * Sm + i]; IVDEP for (int x = 0; x < nD; x++) gx[x] += t * p[x]; } }
    for (int x = 0; x < nD; x++) g2 += gx[x] * gx[x];
    return sum / lx - g2 / (lx * lx);
  }

  // log|psi|; lv 1: gradient over x (in 1/rs), 2: also derivatives over the numbers, o
  bool slopes; // whether the derivatives of the radial functions are wanted
  double value(const double *xb, int lv, double *g, double *o) {
    slopes = lv > 0;
    for (int i = 0; i < n; i++) for (int c = 0; c < D; c++) x[c * S + i] = xb[i * D + c] / N.rs;
    double val = 0; if (o) std::fill(o, o + N.size(), 0.);
    Y = x; for (int s = 0; s < N.S; s++) { st[s].z = Y; waves(s, Y.data()); val += forward(s, Y.data()); val += order(s, Y.data()); } waves(N.S, Y.data()); val += order(N.S, nullptr);
    phases(lv > 0); for (int c = 0; c < D; c++) for (int i = 0; i < n; i++) Y[c * S + i] -= sh[c];
    val += pull(lv > 0);
    sg = 1;
    for (int s = 0; s < 1 + (N.nup < n); s++) {
      const int m = N.nsp(s), Sm = (m + 7) / 8 * 8, lo = s ? N.nup : 0; double z;
      orbitals(s, lv ? 1 : 0, M[s], &W[s], nullptr);
      if (!lv && !N.nq) { val += logdet(M[s].data(), m, Sm, z), sg *= z; continue; }
      val += invert(M[s].data(), m, Sm, z, piv), sg *= z; if (!lv) continue; // M[j][i]: inverse
      for (int c = 0; c < D; c++) for (int i = 0; i < m; i++) { double t = 0; const double *q = &W[s][(c * m + i) * Sm]; for (int j = 0; j < m; j++) t += q[j] * M[s][j * Sm + i]; F[c * S + lo + i] = t; }
      if (o) mixing(s, o);
    }
    if (N.nq) val += lifts(lv, o);
    if (!lv) return val;
    order_back(N.S, nullptr, F.data(), o ? o + NT + 2 * N.ns : nullptr, nullptr);
    lam = F; for (int s = N.S - 1; s >= 0; s--) { if (!s) lamw = lam; backward(s, o); }
    double Ft[D] = {}; for (int c = 0; c < D; c++) for (int i = 0; i < n; i++) Ft[c] += F[c * S + i];
    if (N.moves) for (int c = 0; c < D; c++) for (int b = 0; b < D; b++) for (int i = 0; i < n; i++) lam[c * S + i] -= Ft[b] * T[(b * D + c) * S + i];
    if (pt) for (int k = 0; k < D * S; k++) lam[k] += pg[k];
    if (g) for (int i = 0; i < n; i++) for (int c = 0; c < D; c++) g[i * D + c] = lam[c * S + i];
    return val;
  }
  double potential() { // Ewald sum over rs, uses the pairs
    double E = N.self; const double *t = N.tab.data(), ih = 1 / N.tabh;
    for (int i = 0; i < n; i++) { const double *ri = &st[0].r[i * S]; double s = 0;
#pragma GCC ivdep
      for (int j = 0; j < i; j++) { double y = ri[j] * ih; int k = (int)y; y -= k; const double *c = t + 4 * k; s += (c[0] + y * (c[1] + y * (c[2] + y * c[3]))) / ri[j]; }
      E += s; }
    static thread_local vector<double> pw[2 * D]; int off[D];
    for (int c = 0; c < D; c++) { int g = N.gmax[c]; off[c] = g; vector<double> &a = pw[2 * c], &b = pw[2 * c + 1]; a.resize((2 * g + 1) * S), b.resize((2 * g + 1) * S);
      for (int i = 0; i < n; i++) { double q = 2 * M_PI / N.box[c] * x[c * S + i]; a[g * S + i] = 1, b[g * S + i] = 0; a[(g + 1) * S + i] = std::cos(q), b[(g + 1) * S + i] = std::sin(q); }
      for (int k = 2; k <= g; k++)
#pragma GCC ivdep
        for (int i = 0; i < n; i++) { double u = a[(g + k - 1) * S + i], w = b[(g + k - 1) * S + i], p = a[(g + 1) * S + i], q = b[(g + 1) * S + i]; a[(g + k) * S + i] = u * p - w * q, b[(g + k) * S + i] = u * q + w * p; }
      for (int k = 1; k <= g; k++) for (int i = 0; i < n; i++) a[(g - k) * S + i] = a[(g + k) * S + i], b[(g - k) * S + i] = -b[(g + k) * S + i]; }
    const int nG = N.gw.size();
    for (int k = 0; k < nG; k++) {
      const int *g = &N.gi[k * D]; const double *a0 = &pw[0][(off[0] + g[0]) * S], *b0 = &pw[1][(off[0] + g[0]) * S], *a1 = &pw[2][(off[1] + g[1]) * S], *b1 = &pw[3][(off[1] + g[1]) * S];
      const double *a2 = &pw[2 * D - 2][(off[D - 1] + g[D - 1]) * S], *b2 = &pw[2 * D - 1][(off[D - 1] + g[D - 1]) * S];
      double C = 0, Sn = 0;
#pragma GCC ivdep
      for (int i = 0; i < n; i++) { double u = a0[i] * a1[i] - b0[i] * b1[i], w = a0[i] * b1[i] + b0[i] * a1[i];
        if (D == 3) { double p = u * a2[i] - w * b2[i]; w = u * b2[i] + w * a2[i], u = p; } C += u, Sn += w; }
      E += N.gw[k] * (C * C + Sn * Sn);
    }
    return E;
  }


  // Laplacian of log|psi| over x: every round adds the second derivatives of what it does, contracted with P = J J^T, J = d(present coordinates) / dx
  struct Work { vector<real> dJ, J, Jt, T, X, P, Ms, Pn, Y, Gr, It, Wt, Wr, E, Z, row; vector<double> wt, it, K, dg, nr, ne, fl, dl, fa, da; };
  double laplacian() {
    static thread_local Work k; static thread_local vector<double> Q2[2]; static thread_local vector<double> mus; const int nD = n * D, SD = pad<real>(nD), G = N.G, L = N.L, Mq = N.wq, F1 = G * (1 + D) + L * D2 + Mq * (1 + D), FP = pad<real>(F1); const double irc2 = 1 / (N.rc * N.rc), irg2 = 1 / (N.rg * N.rg), rc = N.rc; double lap = 0;
    for (int s = 0; s < N.S; s++) {
      Stage &q = st[s]; const Round &P = N.R[s];
      if (s) { k.P.resize(nD * SD), mulT(k.J.data(), SD, nD, k.J.data(), SD, nD, nD, k.P.data(), SD, true); }
      k.T.assign(nD * SD, 0); // d(move before its limit) / d(coordinates); rows: coordinate a of electron i at a n + i
      if (G) { mus.resize(D * S); for (int i = 0; i < n; i++) for (int c = 0; c < D; c++) mus[c * S + i] = q.mu[i * D + c]; }
      // pairs, K = P_ii + P_jj - P_ij - P_ji contracted with the second derivatives of what depends on the separation of i and j
      const int nK = D * D; k.K.resize((nK + 2 * D + 4) * S), k.dg.resize(nK * S); double *K_ = k.K.data(), *Kd = K_ + nK * S, *tr = Kd + D * S, *dKd = tr + S;
      if (s) for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) for (int j = 0; j < n; j++) k.dg[(a * D + b) * S + j] = k.P[(size_t)(a * n + j) * SD + b * n + j];
      for (int i = 0; i < n; i++) {
        const double *ri = &q.r[i * S], *e[D]; for (int c = 0; c < D; c++) e[c] = &q.R[(c * n + i) * S];
        for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) { double *o = &K_[(a * D + b) * S];
          if (!s) { const double t = 2. * (a == b); for (int j = 0; j < n; j++) o[j] = t; continue; }
          const real *p1 = &k.P[(size_t)(a * n + i) * SD + b * n], *p2 = &k.P[(size_t)(b * n + i) * SD + a * n]; const double *dj = &k.dg[(a * D + b) * S], di = dj[i]; IVDEP for (int j = 0; j < n; j++) o[j] = di + dj[j] - p1[j] - p2[j]; }
        IVDEP for (int j = 0; j < n; j++) { double t = 0, u = 0; for (int a = 0; a < D; a++) { double y = 0; t += K_[(a * D + a) * S + j]; for (int b = 0; b < D; b++) y += K_[(a * D + b) * S + j] * e[b][j]; Kd[a * S + j] = y, u += y * e[a][j]; } tr[j] = t, dKd[j] = u; }
        for (int part = 0; part < 2; part++) {
          const int lo = part ? N.nup : 0, hi = part ? n : N.nup, kd = kind(i, part); if (lo == hi) continue;
          const double *pu = q.pu[kd].data(), cz = csize(i, lo), sl = s ? 0. : -cusp(i, lo) * cz; double sum = 0;
          IVDEP for (int j = lo; j < hi; j++) { const bool on = ri[j] < rc; const double rr = on ? ri[j] : 0.5 * rc; double f, d1, d2; piece<1>(pu, rr, irc2, f, d1, d2);
            const double E = sl * std::exp(-rr / cz), z = 1 - rr * rr * irc2, z1 = -6 * irc2 * z * z * rr, z2 = -6 * irc2 * z * z + 24 * irc2 * irc2 * rr * rr * z, e1 = -E / cz, e2 = E / (cz * cz);
            d1 += (e1 * z * z * z + E * z1) / rr, d2 += e2 * z * z * z + 2 * e1 * z1 + E * z2; sum += on ? d1 * tr[j] + (d2 - d1) / (rr * rr) * dKd[j] : 0.; }
          lap += sum / 2;
          const int at = i * S + (part ? q.cnt[2 * i] : 0), ct = G ? q.cnt[2 * i + part] : 0, off = n * S + 8; const int *id = &q.nb[at]; const double *nr = &q.nr[at], *ne[D]; for (int c = 0; c < D; c++) ne[c] = &q.ne[c * off + at];
          for (int l = 0; l < N.gr; l++) {
            const int a_ = kd * N.gr + l, b_ = kd * N.lr + l; const double fh = q.fh[a_ * S + i], *Hj = &q.pH[a_ * S], *Aj = &q.pA[a_ * D * S], *Lj = &q.pL[a_ * D * S]; double fv[D], fQ[D][D] = {}, mi[D]; for (int c = 0; c < D; c++) fv[c] = q.fv[(a_ * D + c) * S + i], mi[c] = q.mu[i * D + c];
            if (l < N.lr) for (int c = 0, m = 0; c < D; c++) for (int d = c; d < D; d++, m++) fQ[c][d] = fQ[d][c] = q.fQ[(b_ * D2 + m) * S + i];
            double sum = 0;
            IVDEP for (int j = 0; j < ct; j++) { const int J = id[j]; const double rr = nr[j]; double f, d1, d2, ql = fh, tq = 0, dKq = 0, md = 0, Ld = 0; shape2(rr, N.first + l, irg2, f, d1, d2);
              for (int a = 0; a < D; a++) md += mi[a] * ne[a][j], Ld += Lj[a * S + J] * ne[a][j], ql += mi[a] * Aj[a * S + J];
              for (int a = 0; a < D; a++) { double y = 0; const double va = fv[a] + Hj[J] * mi[a]; for (int b = 0; b < D; b++) { const double t = fQ[a][b] + 0.5 * (mi[a] * Lj[b * S + J] + mi[b] * Lj[a * S + J]); y += t * ne[b][j], tq += K_[(a * D + b) * S + J] * t; } ql += (va + y) * ne[a][j], dKq += Kd[a * S + J] * (va + 2 * y); }
              sum += ql * (d1 * tr[J] + (d2 - d1) / (rr * rr) * dKd[J]) + 2 * d1 * dKq + 2 * f * tq; }
            lap += sum;
          }
          if (Mq && ct) { static thread_local vector<double> buf; buf.resize((2 * N.npw + 9 + 3 * (1 + D)) * S); double *cc = buf.data(), *sn = cc + N.npw * S, *w = sn + N.npw * S, *U = w + 9 * S, sum = 0; window<2>(nr, ct, w), products(od[s], i, lo, ct, id, cc, sn);
            for (int t = 0; t < Mq / NW; t++) { std::fill(U, U + 3 * (1 + D) * S, 0.); // the weights of the sums times w, w' / r, (w'' - w' / r) / r^2
              for (int m = 0; m < NW; m++) for (int a = 0; a <= D; a++) { const int l = t * NW + m; const double g = a ? q.fp[(l * D + a - 1) * S + i] : q.fq[l * S + i]; for (int z = 0; z < 3; z++) { const double *f = w + (z * NW + m) * S; double *u = U + (z * (1 + D) + a) * S; IVDEP for (int j = 0; j < ct; j++) u[j] += g * f[j]; } }
              for (int k = 0; k < N.npw; k++) if (N.ps[k] == t) { const double *c = cc + k * S, *e = sn + k * S, *g = &N.po[k * (D + 1)], x = 1. / N.pm[t], y = N.pk[k], *U1 = U + (1 + D) * S, *U2 = U1 + (1 + D) * S;
                IVDEP for (int j = 0; j < ct; j++) { const int J = id[j]; double gd = 0, gg = 0, B0 = 0, B1 = 0, B2 = 0;
                  for (int a = 0; a < D; a++) { gd += g[a] * Kd[a * S + J], B0 += g[a] * U[(1 + a) * S + j], B1 += g[a] * U1[(1 + a) * S + j], B2 += g[a] * U2[(1 + a) * S + j]; for (int b = 0; b < D; b++) gg += g[a] * g[b] * K_[(a * D + b) * S + J]; }
                  sum += c[j] * (x * (U1[j] * tr[J] + U2[j] * dKd[J] - U[j] * gg) - 2 * y * B1 * gd) + e[j] * (y * (B0 * gg - B1 * tr[J] - B2 * dKd[J]) - 2 * x * U1[j] * gd); } } }
            lap += sum; }
        }
      }
      // products of the sums: rows of d(sums) / d(coordinates before) for every electron, and their products through P
      if (G) {
        k.Gr.resize(F1 * FP); vector<int> nb;
        for (int i = 0; i < n; i++) {
          // columns: the neighbours and the electron itself (at `me`) in their order
          const int n0 = q.cnt[2 * i], n1 = q.cnt[2 * i + 1], at = i * S, off = n * S + 8; nb.assign(&q.nb[at], &q.nb[at] + n0 + n1); const int me = std::lower_bound(nb.begin(), nb.end(), i) - nb.begin(); nb.insert(nb.begin() + me, i);
          const int m = nb.size(), mD = m * D, SM = pad<real>(mD), mu_ = n0 + (i < N.nup); // of the first block of partners
          k.nr.assign(m, 2 * rc), k.ne.assign(D * m, 0.); for (int y = 0; y < m - 1; y++) { const int z = y + (y >= me); k.nr[z] = q.nr[at + y]; for (int c = 0; c < D; c++) k.ne[c * m + z] = q.ne[c * off + at + y]; }
          k.Ms.assign(F1 * SM, 0); real *Ms = k.Ms.data(); const double *nr = k.nr.data(), *ne = k.ne.data();
          for (int part = 0; part < 2; part++) for (int l = 0; l < N.gr; l++) { const int y0 = part ? mu_ : 0, y1 = part ? m : mu_, kd = kind(i, part), a_ = kd * N.gr + l, b_ = kd * N.lr + l; if (y0 == y1) continue;
            k.fl.resize(m), k.dl.resize(m); double *fl = k.fl.data(), *dl = k.dl.data(); IVDEP for (int y = y0; y < y1; y++) shape(nr[y], N.first + l, irg2, fl[y], dl[y]);
            for (int c = 0; c < D; c++) { const double *ec = ne + c * m; real *o = &Ms[a_ * SM + c * m]; IVDEP for (int y = y0; y < y1; y++) o[y] = -dl[y] * ec[y];
              for (int a = 0; a < D; a++) { const double *ea = ne + a * m, u = a == c; o = &Ms[(G + a_ * D + a) * SM + c * m]; IVDEP for (int y = y0; y < y1; y++) o[y] = -(u * fl[y] + dl[y] * ec[y] * ea[y]); }
              if (l < N.lr) for (int a = 0, u = 0; a < D; a++) for (int b = a; b < D; b++, u++) { const double *ea = ne + a * m, *eb = ne + b * m, u1 = a == c, u2 = b == c; o = &Ms[(G * (1 + D) + b_ * D2 + u) * SM + c * m]; IVDEP for (int y = y0; y < y1; y++) o[y] = -(dl[y] * ec[y] * ea[y] * eb[y] + fl[y] * (u1 * eb[y] + u2 * ea[y])); } } }
          const int R0 = G * (1 + D) + L * D2, R1 = R0 + Mq; // rows of the scalars and vectors of the lattice around the electron
          if (Mq) { static thread_local vector<double> buf; buf.resize((2 * N.npw + 9 + (1 + D) * (1 + D)) * S); double *cc = buf.data(), *sn = cc + N.npw * S, *w = sn + N.npw * S, *U = w + 9 * S; window<1>(nr, m, w), products(od[s], i, 0, m, nb.data(), cc, sn);
            for (int t = 0; t < Mq / NW; t++) { std::fill(U, U + (1 + D) * (1 + D) * S, 0.); // c_t and its slopes, then the same for each component of s_t
              for (int k = 0; k < N.npw; k++) if (N.ps[k] == t) { const double *c = cc + k * S, *e = sn + k * S, *g = &N.po[k * (D + 1)], x = 1. / N.pm[t];
                for (int a = 0; a <= D; a++) for (int b = 0; b <= D; b++) { double *u = U + (a * (1 + D) + b) * S; const double z = (a ? N.pk[k] * g[a - 1] : b ? -x : x) * (b ? g[b - 1] : 1.); const double *v = (a > 0) != (b > 0) ? e : c; IVDEP for (int y = 0; y < m; y++) u[y] += z * v[y]; } }
              for (int f = 0; f < NW; f++) for (int a = 0; a <= D; a++) { const int l = t * NW + f; const double *w0 = w + f * S, *w1 = w0 + NW * S, *u0 = U + a * (1 + D) * S; const real sg = a ? 1 : -1;
                for (int c = 0; c < D; c++) { real *o = &Ms[(a ? R1 + l * D + a - 1 : R0 + l) * SM + c * m]; const double *u1 = u0 + (1 + c) * S, *ec = ne + c * m; IVDEP for (int y = 0; y < m; y++) o[y] = sg * (w1[y] * ec[y] * u0[y] + w0[y] * u1[y]); } } } }
          for (int a = 0; a < F1; a++) for (int c = 0; c < D; c++) { real *o = &Ms[a * SM + c * m], t = 0; o[me] = 0; for (int y = 0; y < m; y++) t += o[y]; o[me] = -t; }
          const real *Ys = Ms;
          if (s) { k.Y.resize(F1 * SM);
            if (m < n) { k.Pn.resize(mD * SM); for (int c = 0; c < D; c++) for (int y = 0; y < m; y++) { real *o = &k.Pn[(c * m + y) * SM]; const real *in = &k.P[(size_t)(c * n + nb[y]) * SD]; const int *id = nb.data();
              for (int b = 0; b < D; b++) { const real *p = in + b * n; real *z = o + b * m; IVDEP for (int x = 0; x < m; x++) z[x] = p[id[x]]; } for (int x = mD; x < SM; x++) o[x] = 0; } }
            mulT(Ms, SM, F1, m < n ? k.Pn.data() : k.P.data(), SM, mD, mD, k.Y.data(), SM, false); for (int a = 0; a < F1; a++) for (int x = mD; x < SM; x++) k.Y[a * SM + x] = 0;
            Ys = k.Y.data(); }
          mulT(Ys, SM, F1, Ms, SM, F1, mD, k.Gr.data(), FP, true);
          const real *Gm = k.Gr.data(); auto gr = [&](int a, int b) { return (double)Gm[a * FP + b]; };
          double h[MF], v[MF][D], Q[MF][D][D]; load(q, P, i, h, v, Q); const double *mu = &q.mu[i * D];
          double t = q.w[i] / P.tw, c0 = 1 / std::sqrt(1 + t * t), C1 = c0 * c0 * c0, C2 = -3 * t / P.tw * C1 * c0 * c0, sum = 0;
          static thread_local vector<double> E; E.assign((1 + D) * F1, 0.); double *wa = E.data(), *xa = wa + F1; // derivatives of w and of xi over the sums
          const int V0 = G, Q0 = G * (1 + D); auto two = [](int a, int b) { return a == b ? 1. : 2.; };
          for (int l = 0, y = 0; l < G; l++) for (int m = l; m < G; m++, y++) { sum += 2 * C1 * P.H[y] * gr(l, m); wa[l] += P.H[y] * h[m], wa[m] += P.H[y] * h[l];
            for (int c = 0; c < D; c++) sum += 2 * C1 * P.V[y] * gr(V0 + l * D + c, V0 + m * D + c), wa[V0 + l * D + c] += P.V[y] * v[m][c], wa[V0 + m * D + c] += P.V[y] * v[l][c]; }
          for (int l = 0, y = 0; l < L; l++) for (int m = l; m < L; m++, y++) for (int a = 0, u = 0; a < D; a++) for (int b = a; b < D; b++, u++) sum += 2 * C1 * P.W[y] * two(a, b) * gr(Q0 + l * D2 + u, Q0 + m * D2 + u), wa[Q0 + l * D2 + u] += P.W[y] * two(a, b) * Q[m][a][b], wa[Q0 + m * D2 + u] += P.W[y] * two(a, b) * Q[l][a][b];
          for (int l = 0; l < G; l++) { double t = P.e[l]; for (int m = 0; m < G; m++) { double y = P.E[l * G + m]; t += y * h[m]; for (int c = 0; c < D; c++) sum += 2 * y * mu[c] * gr(m, V0 + l * D + c), xa[c * F1 + m] += y * v[l][c]; } for (int c = 0; c < D; c++) xa[c * F1 + V0 + l * D + c] += t; }
          for (int l = 0; l < L; l++) { double bv[D] = {}; for (int m = 0; m < G; m++) { double y = P.B[l * G + m]; for (int b = 0; b < D; b++) { bv[b] += y * v[m][b]; for (int a = 0; a < D; a++) sum += 2 * y * mu[a] * gr(Q0 + l * D2 + ix(a, b), V0 + m * D + b), xa[a * F1 + V0 + m * D + b] += y * Q[l][a][b]; } }
            for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) xa[a * F1 + Q0 + l * D2 + ix(a, b)] += bv[b]; }
          if (Mq) { double y[MF + MQ], p[MQ][D]; view(q, P, i, h, y, p); const double *a = y + G; auto at = [&](int k) { return k < G ? k : R0 + k - G; };
            for (int l = 0, k = 0; l < Mq; l++) { double t = P.x[l]; wa[R0 + l] += P.J[l];
              for (int m = 0; m < G; m++) { const double z = P.O[l * G + m]; sum += 2 * C1 * z * gr(R0 + l, m), wa[R0 + l] += z * h[m], wa[m] += z * a[l]; }
              for (int m = l; m < Mq; m++, k++) sum += 2 * C1 * P.N[k] * gr(R0 + l, R0 + m), wa[R0 + l] += P.N[k] * a[m], wa[R0 + m] += P.N[k] * a[l];
              for (int m = 0; m < G + Mq; m++) { const double z = P.X[l * (G + Mq) + m]; t += z * y[m]; for (int c = 0; c < D; c++) sum += 2 * z * mu[c] * gr(at(m), R1 + l * D + c), xa[c * F1 + at(m)] += z * p[l][c]; }
              for (int c = 0; c < D; c++) xa[c * F1 + R1 + l * D + c] += t; }
            for (int l = 0; l < G; l++) { double t = 0; for (int m = 0; m < Mq; m++) { const double z = P.Y[l * Mq + m]; t += z * a[m]; for (int c = 0; c < D; c++) sum += 2 * z * mu[c] * gr(R0 + m, V0 + l * D + c), xa[c * F1 + R0 + m] += z * v[l][c]; } for (int c = 0; c < D; c++) xa[c * F1 + V0 + l * D + c] += t; } }
          // (gradient of w)^2
          double g2 = 0; for (int a = 0; a < F1; a++) if (wa[a] != 0) { double t = 0; for (int b = 0; b < F1; b++) t += wa[b] * Gm[a * FP + b]; g2 += wa[a] * t; }
          lap += sum + C2 * g2;
          // rows of the move: the electron's own sums
          k.row.assign((1 + D) * SM, 0); k.fa.assign(N.gr * m, 0.), k.da.assign(N.gr * m, 0.); real *row = k.row.data();
          for (int a = 0; a < D; a++) { std::fill(row, row + SM, real(0)); for (int u = 0; u < F1; u++) if (xa[a * F1 + u] != 0) { const real *r_ = &Ms[u * SM], t = xa[a * F1 + u]; IVDEP for (int b = 0; b < mD; b++) row[b] += t * r_[b]; }
            real *o = &k.T[(size_t)(a * n + i) * SD]; for (int c = 0; c < D; c++) for (int x = 0; x < m; x++) o[c * n + nb[x]] += row[c * m + x]; }
          // what this electron tells its partners: rows of C h, A v, L v, and the same times P
          k.Z.assign(2 * G * (1 + 2 * D) * SM, 0); real *Z = k.Z.data(), *ZY = Z + G * (1 + 2 * D) * SM;
          for (int l = 0; l < G; l++) for (int u = 0; u < G; u++) { const real cC = P.C[l * G + u], cA = P.A[l * G + u], cL = P.L[l * G + u];
            for (int w = 0; w < 2; w++) { const real *in = w ? Ys : Ms; real *o = w ? ZY : Z; { const real *y = &in[u * SM]; real *z = &o[l * SM]; IVDEP for (int x = 0; x < mD; x++) z[x] += cC * y[x]; }
              for (int b = 0; b < D; b++) { const real *y = &in[(G + u * D + b) * SM]; real *z1 = &o[(G + l * D + b) * SM], *z2 = &o[(G * (1 + D) + l * D + b) * SM]; IVDEP for (int x = 0; x < mD; x++) z1[x] += cA * y[x], z2[x] += cL * y[x]; } } }
          for (int part = 0; part < 2; part++) for (int l = 0; l < N.gr; l++) { const int y0 = part ? mu_ : 0, y1 = part ? m : mu_, kd = kind(i, part), a_ = kd * N.gr + l; if (y0 == y1) continue;
            k.fl.resize(m), k.dl.resize(m); double *fl = k.fl.data(), *dl = k.dl.data(); IVDEP for (int y = y0; y < y1; y++) shape(nr[y], N.first + l, irg2, fl[y], dl[y]);
            // second derivatives over the separation and this electron's sums; the partner's separation from this electron is -ne
            const real *yC = &ZY[a_ * SM], *yA = &ZY[(G + a_ * D) * SM], *yL = &ZY[(G * (1 + D) + a_ * D) * SM]; double t = 0; const int *id = nb.data(); const double *mu0 = mus.data(); const int Dm = D * m; (void)Dm;
            IVDEP for (int y = y0; y < y1; y++) { double md = 0, d[D], mk[D], cr = 0; for (int e = 0; e < D; e++) d[e] = -ne[e * m + y], mk[e] = mu0[e * S + id[y]], md += mk[e] * d[e];
              for (int e = 0; e < D; e++) { const double u1 = dl[y] * d[e]; cr += (u1 * md + fl[y] * mk[e]) * ((double)yC[e * m + y] - yC[e * m + me]);
                for (int b = 0; b < D; b++) { const double nA = (double)yA[b * SM + e * m + y] - yA[b * SM + e * m + me], nL = (double)yL[b * SM + e * m + y] - yL[b * SM + e * m + me]; cr += u1 * mk[b] * nA + ((u1 * md + fl[y] * mk[e]) * d[b] + (e == b) * fl[y] * md) * nL; } }
              t += cr; }
            lap += 2 * t;
            std::copy(fl + y0, fl + y1, &k.fa[l * m + y0]), std::copy(dl + y0, dl + y1, &k.da[l * m + y0]);
          }
          // rows of the partners' moves
          for (int y = 0; y < m; y++) if (y != me) { const int J = nb[y], kd = kind(i, y >= mu_); double d[D]; for (int e = 0; e < D; e++) d[e] = -ne[e * m + y];
            std::fill(row, row + (1 + D) * SM, real(0)); double M_[D][D] = {}; bool any = false; // row: what goes along d, then each component
            for (int l = 0; l < N.gr; l++) { const double f = k.fa[l * m + y], dly = k.da[l * m + y]; if (f == 0 && dly == 0) continue; const int a_ = kd * N.gr + l; any = true;
              real c0[1 + D]; const real *z[1 + D]; c0[0] = f, z[0] = &Z[a_ * SM]; for (int b = 0; b < D; b++) c0[1 + b] = f * d[b], z[1 + b] = &Z[(G * (1 + D) + a_ * D + b) * SM];
              IVDEP for (int x = 0; x < mD; x++) { real t = 0; for (int b = 0; b <= D; b++) t += c0[b] * z[b][x]; row[x] += t; }
              for (int a = 0; a < D; a++) { const real *q_ = &Z[(G + a_ * D + a) * SM], u = f; real *p = row + (1 + a) * SM; IVDEP for (int x = 0; x < mD; x++) p[x] += u * q_[x]; }
              const double Hi = q.pH[a_ * S + i]; double Ld = 0; for (int b = 0; b < D; b++) Ld += q.pL[(a_ * D + b) * S + i] * d[b];
              for (int a = 0; a < D; a++) for (int e = 0; e < D; e++) M_[a][e] += dly * d[e] * ((Hi + Ld) * d[a] + q.pA[(a_ * D + a) * S + i]) + f * ((Hi + Ld) * (a == e) + q.pL[(a_ * D + e) * S + i] * d[a]); }
            if (!any) continue;
            for (int a = 0; a < D; a++) { real *o = &k.T[(size_t)(a * n + J) * SD]; const real u = d[a], *r2 = row + (1 + a) * SM; const int *id = nb.data();
              if (m == n) { IVDEP for (int x = 0; x < mD; x++) o[x] += u * row[x] + r2[x]; }
              else for (int c = 0; c < D; c++) { real *p = o + c * n; const real *s1 = row + c * m, *s2 = r2 + c * m; IVDEP for (int x = 0; x < m; x++) p[id[x]] += u * s1[x] + s2[x]; }
              for (int e = 0; e < D; e++) o[e * n + J] += M_[a][e], o[e * n + i] -= M_[a][e]; }
          }
        }
      }
      if (N.nps) k.dJ.assign(nD * SD, 0), lap += order_lap(s, s ? k.J.data() : nullptr, SD, k.dJ.data());
      // d(moved) / dx = d(before) / dx + the limit of (T times it)
      if (s) { k.Jt.assign(nD * SD, 0); for (int a = 0; a < nD; a += 32) for (int b = 0; b < nD; b += 32) for (int c = a; c < std::min(nD, a + 32); c++) for (int d = b; d < std::min(nD, b + 32); d++) k.Jt[(size_t)d * SD + c] = k.J[(size_t)c * SD + d];
        k.X.resize(nD * SD); mulT(k.T.data(), SD, nD, k.Jt.data(), SD, nD, nD, k.X.data(), SD, false); }
      else k.X.swap(k.T);
      if (!s) { k.J.assign(nD * SD, 0); for (int a = 0; a < nD; a++) k.J[(size_t)a * SD + a] = 1; }
      if (G) for (int i = 0; i < n; i++) {
        const double *xi = &q.xi[i * D], *mu = &q.mu[i * D], lamx = 1 / (P.tx * P.tx); double x2 = 0, lx, mx = 0, l0[D], X[D][D]; for (int c = 0; c < D; c++) x2 += xi[c] * xi[c], mx += mu[c] * xi[c];
        const double k1 = 1 / std::sqrt(1 + x2 * lamx), k3 = k1 * k1 * k1 * lamx, k5 = 3 * k3 * k1 * k1 * lamx; lx = mx / (k1 - k3 * x2); for (int c = 0; c < D; c++) l0[c] = (mu[c] + k3 * lx * xi[c]) / k1; // l0: over the moved coordinates, mu = k1 l0 - k3 (l0.xi) xi
        const real *x[D]; for (int c = 0; c < D; c++) x[c] = &k.X[(size_t)(c * n + i) * SD];
        for (int c = 0; c < D; c++) for (int d = c; d < D; d++) { real t = 0; const real *a = x[c], *b = x[d]; IVDEP for (int j = 0; j < nD; j++) t += a[j] * b[j]; X[c][d] = X[d][c] = t; }
        for (int c = 0; c < D; c++) for (int d = 0; d < D; d++) lap += X[c][d] * (-k3 * (l0[c] * xi[d] + l0[d] * xi[c] + (c == d) * lx) + k5 * lx * xi[c] * xi[d]);
        for (int a = 0; a < D; a++) { real *o = &k.J[(size_t)(a * n + i) * SD]; for (int b = 0; b < D; b++) { const real t = k1 * (a == b) - k3 * xi[a] * xi[b], *z = x[b]; IVDEP for (int j = 0; j < nD; j++) o[j] += t * z[j]; } }
      }
      if (N.nps) for (size_t x = 0; x < nD * (size_t)SD; x++) k.J[x] += k.dJ[x];
      if (!s) for (int w = 0; w < N.nw; w++) { // density waves
        const double *cs = &wc[w * S], *sn = &ws[w * S], *K_ = &N.kw[w * D]; double C = 0, Sn = 0, k2 = 0, a = 0, b = 0; const double y = N.b[N.ks[w]] / n; for (int c = 0; c < D; c++) k2 += K_[c] * K_[c];
        if (N.nx) {
          double u[2][2], w2[2][2], A[2] = {}, B[2] = {}; N.weights(N.c, N.cs, N.ks[w], u), N.weights(N.b, N.bs, N.ks[w], w2); const Two t = two(cs, sn);
          for (int i = 0; i < n; i++) { double kl = 0; for (int c = 0; c < D; c++) kl += K_[c] * lamw[c * S + i]; A[i >= N.nup] += kl * cs[i], B[i >= N.nup] += kl * sn[i]; }
          for (int p = 0; p < 2; p++) { double X = 0, Y = 0; lap += 2 * k2 / n * u[p][p] * N.nsp(p); for (int q = 0; q < 2; q++) lap -= 2 * k2 / n * u[p][q] * (t.C[p] * t.C[q] + t.S[p] * t.S[q]), X += w2[p][q] / n * t.C[q], Y += w2[p][q] / n * t.S[q];
            lap -= 2 * k2 * (B[p] * X - A[p] * Y);
            for (int i = p ? N.nup : 0; i < (p ? n : N.nup); i++) { const double own = cs[i] * X + sn[i] * Y; for (int c = 0; c < D; c++) { real *o = &k.J[(size_t)(c * n + i) * SD]; for (int d = 0; d < D; d++) { const double kk = K_[c] * K_[d]; for (int q = 0; q < 2; q++) { const double t = kk * w2[p][q] / n; const int j0 = q ? N.nup : 0, j1 = q ? n : N.nup; IVDEP for (int j = j0; j < j1; j++) o[d * n + j] -= t * (cs[i] * cs[j] + sn[i] * sn[j]); } o[d * n + i] += kk * own; } } } }
          continue;
        }
        for (int i = 0; i < n; i++) { double kl = 0; for (int c = 0; c < D; c++) kl += K_[c] * lamw[c * S + i]; C += cs[i], Sn += sn[i], a += kl * cs[i], b += kl * sn[i]; }
        lap += N.c[N.ks[w]] / n * 2 * k2 * (n - C * C - Sn * Sn) - 2 * k2 * y * (b * C - a * Sn);
        if (y != 0) for (int i = 0; i < n; i++) { double own = cs[i] * C + sn[i] * Sn; for (int c = 0; c < D; c++) { real *o = &k.J[(size_t)(c * n + i) * SD]; for (int d = 0; d < D; d++) { double t = y * K_[c] * K_[d]; IVDEP for (int j = 0; j < n; j++) o[d * n + j] -= t * (cs[i] * cs[j] + sn[i] * sn[j]); o[d * n + i] += t * own; } } }
      }
    }
    lap += order_lap(N.S, k.J.data(), SD, nullptr);
    if (N.moves) for (int a = 0; a < D; a++) for (int i = 0; i < n; i++) { real *b = &k.J[(a * n + i) * SD]; for (int c = 0; c < D; c++) { const double *t = &T[(a * D + c) * S]; IVDEP for (int j = 0; j < n; j++) b[c * n + j] -= t[j]; } }
    for (int s = 0; s < 1 + (N.nup < n); s++) {
      const int m = N.nsp(s), Sm = (m + 7) / 8 * 8, Sr = pad<real>(m), lo = s ? N.nup : 0; vector<double> &Q = Q2[s];
      orbitals(s, 2, A[s], &W[s], &Q);
      k.it.assign(m * Sm, 0.); for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) k.it[i * Sm + j] = M[s][j * Sm + i]; // rows: electrons
      k.wt.resize(D * m * Sm); for (int c = 0; c < D; c++) mulT(&W[s][c * m * Sm], Sm, m, k.it.data(), Sm, m, m, &k.wt[c * m * Sm], Sm, false); // [i][j] = sum_k phi_k,c(y_i) inverse_kj
      k.Wr.assign(D * m * Sr, 0), k.Wt.assign(D * m * Sr, 0); for (int c = 0; c < D; c++) for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) k.Wr[(c * m + i) * Sr + j] = k.Wt[(c * m + j) * Sr + i] = k.wt[(c * m + i) * Sm + j];
      k.P.resize(std::max<size_t>(k.P.size(), n * SD));
      for (int a = 0; a < D; a++) for (int c = a; c < D; c++) {
        mulT(&k.J[(a * n + lo) * SD], SD, m, &k.J[(c * n + lo) * SD], SD, m, nD, k.P.data(), Sr, a == c);
        int e = ix(a, c); double t = 0, w = a == c ? 1. : 2.;
        for (int i = 0; i < m; i++) { double u = 0; const double *z = &Q[(e * m + i) * Sm], *y = &k.it[i * Sm]; IVDEP for (int j = 0; j < m; j++) u += z[j] * y[j]; t += u * k.P[i * Sr + i]; }
        lap += w * t; t = 0;
        for (int i = 0; i < m; i++) { const real *z = &k.Wr[(a * m + i) * Sr], *y = &k.Wt[(c * m + i) * Sr], *p = &k.P[i * Sr]; real u = 0; IVDEP for (int j = 0; j < m; j++) u += z[j] * y[j] * p[j]; t += u; }
        lap -= w * t;
      }
    }
    if (N.nq) lap += lifts_lap(k.J.data(), SD, Q2);
    if (pt) lap += pl;
    if (N.moves) for (int a = 0; a < D; a++) { double Ft = 0, ls = 0; for (int m = 0; m < D; m++) ls += cth[m] * N.Pm[m * D + a]; for (int i = 0; i < n; i++) Ft += F[a * S + i]; lap -= Ft * ls; }
    return lap;
  }
  vector<double> lamw; // derivatives of log|psi| over the coordinates after round 0
  double energy(const double *xb, double &val, double &lap, double &g2) {
    val = value(xb, 1, nullptr, nullptr); double *g = lam.data(); g2 = 0; for (int c = 0; c < D; c++) for (int i = 0; i < n; i++) g2 += g[c * S + i] * g[c * S + i];
    lap = laplacian();
    return -0.5 * (lap + g2) / (N.rs * N.rs) + potential() / N.rs;
  }
};

extern "C" {
// I: n, nup, S, C, K, first, gr, lr, ns, np, nw, moves, nG, nt, waves of the lattice, waves and entries of the orbitals of each spin ; F: rc, rs, kap, self, tabh, strength and limit of the pull, reach of the sums ; h0: means of the scalars (S x C gr), top: limits (S x 2)
Net *net_new(const int *I, const double *F, const double *box, const double *pts, const double *kw, const int *ks, const double *oq0, const double *oe0, const double *oq1, const double *oe1,
             const double *Gm, const double *Pm, const double *zd, const double *h0, const double *top, const double *gw, const int *gi, const int *gmax, const double *tab, const double *order, const int *star_of, const double *q0,
             const double *K0, const int *l0, const double *w0, const double *K1, const int *l1, const double *w1, const double *Fs) {
  Net *N = new Net;
  N->n = I[0], N->nup = I[1], N->S = I[2], N->C = I[3], N->K = I[4], N->first = I[5], N->gr = I[6], N->lr = I[7], N->G = N->C * N->gr, N->L = N->C * N->lr, N->ns = I[8], N->np = I[9], N->nw = I[10];
  N->moves = I[11]; const int nG = I[12], nt = I[13]; N->npw = I[14];
  N->rc = F[0], N->rs = F[1], N->kap = F[2], N->self = F[3], N->tabh = F[4], N->pb = F[5], N->pq = F[6], N->rg = std::min(F[7], F[0]), N->wq = NW * I[19], N->wide = std::min(F[8], F[0]), N->dense = std::pow(N->reach(), D) > 0.4 * N->n, N->po.assign(order, order + N->npw * (D + 1));
  N->ps.assign(star_of, star_of + N->npw), N->nps = 0; for (int t : N->ps) N->nps = std::max(N->nps, t + 1); N->pm.assign(N->nps, 0); for (int t : N->ps) N->pm[t]++;
  for (int k = 0; k < N->npw; k++) { double g = 0; for (int c = 0; c < D; c++) g += order[k * (D + 1) + c] * order[k * (D + 1) + c]; N->pk.push_back(D / (N->pm[N->ps[k]] * g)); }
  std::copy(box, box + D, N->box), N->pts.assign(pts, pts + N->np * D), N->kw.assign(kw, kw + N->nw * D), N->ks.assign(ks, ks + N->nw);
  for (int s = 0; s < 2; s++) { Net::Orb &o = N->orb[s]; o.nq = I[15 + 2 * s], o.ne = I[16 + 2 * s]; const double *q = s ? oq1 : oq0, *e = s ? oe1 : oe0; o.q.assign(q, q + o.nq * D);
    for (int k = 0; k < o.ne; k++, e += 5) o.iq.push_back((int)e[0]), o.col.push_back((int)e[1]), o.ec.push_back(e[2]), o.es.push_back(e[3]), o.w0.push_back(std::exp(-e[4] / 0.75));
    for (int k = 0; k < o.ne; k++) for (int j = 0; j < NT; j++) o.dw.push_back(std::exp(-e[(k - o.ne) * 5 + 4] * (1 << j) / 6) - o.w0[k]); }
  if (N->moves) std::copy(Gm, Gm + D * D, N->Gm), std::copy(Pm, Pm + D * D, N->Pm), std::copy(zd, zd + D, N->zd);
  N->R.resize(N->S); for (int s = 0; s < N->S; s++) N->R[s].h0.assign(h0 + s * N->G, h0 + (s + 1) * N->G), N->R[s].tw = top[2 * s], N->R[s].tx = top[2 * s + 1], N->R[s].q0.assign(q0 + s * N->wq, q0 + (s + 1) * N->wq);
  N->gw.assign(gw, gw + nG), N->gi.assign(gi, gi + nG * D), std::copy(gmax, gmax + D, N->gmax), N->tab.assign(tab, tab + 4 * nt);
  N->nx = I[25], N->nq = I[20], N->Fs.assign(Fs, Fs + NS * N->nq); for (int s = 0; s < 2; s++) { Net::Lift &l = N->lf[s]; l.nk = I[21 + 2 * s]; const int m = I[22 + 2 * s]; const double *K = s ? K1 : K0, *w = s ? w1 : w0; const int *e = s ? l1 : l0; l.K.assign(K, K + l.nk * D), l.e.assign(e, e + 4 * m), l.w.assign(w, w + NB * m); }
  return N;
}
void net_free(Net *N) { delete N; }
int net_size(const Net *N) { return N->size(); }
static void set(Net *N, const double *p) {
  const int G = N->G, L = N->L; auto take = [&](vector<double> &v, int k) { v.assign(p, p + k), p += k; };
  take(N->t, NT);
  for (auto &o : N->orb) { o.w = o.w0; for (int e = 0; e < o.ne; e++) for (int j = 0; j < NT; j++) o.w[e] += N->t[j] * o.dw[e * NT + j]; }
  take(N->c, N->ns), take(N->b, N->ns), take(N->cs, 2 * N->nx), take(N->bs, 2 * N->nx), take(N->f, 3 * N->nps * (N->S + 1)), take(N->m, 3 * N->nps * N->S), take(N->cq, N->nq ? NB * NS : 0);
  for (auto &r : N->R) take(r.u, N->C * N->K), take(r.H, G * (G + 1) / 2), take(r.V, G * (G + 1) / 2), take(r.W, L * (L + 1) / 2), take(r.e, G), take(r.E, G * G), take(r.B, L * G), take(r.C, G * G), take(r.A, G * G), take(r.L, G * G), take(r.J, N->wq), take(r.N, N->wq * (N->wq + 1) / 2), take(r.O, N->wq * G), take(r.x, N->wq), take(r.X, N->wq * (G + N->wq)), take(r.Y, G * N->wq);
}
void net_run(Net *N, const double *p, long nw, const double *x, int lv, double *la, double *sg, double *g, double *o) {
  set(N, p); const int nd = N->n * D, P = N->size();
#pragma omp parallel
  { _mm_setcsr(_mm_getcsr() | 0x8040); Walk w(*N);
#pragma omp for schedule(dynamic)
    for (long i = 0; i < nw; i++) { la[i] = w.value(x + i * nd, lv, lv ? g + i * nd : nullptr, lv > 1 ? o + i * P : nullptr), sg[i] = w.sg; if (lv) for (int k = 0; k < nd; k++) g[i * nd + k] /= N->rs; } }
}
void net_energy(Net *N, const double *p, long nw, const double *x, double *e, double *la, double *sg, double *lap, double *g2) {
  set(N, p); const int nd = N->n * D;
#pragma omp parallel
  { _mm_setcsr(_mm_getcsr() | 0x8040); Walk w(*N);
#pragma omp for schedule(dynamic)
    for (long i = 0; i < nw; i++) e[i] = w.energy(x + i * nd, la[i], lap[i], g2[i]), sg[i] = w.sg; }
}
// mean over walkers of the scalar sums of every round (for h0 and q0): out S x (G + sums over the lattice), and of their squares
void net_means(Net *N, const double *p, long nw, const double *x, double *out) {
  set(N, p); const int nd = N->n * D, G = N->G, B = G + N->wq, m = N->S * B; std::fill(out, out + 2 * m, 0.);
#pragma omp parallel
  { _mm_setcsr(_mm_getcsr() | 0x8040); Walk w(*N); vector<double> t(2 * m, 0.);
#pragma omp for schedule(dynamic)
    for (long i = 0; i < nw; i++) { w.value(x + i * nd, 0, nullptr, nullptr); for (int s = 0; s < N->S; s++) for (int l = 0; l < B; l++) for (int k = 0; k < N->n; k++) { double h = l < G ? w.st[s].h[l * w.S + k] : w.st[s].qs[(l - G) * w.S + k]; t[s * B + l] += h, t[m + s * B + l] += h * h; } }
#pragma omp critical
    for (int k = 0; k < 2 * m; k++) out[k] += t[k] / (double(nw) * N->n); }
}
// moves of all electrons. tau: time step in bohr^2 (spread sqrt(tau) per coordinate); drift: 1 along the gradient, kept below cap per electron, 0 plain. Positions in bohr
double net_sample(Net *N, const double *p, long nw, double *x, double *la, int moves, double tau, int drift, double cap, uint64_t seed) {
  set(N, p); const int nd = N->n * D; double acc = 0;
#pragma omp parallel reduction(+ : acc)
  { _mm_setcsr(_mm_getcsr() | 0x8040); Walk w(*N); vector<double> y(nd), g(nd), f(nd), v(nd), u(nd);
    auto lim = [&](vector<double> &g, vector<double> &v) { for (int i = 0; i < N->n; i++) { double s = 0; for (int c = 0; c < D; c++) s += g[i * D + c] * g[i * D + c]; s = 1 / std::sqrt(1 + s * tau * tau / (cap * cap)); for (int c = 0; c < D; c++) v[i * D + c] = s * tau * g[i * D + c]; } };
#pragma omp for schedule(dynamic)
    for (long i = 0; i < nw; i++) {
      std::mt19937_64 R(seed * 1000003ull + i); std::normal_distribution<double> Z; std::uniform_real_distribution<double> Un; double *X = x + i * nd;
      double l = w.value(X, drift, drift ? g.data() : nullptr, nullptr); if (drift) { for (auto &q : g) q /= N->rs; lim(g, v); }
      for (int m = 0; m < moves; m++) {
        double s = std::sqrt(tau), q = 0; for (int k = 0; k < nd; k++) { double z = Z(R); y[k] = X[k] + (drift ? v[k] : 0.) + s * z; q += z * z / 2; }
        double t = w.value(y.data(), drift, drift ? f.data() : nullptr, nullptr);
        if (drift) { for (auto &q : f) q /= N->rs; lim(f, u); for (int k = 0; k < nd; k++) { double z = (X[k] - y[k] - u[k]) / s; q -= z * z / 2; } } else q = 0;
        if (std::isfinite(t) && std::log(Un(R)) < 2 * (t - l) + q) { std::copy(y.begin(), y.end(), X), l = t, acc += 1; if (drift) g.swap(f), v.swap(u); }
      }
      la[i] = l;
    } }
  return acc / (double(nw) * moves);
}
}
