// The pair-motion state for 16 walkers at a time in single precision (REAL float) or 8 in double: log|psi|, sign, and by reverse differentiation
// its gradient over the electrons and over all numbers of the state. The formulas are those of ../state.py; lengths in units of rs.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
using std::vector;
typedef REAL Re; // float or double
typedef Re V __attribute__((vector_size(64)));
const int VL = 64 / sizeof(Re);
typedef float V16 __attribute__((vector_size(64)));
typedef double V8 __attribute__((vector_size(64)));
#define VECTOR_FUNCTION(NAME, F) \
  extern "C" V16 _ZGVeN16v_##F##f(V16); \
  extern "C" V8 _ZGVeN8v_##F(V8); \
  static inline V16 NAME(V16 x) { return _ZGVeN16v_##F##f(x); } \
  static inline V8 NAME(V8 x) { return _ZGVeN8v_##F(x); }
VECTOR_FUNCTION(Exp, exp)
VECTOR_FUNCTION(Sin, sin)
VECTOR_FUNCTION(Cos, cos)
VECTOR_FUNCTION(Tanh, tanh)
VECTOR_FUNCTION(Log, log)
extern "C" V16 _ZGVeN16vv_atan2f(V16, V16);
extern "C" V8 _ZGVeN8vv_atan2(V8, V8);
static inline V16 Atan2(V16 y, V16 x) { return _ZGVeN16vv_atan2f(y, x); }
static inline V8 Atan2(V8 y, V8 x) { return _ZGVeN8vv_atan2(y, x); }
static inline V set(Re a) { return V{} + a; }
static inline V16 Sqrt(V16 x) { return (V16)_mm512_sqrt_ps((__m512)x); }
static inline V8 Sqrt(V8 x) { return (V8)_mm512_sqrt_pd((__m512d)x); }
static inline V16 Round(V16 x) { return (V16)_mm512_roundscale_ps((__m512)x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
static inline V8 Round(V8 x) { return (V8)_mm512_roundscale_pd((__m512d)x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
static inline V Max(V a, V b) { return a > b ? a : b; }

template <class T> struct Al {
  typedef T value_type;
  Al() {}
  template <class U> Al(const Al<U> &) {}
  T *allocate(size_t n) { return (T *)std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64); }
  void deallocate(T *p, size_t) { std::free(p); }
  template <class U> bool operator==(const Al<U> &) const { return true; }
  template <class U> bool operator!=(const Al<U> &) const { return false; }
};
typedef vector<V, Al<V>> Vs;

const Re KNOT = .7, WIDTH2 = .36, MOVE_CAP2 = .81, CORE2 = .25; // as in state.py

struct Layer {
  int nin, u, ws, wv, wt, eta, P, Q, Pt, Qt, X1, X2, X3, W, b, uh, cv, ct; // where each block starts in the list of numbers
};
struct Net {
  int n, nup, K, As, Av, At, Mv, Mt, Mx, H, nl, npw, ncl, np; // ncl < 0: no terms of opposite spins
  bool spin;                                                   // waves of the spin density
  double L, rs;
  vector<Re> p;
  int pw, pwb, sw, swb, f0, cl; // f0, f2, e0, e2 follow each other
  vector<Layer> la;
  vector<Re> G; // waves of the density and their shells
  vector<double> Gd;
  vector<int> gi;
  vector<int> kx[2], ky[2]; // occupied waves without the constant, one of each pair (integers, units of 2 pi / L)
  vector<int> Kx[2], Ky[2]; // empty waves of the lifts
  vector<int> mem, first;   // lifts: empty and occupied wave of both spins, sorted by class; first member of each class
  // law of all lifts (state.py): for each spin the lifts of one electron (empty wave, occupied wave, transfer, sign) and their weights at nb times;
  // lq: the ns shapes at the nq transfers
  int nb = 0, ns = 0, nq = 0, cq = 0;
  vector<int> law[2];
  vector<double> lw[2], lq;
  // crystal (state.py): sites of either spin and three numbers gk for the shape of the orbitals around them. mix (sites x orbitals): orbitals made from
  // them, empty if every site has its own; extra: waves cos(k y + phase) for electrons more than sites. If the lattice moves with the electrons: Gs, two of its
  // reciprocal vectors, Ps, the lattice vectors dual to them (over 2 pi), and zs, the weights of the down spins in these density waves
  vector<double> site[2], mix[2], extra[2], Gs, Ps, zs;
  int gk = 0;
  bool crystal() const { return site[0].size(); }
  vector<double> strength(const double *c) const { // amplitude for each time and transfer; c: the numbers cq
    vector<double> F(nb * nq, 0.);
    for (int t = 0; t < nb; t++)
      for (int j = 0; j < ns; j++)
        for (int q = 0; q < nq; q++) F[t * nq + q] += c[t * ns + j] * lq[j * nq + q];
    return F;
  }
  bool lifted() const { return ncl > 0 || nb > 0; }
  void layout() {
    int o = 0;
    auto take = [&](int m) { o += m; return o - m; };
    int u0 = take(2 * K);
    pw = take(npw), pwb = take(npw), sw = spin ? take(npw) : 0, swb = spin ? take(npw) : 0;
    f0 = ncl >= 0 ? take(4 * K) : 0, cl = ncl > 0 ? take(ncl) : 0, cq = nb ? take(nb * ns) : 0, gk = crystal() ? take(3) : 0;
    la.resize(nl);
    for (int l = 0; l < nl; l++) {
      Layer &q = la[l];
      q.nin = As + Mv + Mt + Mx + (l ? H : 0);
      q.u = l ? take(2 * K) : u0;
      q.ws = take(2 * K * As), q.wv = take(2 * K * Av), q.wt = take(2 * K * At), q.eta = take(2 * K);
      q.P = take(Mv * Av), q.Q = take(Mv * Av), q.Pt = take(Mt * At), q.Qt = take(Mt * At);
      q.X1 = take(Mx * Av), q.X2 = take(Mx * Av), q.X3 = take(Mx * At);
      q.W = take(H * q.nin), q.b = take(H), q.uh = take(H), q.cv = take(Av * H), q.ct = take(Av * At);
    }
    np = o;
  }
};

// pair functions of one pair: B[k] and (dB/dr)/r for all k
struct Radial {
  V base, q, qi, g0, t, c0, e1, e2;
  V m[32], n_[32];
  int K, kb;
  void init(int K_) {
    K = K_, kb = K / 2;
    for (int k = 0; k < K; k++) m[k] = set(std::exp(-(k - kb) * (k - kb) * KNOT * KNOT / 2 / WIDTH2)), n_[k] = set(std::exp(-k * k * KNOT * KNOT / 2 / WIDTH2));
  }
  inline void at(V r2, V r, Re Lc) {
    V s = Max(1 - r2 / (Lc * Lc), V{}), d = r - kb * KNOT;
    c0 = s * s * s, e1 = -6 / (Lc * Lc) * s * s - c0 / WIDTH2, e2 = c0 * (KNOT / WIDTH2) / r;
    base = Exp(-d * d / (2 * WIDTH2)), q = Exp(d * (KNOT / WIDTH2)), qi = 1 / q, g0 = Exp(-r2 / (2 * WIDTH2)), t = Exp(-r * (KNOT / WIDTH2));
  }
  inline void values(V *B) const {
    V a = base, b = base * qi, g = g0;
    for (int k = kb; k < K; k++) B[k] = a * m[k], a *= q;
    for (int k = kb - 1; k >= 0; k--) B[k] = b * m[k], b *= qi;
    for (int k = 0; k < K; k++) B[k] = c0 * (B[k] + g * n_[k]), g *= t;
  }
  inline void slopes(V *B, V *D) const {
    V a = base, b = base * qi, g = g0;
    for (int k = kb; k < K; k++) B[k] = a * m[k], a *= q;
    for (int k = kb - 1; k >= 0; k--) B[k] = b * m[k], b *= qi;
    for (int k = 0; k < K; k++) {
      V u = B[k], w = g * n_[k];
      B[k] = c0 * (u + w), D[k] = e1 * (u + w) + e2 * (Re)k * (u - w), g *= t;
    }
  }
};

struct Wave {
  const Net &N;
  int n, K, m[2];
  Radial R;
  Vs X, S, Vxy, T, z, h, y, g, t1, t2, e, C, Sn, bX, bh, bhp, bS, gx, gp, M[2], A[2], W[2], W2[2], F, Hs, bF, bH, P[2], bP[2], f[2], Rk[2], Qk[2], px, py;
  Vs past[2];
  vector<Re> Fl, lw[2];
  V la, sg, rc[64], rs_[64], rz[64], rw[64], bracket;
  explicit Wave(const Net &N) : N(N), n(N.n), K(N.K) {
    m[0] = N.nup, m[1] = n - N.nup;
    R.init(K);
    int nl = N.nl, nin = N.As + N.Mv + N.Mt + N.Mx + N.H, G = N.gi.size();
    X.resize((nl + 1) * 2 * n), S.resize(nl * n * 2 * 5 * K), Vxy.resize(nl * n * 2 * N.Av), T.resize(nl * n * 2 * N.At), z.resize(nl * n * nin), h.resize(nl * n * N.H);
    g.resize(nl * n * N.Av), t1.resize(nl * n * N.Av), t2.resize(nl * n * N.Av), e.resize(nl * 2 * n), C.resize(G * n), Sn.resize(G * n);
    bX.resize(2 * n), bh.resize(n * N.H), bhp.resize(n * N.H), bS.resize(n * 2 * 5 * K), gx.resize(2 * n), gp.resize(N.np), F.resize(2 * n), Hs.resize(3 * n), bF.resize(2 * n), bH.resize(3 * n);
    for (int s = 0; s < 2; s++) {
      int q = m[s];
      M[s].resize(q * q), A[s].resize(q * q), W[s].resize(2 * q * q), W2[s].resize(3 * q * q);
      if (N.lifted()) {
        int k = N.Kx[s].size();
        f[s].resize(2 * k * q), P[s].resize(2 * k * q), bP[s].resize(2 * k * q), Rk[s].resize(4 * k * q), Qk[s].resize(2 * k * q);
      }
    }
    px.resize(2 * 14 * n), py.resize(2 * 14 * n);
    if (N.nb) {
      vector<double> d = N.strength(vector<double>(N.p.begin() + N.cq, N.p.begin() + N.cq + N.nb * N.ns).data());
      Fl.assign(d.begin(), d.end());
      for (int s = 0; s < 2; s++) lw[s].assign(N.lw[s].begin(), N.lw[s].end()), past[s].resize(2 * N.nb * N.nq);
    }
  }
  V *sums(int l, int i) { return &S[((l * n + i) * 2) * 5 * K]; }

  void layers() {
    const Re L = N.L, Lc = L / 2, rs = N.rs, Fc[2] = {Re(2.4) / std::sqrt(rs), Re(1.5) / std::sqrt(rs)}, ga[2] = {rs / 3, rs};
    const Re *p = N.p.data();
    const int As = N.As, Av = N.Av, At = N.At, Mv = N.Mv, Mt = N.Mt, Mx = N.Mx, H = N.H, G = N.gi.size();
    V U{}, low{};
    // Keep roundoff when summing thousands of terms. Constrain reassociation
    // of these three additions even with the engine's -ffast-math.
    auto accumulate = [&](V term) {
      V y = term + low;
      asm("" : "+v"(y));
      V next = U + y;
      asm("" : "+v"(next));
      V used = next - U;
      asm("" : "+v"(used));
      low = y - used;
      U = next;
    };
    std::fill(S.begin(), S.end(), V{}), std::fill(e.begin(), e.end(), V{});
    for (int k = 0; k < G; k++) { // long waves of the density and of the spin density
      V *c = &C[k * n], *s = &Sn[k * n], a{}, b{}, az{}, bz{};
      Re Gx = N.G[2 * k], Gy = N.G[2 * k + 1];
      for (int i = 0; i < n; i++) {
        V ph = X[2 * i] * Gx + X[2 * i + 1] * Gy;
        c[i] = Cos(ph), s[i] = Sin(ph);
        a += c[i], b += s[i];
        if (i < m[0]) az += c[i], bz += s[i]; else az -= c[i], bz -= s[i];
      }
      rc[k] = a, rs_[k] = b, rz[k] = az, rw[k] = bz;
      int q = N.gi[k];
      Re w = p[N.pwb + q] / n, wz = N.spin ? p[N.swb + q] / n : 0;
      accumulate(p[N.pw + q] / n * (a * a + b * b));
      if (N.spin) accumulate(p[N.sw + q] / n * (az * az + bz * bz));
      for (int i = 0; i < n; i++) {
        V v = w * (s[i] * a - c[i] * b) + (i < m[0] ? wz : -wz) * (s[i] * az - c[i] * bz);
        e[2 * i] += v * Gx, e[2 * i + 1] += v * Gy;
      }
    }
    for (int l = 0; l < N.nl; l++) {
      const Layer &q = N.la[l];
      const V *x = &X[l * 2 * n];
      for (int i = 0; i < n; i++) {
        V *si = sums(l, i);
        for (int j = i + 1; j < n; j++) {
          int c = (i < m[0]) != (j < m[0]);
          V dx = x[2 * i] - x[2 * j], dy = x[2 * i + 1] - x[2 * j + 1], B[32];
          dx -= L * Round(dx / L), dy -= L * Round(dy / L);
          V r2 = dx * dx + dy * dy, r = Sqrt(r2), a = dx * dx - dy * dy, b = 2 * dx * dy;
          R.at(r2, r, Lc), R.values(B);
          if (!l) accumulate(-ga[c] * Fc[c] * R.c0 * Exp(-r / Fc[c]));
          V *u = si + c * 5 * K, *v = sums(l, j) + c * 5 * K;
          for (int k = 0; k < K; k++) {
            V t = B[k], tx = t * dx, ty = t * dy, ta = t * a, tb = t * b;
            u[k] += t, v[k] += t, u[K + k] += tx, v[K + k] -= tx, u[2 * K + k] += ty, v[2 * K + k] -= ty, u[3 * K + k] += ta, v[3 * K + k] += ta, u[4 * K + k] += tb, v[4 * K + k] += tb;
          }
        }
      }
      for (int i = 0; i < n; i++) {
        const V *s = sums(l, i);
        int o = l * n + i;
        V *vx = &Vxy[o * 2 * Av], *vy = vx + Av, *ta = &T[o * 2 * At], *tb = ta + At, *zz = &z[o * (As + Mv + Mt + Mx + H)], *hh = &h[o * H], *gg = &g[o * Av], *a1 = &t1[o * Av], *a2 = &t2[o * Av];
        std::fill(vx, vx + 2 * Av, V{}), std::fill(ta, ta + 2 * At, V{}), std::fill(zz, zz + q.nin, V{});
        V ex = e[(l * n + i) * 2], ey = e[(l * n + i) * 2 + 1];
        for (int c = 0; c < 2; c++)
          for (int k = 0; k < K; k++) {
            int ck = c * K + k;
            V s0 = s[c * 5 * K + k], s1 = s[c * 5 * K + K + k], s2 = s[c * 5 * K + 2 * K + k], s3 = s[c * 5 * K + 3 * K + k], s4 = s[c * 5 * K + 4 * K + k];
            accumulate(.5f * p[q.u + ck] * s0), ex += p[q.eta + ck] * s1, ey += p[q.eta + ck] * s2;
            for (int a = 0; a < As; a++) zz[a] += p[q.ws + ck * As + a] * s0;
            for (int a = 0; a < Av; a++) vx[a] += p[q.wv + ck * Av + a] * s1, vy[a] += p[q.wv + ck * Av + a] * s2;
            for (int a = 0; a < At; a++) ta[a] += p[q.wt + ck * At + a] * s3, tb[a] += p[q.wt + ck * At + a] * s4;
          }
        auto dot = [&](int w, const V *v, int m) { V r{}; for (int a = 0; a < m; a++) r += p[w + a] * v[a]; return r; };
        for (int a = 0; a < Mv; a++) zz[As + a] = dot(q.P + a * Av, vx, Av) * dot(q.Q + a * Av, vx, Av) + dot(q.P + a * Av, vy, Av) * dot(q.Q + a * Av, vy, Av);
        for (int a = 0; a < Mt; a++) zz[As + Mv + a] = dot(q.Pt + a * At, ta, At) * dot(q.Qt + a * At, ta, At) + dot(q.Pt + a * At, tb, At) * dot(q.Qt + a * At, tb, At);
        for (int a = 0; a < Mx; a++) {
          V ax = dot(q.X1 + a * Av, vx, Av), ay = dot(q.X1 + a * Av, vy, Av), bx = dot(q.X2 + a * Av, vx, Av), by = dot(q.X2 + a * Av, vy, Av);
          zz[As + Mv + Mt + a] = dot(q.X3 + a * At, ta, At) * (ax * bx - ay * by) + dot(q.X3 + a * At, tb, At) * (ax * by + ay * bx);
        }
        if (l) std::copy(hh - n * H, hh - n * H + H, zz + As + Mv + Mt + Mx);
        for (int a = 0; a < H; a++) hh[a] = Tanh(dot(q.W + a * q.nin, zz, q.nin) + p[q.b + a]), accumulate(p[q.uh + a] * hh[a]);
        for (int a = 0; a < Av; a++) {
          gg[a] = dot(q.cv + a * H, hh, H), a1[a] = dot(q.ct + a * At, ta, At), a2[a] = dot(q.ct + a * At, tb, At);
          ex += (gg[a] + a1[a]) * vx[a] + a2[a] * vy[a], ey += (gg[a] - a1[a]) * vy[a] + a2[a] * vx[a];
        }
        e[(l * n + i) * 2] = ex, e[(l * n + i) * 2 + 1] = ey;
        V s2 = (ex * ex + ey * ey) / MOVE_CAP2, f = 1 / Sqrt(Sqrt(1 + s2 * s2));
        X[(l + 1) * 2 * n + 2 * i] = x[2 * i] + ex * f, X[(l + 1) * 2 * n + 2 * i + 1] = x[2 * i + 1] + ey * f;
      }
    }
    la = U;
  }

  // log|det| and inverse of every walker's matrix, in double precision
  void invert(int s) {
    int q = m[s];
    static thread_local vector<double> a;
    static thread_local vector<int> piv;
    a.resize(q * q), piv.resize(q);
    Re *in = (Re *)M[s].data(), *out = (Re *)A[s].data();
    for (int w = 0; w < VL; w++) {
      for (int i = 0; i < q * q; i++) a[i] = in[i * VL + w];
      double l = 0, sign = 1;
      for (int c = 0; c < q; c++) {
        int p = c;
        for (int r = c + 1; r < q; r++)
          if (std::fabs(a[r * q + c]) > std::fabs(a[p * q + c])) p = r;
        piv[c] = p;
        if (p != c) std::swap_ranges(&a[p * q], &a[p * q] + q, &a[c * q]), sign = -sign;
        double d = a[c * q + c], *ac = &a[c * q];
        if (d < 0) sign = -sign;
        l += std::log(std::fabs(d)), d = 1 / d, ac[c] = 1;
#pragma GCC ivdep
        for (int j = 0; j < q; j++) ac[j] *= d;
        for (int r = 0; r < q; r++) {
          if (r == c) continue;
          double g_ = a[r * q + c], *ar = &a[r * q];
          ar[c] = 0;
#pragma GCC ivdep
          for (int j = 0; j < q; j++) ar[j] -= g_ * ac[j];
        }
      }
      for (int c = q - 1; c >= 0; c--)
        if (piv[c] != c)
          for (int r = 0; r < q; r++) std::swap(a[r * q + c], a[r * q + piv[c]]);
      for (int i = 0; i < q * q; i++) out[i * VL + w] = a[i];
      la[w] += l, sg[w] *= sign;
    }
  }

  // powers of exp(2 pi i x / L) for every electron at its moved place: [electron][power 0..13] real and imaginary parts
  void powers() {
    const V *Y = &X[N.nl * 2 * n];
    Re g_ = 2 * M_PI / N.L;
    for (int d = 0; d < 2; d++) {
      Vs &t = d ? py : px;
      for (int i = 0; i < n; i++) {
        V a = Y[2 * i + d] * g_, c = Cos(a), s = Sin(a), *q = &t[i * 28];
        q[0] = set(1), q[14] = V{};
        for (int k = 1; k < 14; k++) q[k] = q[k - 1] * c - q[13 + k] * s, q[14 + k] = q[k - 1] * s + q[13 + k] * c;
      }
    }
  }
  inline void wave(int i, int kx, int ky, V &c, V &s) const {
    const V *a = &px[i * 28], *b = &py[i * 28];
    V ac = a[std::abs(kx)], as = kx < 0 ? -a[14 - kx] : a[14 + kx], bc = b[std::abs(ky)], bs = ky < 0 ? -b[14 - ky] : b[14 + ky];
    c = ac * bc - as * bs, s = as * bc + ac * bs;
  }

  // Orbitals around lattice sites: exp(k0 (cos a - 1) + k1 (cos b - 1) + k2 sin a sin b), (a, b) = 2 pi / L times the distance from the site. Fills
  // M (inverse in A) and with grad F and the derivatives over the three numbers
  V move[2], ph[4]; // common shift of the lattice; phases of the two density waves that fix it: sums of cos and sin
  Vs near, back_;   // the functions around the sites, and the inverse carried back to them
  void crystal(int s, bool grad) {
    const Re g_ = 2 * M_PI / N.L, k0 = N.p[N.gk], k1 = N.p[N.gk + 1], k2 = N.p[N.gk + 2];
    const int q = m[s], lo = s ? m[0] : 0, ns = N.site[s].size() / 2, no = N.mix[s].size() / ns; // electrons, sites, mixed orbitals
    const V *Y = &X[N.nl * 2 * n];
    V *Ms = M[s].data();
    if (no) near.resize(q * ns), back_.resize(ns * q);
    V *near_ = no ? near.data() : Ms;
    Re c0[256], s0[256], c1[256], s1[256];
    for (int j = 0; j < ns; j++) {
      double a = 2 * M_PI / N.L * N.site[s][2 * j], b = 2 * M_PI / N.L * N.site[s][2 * j + 1];
      c0[j] = std::cos(a), s0[j] = std::sin(a), c1[j] = std::cos(b), s1[j] = std::sin(b);
    }
    auto orbital = [&](int i, auto f) {
      V a = (Y[2 * (lo + i)] - move[0]) * g_, b = (Y[2 * (lo + i) + 1] - move[1]) * g_, ca = Cos(a), sa = Sin(a), cb = Cos(b), sb = Sin(b);
      for (int j = 0; j < ns; j++) f(j, ca * c0[j] + sa * s0[j], sa * c0[j] - ca * s0[j], cb * c1[j] + sb * s1[j], sb * c1[j] - cb * s1[j]);
    };
    for (int i = 0; i < q; i++) orbital(i, [&](int j, V c, V s, V d, V t) { near_[i * ns + j] = Exp(k0 * (c - 1) + k1 * (d - 1) + k2 * s * t); });
    auto wave = [&](int i, int k) {
      const double *e = &N.extra[s][3 * (k - no)];
      return (Y[2 * (lo + i)] - move[0]) * (Re)e[0] + (Y[2 * (lo + i) + 1] - move[1]) * (Re)e[1] + (Re)e[2];
    };
    if (no)
      for (int i = 0; i < q; i++) {
        V *o = Ms + i * q;
        std::fill(o, o + no, V{});
        for (int k = no; k < q; k++) o[k] = Cos(wave(i, k));
        for (int k = 0; k < ns; k++)
          for (int j = 0; j < no; j++) o[j] += near_[i * ns + k] * (Re)N.mix[s][k * no + j];
      }
    invert(s);
    if (!grad) return;
    const V *A_ = A[s].data();
    if (no) {
      std::fill(back_.begin(), back_.end(), V{}), A_ = back_.data();
      for (int k = 0; k < ns; k++)
        for (int j = 0; j < no; j++) {
          const Re w = N.mix[s][k * no + j];
          for (int i = 0; i < q; i++) back_[k * q + i] += w * A[s][j * q + i];
        }
    }
    V d0{}, d1{}, d2{};
    for (int i = 0; i < q; i++) {
      V fx{}, fy{};
      orbital(i, [&](int j, V c, V s, V d, V t) {
        V w = near_[i * ns + j] * A_[j * q + i];
        fx += w * (k2 * c * t - k0 * s), fy += w * (k2 * s * d - k1 * t), d0 += w * (c - 1), d1 += w * (d - 1), d2 += w * s * t;
      });
      F[2 * (lo + i)] = fx * g_, F[2 * (lo + i) + 1] = fy * g_;
      for (int k = no; no && k < q; k++) {
        V w = Sin(wave(i, k)) * A[s][k * q + i];
        F[2 * (lo + i)] -= w * (Re)N.extra[s][3 * (k - no)], F[2 * (lo + i) + 1] -= w * (Re)N.extra[s][3 * (k - no) + 1];
      }
    }
    gp[N.gk] += d0, gp[N.gk + 1] += d1, gp[N.gk + 2] += d2;
  }
  void find_shift() {
    move[0] = move[1] = V{};
    if (N.Gs.empty()) return;
    for (int k = 0; k < 2; k++) {
      Re gx_ = N.Gs[2 * k], gy_ = N.Gs[2 * k + 1];
      V c{}, s{};
      for (int i = 0; i < n; i++) { V a = X[2 * i] * gx_ + X[2 * i + 1] * gy_; Re z = i < m[0] ? 1 : N.zs[k]; c += z * Cos(a), s += z * Sin(a); }
      ph[2 * k] = c, ph[2 * k + 1] = s;
      V t = Atan2(s, c);
      move[0] += t * (Re)N.Ps[2 * k], move[1] += t * (Re)N.Ps[2 * k + 1];
    }
  }
  // the shift follows all electrons: its part of the gradient, from the sum of F
  void shift_gradient() {
    if (N.Gs.empty()) return;
    V fx{}, fy{};
    for (int i = 0; i < n; i++) fx += F[2 * i], fy += F[2 * i + 1];
    for (int k = 0; k < 2; k++) {
      Re gx_ = N.Gs[2 * k], gy_ = N.Gs[2 * k + 1];
      V c = ph[2 * k], s = ph[2 * k + 1], w = -(fx * (Re)N.Ps[2 * k] + fy * (Re)N.Ps[2 * k + 1]) / (c * c + s * s);
      for (int i = 0; i < n; i++) {
        V a = X[2 * i] * gx_ + X[2 * i + 1] * gy_, t = w * (i < m[0] ? 1 : (Re)N.zs[k]) * (c * Cos(a) + s * Sin(a));
        gx[2 * i] += t * gx_, gx[2 * i + 1] += t * gy_;
      }
    }
  }

  // determinants, and with grad the derivatives of log|psi| over the moved coordinates (bX), the bare ones (gx) and the numbers of the bracket (gp)
  void determinants(bool grad) {
    const Re g_ = 2 * M_PI / N.L;
    const bool pair = N.ncl >= 0;
    sg = set(1);
    if (N.crystal()) {
      find_shift();
      for (int s = 0; s < 2; s++)
        if (m[s]) crystal(s, grad);
      if (grad) shift_gradient(), std::copy(F.begin(), F.end(), bX.begin());
      return;
    }
    powers();
    for (int s = 0; s < 2; s++) {
      int q = m[s], nk = N.kx[s].size(), lo = s ? m[0] : 0;
      if (!q) continue;
      V *Ms = M[s].data();
      for (int i = 0; i < q; i++) {
        Ms[i * q] = set(1);
        for (int k = 0; k < nk; k++) wave(lo + i, N.kx[s][k], N.ky[s][k], Ms[i * q + 1 + k], Ms[i * q + 1 + nk + k]);
      }
      invert(s);
      if (!grad && !pair) continue;
      const V *a = A[s].data(); // rows: waves, columns: electrons
      for (int i = 0; i < q; i++) {
        V fx{}, fy{}, xx{}, xy{}, yy{};
        for (int k = 0; k < nk; k++) {
          Re kx = N.kx[s][k] * g_, ky = N.ky[s][k] * g_;
          V c = Ms[i * q + 1 + k], sn = Ms[i * q + 1 + nk + k], ac = a[(1 + k) * q + i], as = a[(1 + nk + k) * q + i], u = c * as - sn * ac, v = -(c * ac + sn * as);
          fx += kx * u, fy += ky * u, xx += kx * kx * v, xy += kx * ky * v, yy += ky * ky * v;
        }
        F[2 * (lo + i)] = fx, F[2 * (lo + i) + 1] = fy, Hs[3 * (lo + i)] = xx, Hs[3 * (lo + i) + 1] = xy, Hs[3 * (lo + i) + 2] = yy;
      }
    }
    if (!pair) {
      if (grad) std::copy(F.begin(), F.end(), bX.begin());
      return;
    }
    // sum over pairs of opposite spin
    const int nu = m[0];
    const Re L = N.L, Lc = L / 2, *p = N.p.data() + N.f0;
    V O{};
    std::fill(bF.begin(), bF.end(), V{}), std::fill(bH.begin(), bH.end(), V{});
    V gf[4 * 32];
    std::fill(gf, gf + 4 * K, V{});
    for (int i = 0; i < nu; i++)
      for (int j = nu; j < n; j++) {
        V dx = X[2 * i] - X[2 * j], dy = X[2 * i + 1] - X[2 * j + 1], B[32], D[32], w[4] = {}, w1[4] = {};
        dx -= L * Round(dx / L), dy -= L * Round(dy / L);
        V r2 = dx * dx + dy * dy, r = Sqrt(r2);
        R.at(r2, r, Lc), R.slopes(B, D);
        for (int k = 0; k < K; k++)
          for (int t = 0; t < 4; t++) w[t] += p[t * K + k] * B[k], w1[t] += p[t * K + k] * D[k];
        V ex = Exp(-r2 / CORE2), hh = (1 - ex) / r2, h1 = 2 * (ex / CORE2 - hh) / r2; // h1: (dh/dr)/r
        V ux = F[2 * i], uy = F[2 * i + 1], vx = F[2 * j], vy = F[2 * j + 1], du = dx * ux + dy * uy, dv = dx * vx + dy * vy, fl = ux * vx + uy * vy, al = du * dv - .5f * r2 * fl;
        V xx = Hs[3 * i] + Hs[3 * j], xy = Hs[3 * i + 1] + Hs[3 * j + 1], yy = Hs[3 * i + 2] + Hs[3 * j + 2], tr = xx + yy, a2 = dx * dx * xx + 2 * dx * dy * xy + dy * dy * yy - .5f * r2 * tr;
        O += w[0] * fl + w[1] * hh * al + w[2] * tr + w[3] * hh * a2;
        if (!grad) continue;
        V q1 = w[1] * hh, q3 = w[3] * hh;
        for (int k = 0; k < K; k++) gf[k] += B[k] * fl, gf[K + k] += B[k] * hh * al, gf[2 * K + k] += B[k] * tr, gf[3 * K + k] += B[k] * hh * a2;
        V c0 = w[0] - .5f * r2 * q1, d0 = w[2] - .5f * r2 * q3;
        bF[2 * i] += c0 * vx + q1 * dv * dx, bF[2 * i + 1] += c0 * vy + q1 * dv * dy, bF[2 * j] += c0 * ux + q1 * du * dx, bF[2 * j + 1] += c0 * uy + q1 * du * dy;
        V hx = d0 + q3 * dx * dx, hm = 2 * q3 * dx * dy, hy = d0 + q3 * dy * dy;
        bH[3 * i] += hx, bH[3 * i + 1] += hm, bH[3 * i + 2] += hy, bH[3 * j] += hx, bH[3 * j + 1] += hm, bH[3 * j + 2] += hy;
        V rad = w1[0] * fl + (w1[1] * hh + w[1] * h1) * al + w1[2] * tr + (w1[3] * hh + w[3] * h1) * a2 - q1 * fl - q3 * tr;
        V gx_ = rad * dx + q1 * (ux * dv + vx * du) + 2 * q3 * (dx * xx + dy * xy), gy_ = rad * dy + q1 * (uy * dv + vy * du) + 2 * q3 * (dx * xy + dy * yy);
        gx[2 * i] += gx_, gx[2 * i + 1] += gy_, gx[2 * j] -= gx_, gx[2 * j + 1] -= gy_;
      }
    if (N.lifted()) { // lifts of two electrons
      for (int s = 0; s < 2; s++) {
        int q = m[s], nk = N.kx[s].size(), lo = s ? m[0] : 0, nK = N.Kx[s].size();
        const V *a = A[s].data();
        V *fr = f[s].data(), *Pr = P[s].data();
        for (int k = 0; k < nK; k++) {
          V *u = fr + 2 * k * q, *v = u + q, *re = Pr + 2 * k * q, *im = re + q;
          for (int i = 0; i < q; i++) wave(lo + i, N.Kx[s][k], N.Ky[s][k], u[i], v[i]);
          auto mul = [&](int c, V &x, V &y) { V x_{}, y_{}; const V *t = a + c * q; for (int i = 0; i < q; i++) x_ += u[i] * t[i], y_ += v[i] * t[i]; x = x_, y = y_; };
          mul(0, re[0], im[0]);
          for (int c = 1; c <= nk; c++) {
            V cr, ci, sr, si;
            mul(c, cr, ci), mul(nk + c, sr, si);
            re[c] = .5f * (cr + si), im[c] = .5f * (ci - sr), re[nk + c] = .5f * (cr - si), im[nk + c] = .5f * (ci + sr);
          }
        }
      }
      if (grad)
        for (int s = 0; s < 2; s++) std::fill(bP[s].begin(), bP[s].end(), V{});
      const int *e_ = N.mem.data();
      const V *Pu = P[0].data(), *Pd = P[1].data();
      const Re *cl = N.p.data() + N.cl;
      for (int c = 0; c < N.ncl; c++) {
        V sum{};
        Re t = 2 * cl[c];
        for (int k = N.first[c]; k < N.first[c + 1]; k++) {
          int a = 2 * e_[4 * k] * m[0] + e_[4 * k + 1], b = 2 * e_[4 * k + 2] * m[1] + e_[4 * k + 3];
          V ar = Pu[a], ai = Pu[a + m[0]], br = Pd[b], bi = Pd[b + m[1]];
          sum += ar * br - ai * bi;
          if (grad) {
            V *u = &bP[0][a], *v = &bP[1][b];
            u[0] += t * br, u[m[0]] -= t * bi, v[0] += t * ar, v[m[1]] -= t * ai;
          }
        }
        O += t * sum;
        if (grad) gp[N.cl + c] = 2 * sum;
      }
      if (N.nb) { // all lifts by the law: products of two past densities
        const int nq = N.nq, nb = N.nb;
        for (int s = 0; s < 2; s++) {
          std::fill(past[s].begin(), past[s].end(), V{});
          const int *e = N.law[s].data(), q = m[s];
          const Re *w = lw[s].data();
          for (size_t r = 0; r < N.law[s].size() / 4; r++, e += 4, w += nb) {
            V re = P[s][2 * e[0] * q + e[1]], im = (Re)e[3] * P[s][(2 * e[0] + 1) * q + e[1]], *b = &past[s][2 * e[2]];
            for (int t = 0; t < nb; t++, b += 2 * nq) b[0] += w[t] * re, b[1] += w[t] * im;
          }
        }
        for (int t = 0; t < nb; t++)
          for (int k = 0; k < nq; k++) {
            const V *a = &past[0][2 * (t * nq + k)], *b = &past[1][2 * (t * nq + k)];
            V z = a[0] * b[0] + a[1] * b[1];
            O += Fl[t * nq + k] * z;
            if (grad)
              for (int j = 0; j < N.ns; j++) gp[N.cq + t * N.ns + j] += (Re)N.lq[j * nq + k] * z;
          }
        if (grad)
          for (int s = 0; s < 2; s++) {
            const int *e = N.law[s].data(), q = m[s];
            const Re *w = lw[s].data();
            for (size_t r = 0; r < N.law[s].size() / 4; r++, e += 4, w += nb) {
              const V *b = &past[1 - s][2 * e[2]];
              V re{}, im{};
              for (int t = 0; t < nb; t++, b += 2 * nq) {
                Re c = w[t] * Fl[t * nq + e[2]];
                re += c * b[0], im += c * b[1];
              }
              bP[s][2 * e[0] * q + e[1]] += re, bP[s][(2 * e[0] + 1) * q + e[1]] += (Re)e[3] * im;
            }
          }
      }
    }
    bracket = 1 + O;
    V ab = Max(bracket, -bracket), iq = 1 / bracket;
    la += Log(ab), sg = bracket < 0 ? -sg : sg;
    if (!grad) return;
    for (int i = 0; i < 2 * n; i++) gx[i] *= iq, bX[i] = F[i];
    for (int k = 0; k < 4 * K; k++) gp[N.f0 + k] = gf[k] * iq;
    for (int c = 0; c < N.ncl; c++) gp[N.cl + c] *= iq;
    for (int c = 0; c < N.nb * N.ns; c++) gp[N.cq + c] *= iq;
    for (int s = 0; s < 2; s++) {
      int q = m[s], nk = N.kx[s].size(), lo = s ? m[0] : 0;
      const V *a = A[s].data(), *Ms = M[s].data();
      V *w = W[s].data(), *w2 = W2[s].data(); // rows of the matrix replaced by first and second derivatives, times the inverse: [derivative][i][j]
      std::fill(W[s].begin(), W[s].end(), V{}), std::fill(W2[s].begin(), W2[s].end(), V{});
      for (int i = 0; i < q; i++) {
        V t3[4] = {};
        for (int k = 0; k < nk; k++) {
          Re kx = N.kx[s][k] * g_, ky = N.ky[s][k] * g_;
          V c = Ms[i * q + 1 + k], sn = Ms[i * q + 1 + nk + k];
          const V *ac = a + (1 + k) * q, *as = a + (1 + nk + k) * q;
          V *u0 = w + i * q, *u1 = w + (q + i) * q, *v0 = w2 + i * q, *v1 = w2 + (q + i) * q, *v2 = w2 + (2 * q + i) * q;
          for (int j = 0; j < q; j++) {
            V u = c * as[j] - sn * ac[j], v = -(c * ac[j] + sn * as[j]);
            u0[j] += kx * u, u1[j] += ky * u, v0[j] += (kx * kx) * v, v1[j] += (kx * ky) * v, v2[j] += (ky * ky) * v;
          }
          V u = sn * ac[i] - c * as[i];
          t3[0] += (kx * kx * kx) * u, t3[1] += (kx * kx * ky) * u, t3[2] += (kx * ky * ky) * u, t3[3] += (ky * ky * ky) * u;
        }
        const V *b = &bF[2 * (lo + i)], *d = &bH[3 * (lo + i)], *hh = &Hs[3 * (lo + i)];
        bX[2 * (lo + i)] += iq * (b[0] * hh[0] + b[1] * hh[1] + d[0] * t3[0] + d[1] * t3[1] + d[2] * t3[2]);
        bX[2 * (lo + i) + 1] += iq * (b[0] * hh[1] + b[1] * hh[2] + d[0] * t3[1] + d[1] * t3[2] + d[2] * t3[3]);
      }
      for (int j = 0; j < q; j++) {
        V sx{}, sy{};
        for (int i = 0; i < q; i++) {
          const V *b = &bF[2 * (lo + i)], *d = &bH[3 * (lo + i)];
          V t = b[0] * w[i * q + j] + b[1] * w[(q + i) * q + j] + d[0] * w2[i * q + j] + d[1] * w2[(q + i) * q + j] + d[2] * w2[(2 * q + i) * q + j];
          sx += t * w[j * q + i], sy += t * w[(q + j) * q + i];
        }
        bX[2 * (lo + j)] -= iq * sx, bX[2 * (lo + j) + 1] -= iq * sy;
      }
      if (N.lifted()) {
        int nK = N.Kx[s].size();
        for (int k = 0; k < nK; k++) {
          const V *u = &f[s][2 * k * q], *v = u + q;
          V *br = &bP[s][2 * k * q], *bi = br + q, cr[64], ci[64];
          cr[0] = br[0], ci[0] = bi[0];
          for (int c = 1; c <= nk; c++) cr[c] = .5f * (br[c] + br[nk + c]), ci[nk + c] = .5f * (br[c] - br[nk + c]), ci[c] = .5f * (bi[c] + bi[nk + c]), cr[nk + c] = .5f * (bi[nk + c] - bi[c]);
          Re Kx = N.Kx[s][k] * g_, Ky = N.Ky[s][k] * g_;
          V qr[64], qi[64];
          std::fill(qr, qr + q, V{}), std::fill(qi, qi + q, V{});
          for (int c = 0; c < q; c++) {
            const V *t = a + c * q;
            for (int j = 0; j < q; j++) qr[j] += cr[c] * t[j], qi[j] += ci[c] * t[j];
          }
          for (int j = 0; j < q; j++) {
            V xr = -Kx * v[j], xi = Kx * u[j], yr = -Ky * v[j], yi = Ky * u[j];
            const V *w0 = w + j * q, *w1 = w + (q + j) * q;
            for (int i = 0; i < q; i++) xr -= u[i] * w0[i], xi -= v[i] * w0[i], yr -= u[i] * w1[i], yi -= v[i] * w1[i];
            bX[2 * (lo + j)] += iq * (xr * qr[j] + xi * qi[j]), bX[2 * (lo + j) + 1] += iq * (yr * qr[j] + yi * qi[j]);
          }
        }
      }
    }
  }

  // back through the stages; with numbers also the gradient over them
  void back(bool numbers) {
    const Re L = N.L, Lc = L / 2, rs = N.rs, Fc[2] = {Re(2.4) / std::sqrt(rs), Re(1.5) / std::sqrt(rs)}, ga[2] = {rs / 3, rs};
    const Re *p = N.p.data();
    const int As = N.As, Av = N.Av, At = N.At, Mv = N.Mv, Mt = N.Mt, Mx = N.Mx, H = N.H, G = N.gi.size(), NZ = As + Mv + Mt + Mx + H;
    std::fill(bh.begin(), bh.end(), V{});
    for (int l = N.nl - 1; l >= 0; l--) {
      const Layer &q = N.la[l];
      const V *x = &X[l * 2 * n];
      V *pg = gp.data();
      std::fill(bhp.begin(), bhp.end(), V{});
      Vs be(2 * n);
      for (int i = 0; i < n; i++) {
        int o = l * n + i;
        const V *s = sums(l, i), *vx = &Vxy[o * 2 * Av], *vy = vx + Av, *ta = &T[o * 2 * At], *tb = ta + At, *zz = &z[o * NZ], *hh = &h[o * H], *gg = &g[o * Av], *a1 = &t1[o * Av], *a2 = &t2[o * Av];
        V ex = e[2 * o], ey = e[2 * o + 1], s2 = (ex * ex + ey * ey) / MOVE_CAP2, u = 1 + s2 * s2, f = 1 / Sqrt(Sqrt(u)), df = -s2 * f / u / MOVE_CAP2 * (bX[2 * i] * ex + bX[2 * i + 1] * ey);
        V bx = f * bX[2 * i] + df * ex, by = f * bX[2 * i + 1] + df * ey;
        be[2 * i] = bx, be[2 * i + 1] = by;
        V bz[128], by_[64], bVx[32], bVy[32], bTa[32], bTb[32], bg[32], b1[32], b2[32];
        std::fill(bTa, bTa + At, V{}), std::fill(bTb, bTb + At, V{});
        for (int a = 0; a < Av; a++) {
          bg[a] = bx * vx[a] + by * vy[a], b1[a] = bx * vx[a] - by * vy[a], b2[a] = bx * vy[a] + by * vx[a];
          bVx[a] = bx * (gg[a] + a1[a]) + by * a2[a], bVy[a] = by * (gg[a] - a1[a]) + bx * a2[a];
          for (int t = 0; t < At; t++) bTa[t] += p[q.ct + a * At + t] * b1[a], bTb[t] += p[q.ct + a * At + t] * b2[a];
        }
        std::fill(bz, bz + q.nin, V{});
        for (int a = 0; a < H; a++) {
          V b = bh[i * H + a] + p[q.uh + a];
          for (int v = 0; v < Av; v++) b += p[q.cv + v * H + a] * bg[v];
          b *= 1 - hh[a] * hh[a], by_[a] = b;
          for (int c = 0; c < q.nin; c++) bz[c] += p[q.W + a * q.nin + c] * b;
        }
        if (l)
          for (int a = 0; a < H; a++) bhp[i * H + a] = bz[As + Mv + Mt + Mx + a];
        auto dot = [&](int w, const V *v, int m) { V r{}; for (int a = 0; a < m; a++) r += p[w + a] * v[a]; return r; };
        auto add = [&](int w, V a, V *b, int m) { for (int c = 0; c < m; c++) b[c] += p[w + c] * a; };
        auto out = [&](int w, V a, const V *v, int m) { for (int c = 0; c < m; c++) pg[w + c] += a * v[c]; };
        auto two = [&](int P_, int Q_, const V *v, V b, V *bv, int m) { // b x (P.v)(Q.v)
          V a = dot(P_, v, m) * b, c = dot(Q_, v, m) * b;
          add(P_, c, bv, m), add(Q_, a, bv, m);
          if (numbers) out(P_, c, v, m), out(Q_, a, v, m);
        };
        for (int a = 0; a < Mv; a++) two(q.P + a * Av, q.Q + a * Av, vx, bz[As + a], bVx, Av), two(q.P + a * Av, q.Q + a * Av, vy, bz[As + a], bVy, Av);
        for (int a = 0; a < Mt; a++) two(q.Pt + a * At, q.Qt + a * At, ta, bz[As + Mv + a], bTa, At), two(q.Pt + a * At, q.Qt + a * At, tb, bz[As + Mv + a], bTb, At);
        for (int a = 0; a < Mx; a++) {
          int w1 = q.X1 + a * Av, w2 = q.X2 + a * Av, w3 = q.X3 + a * At;
          V ax = dot(w1, vx, Av), ay = dot(w1, vy, Av), cx = dot(w2, vx, Av), cy = dot(w2, vy, Av), b = bz[As + Mv + Mt + a], tx = b * dot(w3, ta, At), ty = b * dot(w3, tb, At);
          V r = b * (ax * cx - ay * cy), k = b * (ax * cy + ay * cx), bax = tx * cx + ty * cy, bay = ty * cx - tx * cy, bcx = tx * ax + ty * ay, bcy = ty * ax - tx * ay;
          add(w3, r, bTa, At), add(w3, k, bTb, At), add(w1, bax, bVx, Av), add(w1, bay, bVy, Av), add(w2, bcx, bVx, Av), add(w2, bcy, bVy, Av);
          if (numbers) out(w3, r, ta, At), out(w3, k, tb, At), out(w1, bax, vx, Av), out(w1, bay, vy, Av), out(w2, bcx, vx, Av), out(w2, bcy, vy, Av);
        }
        V *bs = &bS[i * 2 * 5 * K];
        for (int c = 0; c < 2; c++)
          for (int k = 0; k < K; k++) {
            int ck = c * K + k;
            V r0 = set(.5f * p[q.u + ck]), r1 = p[q.eta + ck] * bx, r2 = p[q.eta + ck] * by, r3{}, r4{};
            for (int a = 0; a < As; a++) r0 += p[q.ws + ck * As + a] * bz[a];
            for (int a = 0; a < Av; a++) r1 += p[q.wv + ck * Av + a] * bVx[a], r2 += p[q.wv + ck * Av + a] * bVy[a];
            for (int a = 0; a < At; a++) r3 += p[q.wt + ck * At + a] * bTa[a], r4 += p[q.wt + ck * At + a] * bTb[a];
            V *t = bs + c * 5 * K + k;
            t[0] = r0, t[K] = r1, t[2 * K] = r2, t[3 * K] = r3, t[4 * K] = r4;
          }
        if (numbers) {
          for (int a = 0; a < H; a++) pg[q.b + a] += by_[a], pg[q.uh + a] += hh[a], out(q.W + a * q.nin, by_[a], zz, q.nin);
          for (int v = 0; v < Av; v++) {
            out(q.cv + v * H, bg[v], hh, H);
            for (int t = 0; t < At; t++) pg[q.ct + v * At + t] += b1[v] * ta[t] + b2[v] * tb[t];
          }
          for (int c = 0; c < 2; c++)
            for (int k = 0; k < K; k++) {
              int ck = c * K + k;
              const V *t = s + c * 5 * K + k;
              pg[q.u + ck] += .5f * t[0], pg[q.eta + ck] += bx * t[K] + by * t[2 * K];
              for (int a = 0; a < As; a++) pg[q.ws + ck * As + a] += t[0] * bz[a];
              for (int a = 0; a < Av; a++) pg[q.wv + ck * Av + a] += t[K] * bVx[a] + t[2 * K] * bVy[a];
              for (int a = 0; a < At; a++) pg[q.wt + ck * At + a] += t[3 * K] * bTa[a] + t[4 * K] * bTb[a];
            }
        }
      }
      for (int i = 0; i < n; i++) { // pairs
        const V *bi = &bS[i * 2 * 5 * K];
        for (int j = i + 1; j < n; j++) {
          int c = (i < m[0]) != (j < m[0]);
          V dx = x[2 * i] - x[2 * j], dy = x[2 * i + 1] - x[2 * j + 1], B[32], D[32];
          dx -= L * Round(dx / L), dy -= L * Round(dy / L);
          V r2 = dx * dx + dy * dy, r = Sqrt(r2), a = dx * dx - dy * dy, b = 2 * dx * dy, rad{}, sx{}, sy{}, sa{}, sb{};
          R.at(r2, r, Lc), R.slopes(B, D);
          const V *u = bi + c * 5 * K, *v = &bS[j * 2 * 5 * K] + c * 5 * K;
          for (int k = 0; k < K; k++) {
            V c1 = u[K + k] - v[K + k], c2 = u[2 * K + k] - v[2 * K + k], c3 = u[3 * K + k] + v[3 * K + k], c4 = u[4 * K + k] + v[4 * K + k];
            rad += D[k] * (u[k] + v[k] + dx * c1 + dy * c2 + a * c3 + b * c4), sx += B[k] * c1, sy += B[k] * c2, sa += B[k] * c3, sb += B[k] * c4;
          }
          if (!l) {
            V ee = ga[c] * Fc[c] * Exp(-r / Fc[c]), s_ = Max(1 - r2 / (Lc * Lc), V{});
            rad += ee * (R.c0 / (Fc[c] * r) + 6 / (Lc * Lc) * s_ * s_);
          }
          V fx = rad * dx + sx + 2 * (dx * sa + dy * sb), fy = rad * dy + sy + 2 * (dx * sb - dy * sa);
          bX[2 * i] += fx, bX[2 * i + 1] += fy, bX[2 * j] -= fx, bX[2 * j + 1] -= fy;
        }
      }
      if (!l)
        for (int k = 0; k < G; k++) {
          const V *c = &C[k * n], *s = &Sn[k * n];
          Re Gx = N.G[2 * k], Gy = N.G[2 * k + 1];
          int gi = N.gi[k];
          Re w = p[N.pwb + gi] / n, wz = N.spin ? p[N.swb + gi] / n : 0, a = 2 * p[N.pw + gi] / n, az = N.spin ? 2 * p[N.sw + gi] / n : 0;
          V Sa{}, Ca{}, Sz{}, Cz{};
          for (int i = 0; i < n; i++) {
            V b = be[2 * i] * Gx + be[2 * i + 1] * Gy, bz_ = i < m[0] ? b : -b;
            Sa += b * s[i], Ca += b * c[i], Sz += bz_ * s[i], Cz += bz_ * c[i];
          }
          for (int j = 0; j < n; j++) {
            Re zj = j < m[0] ? 1 : -1;
            V b = be[2 * j] * Gx + be[2 * j + 1] * Gy;
            V t = w * (b * (c[j] * rc[k] + s[j] * rs_[k]) - s[j] * Sa - c[j] * Ca) + a * (c[j] * rs_[k] - s[j] * rc[k]);
            if (N.spin) t += zj * (wz * (b * (c[j] * rz[k] + s[j] * rw[k]) - s[j] * Sz - c[j] * Cz) + az * (c[j] * rw[k] - s[j] * rz[k]));
            bX[2 * j] += t * Gx, bX[2 * j + 1] += t * Gy;
          }
          if (numbers) {
            pg[N.pw + gi] += (rc[k] * rc[k] + rs_[k] * rs_[k]) / (Re)n, pg[N.pwb + gi] += (Sa * rc[k] - Ca * rs_[k]) / (Re)n;
            if (N.spin) pg[N.sw + gi] += (rz[k] * rz[k] + rw[k] * rw[k]) / (Re)n, pg[N.swb + gi] += (Sz * rz[k] - Cz * rw[k]) / (Re)n;
          }
        }
      bh.swap(bhp);
    }
    for (int i = 0; i < 2 * n; i++) gx[i] += bX[i];
  }

  // positions in units of rs are in X; level 0: value, 1: also the gradient over the electrons (gx, per rs), 2: also over the numbers (gp)
  void run(int level) {
    if (level) std::fill(gx.begin(), gx.end(), V{});
    if (level > 1) std::fill(gp.begin(), gp.end(), V{});
    layers();
    determinants(level > 0);
    if (level) back(level > 1);
  }
};
