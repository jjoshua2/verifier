// Local energy of the pair-motion state by a forward Laplacian, one walker at a time. The part up to the determinants follows ibf.cpp of
// research/record-book/iterated (branch claude/project-thread-lvyxf2, another thread of this project): one electron at a time, so that everything
// stays in cache, and the derivatives over all coordinates side by side in vector registers. New here: waves of the spin density and the bracket
// 1 + x, whose Laplacian comes from products of small matrices and the inner products G of the gradients of the moved coordinates.
// REAL (float or double) is the type of the pair functions and of all products of derivatives; determinants are always in double precision.
#pragma once
#include "wave.hpp"
typedef REAL R;
typedef R Q __attribute__((vector_size(64), aligned(sizeof(R))));
const int QL = 64 / sizeof(R);
typedef vector<R, Al<R>> Rs;
typedef vector<double, Al<double>> Ds;

static inline Q ld(const R *p) { return *(const Q *)p; }
static inline void st(R *p, Q v) { *(Q *)p = v; }
// O (m x nc) = A (m x k) B (k x nc); nc a multiple of QL. With T the first factor is stored as its transpose (k x m)
template <int RR, int CC, bool T> static inline void kern(int k, const R *A, int lda, const R *B, int ldb, R *O, int ldo) {
  Q a[RR][CC];
  for (int r = 0; r < RR; r++)
    for (int c = 0; c < CC; c++) a[r][c] = Q{};
  for (int q = 0; q < k; q++) {
    Q b[CC];
    for (int c = 0; c < CC; c++) b[c] = ld(B + q * ldb + c * QL);
    for (int r = 0; r < RR; r++) {
      R s = T ? A[q * lda + r] : A[r * lda + q];
      for (int c = 0; c < CC; c++) a[r][c] += s * b[c];
    }
  }
  for (int r = 0; r < RR; r++)
    for (int c = 0; c < CC; c++) st(O + r * ldo + c * QL, a[r][c]);
}
template <int CC, bool T> static void cols(int m, int k, const R *A, int lda, const R *B, int ldb, R *O, int ldo) {
  int i = 0;
  const int up = T ? 1 : lda;
  for (; i + 6 <= m; i += 6) kern<6, CC, T>(k, A + i * up, lda, B, ldb, O + i * ldo, ldo);
  if (m - i >= 4) kern<4, CC, T>(k, A + i * up, lda, B, ldb, O + i * ldo, ldo), i += 4;
  if (m - i >= 2) kern<2, CC, T>(k, A + i * up, lda, B, ldb, O + i * ldo, ldo), i += 2;
  if (m - i >= 1) kern<1, CC, T>(k, A + i * up, lda, B, ldb, O + i * ldo, ldo);
}
template <bool T = false> static void gemm(int m, int k, const R *A, int lda, const R *B, int ldb, R *O, int ldo, int nc) {
  int c = 0;
  for (; c + 4 * QL <= nc; c += 4 * QL) cols<4, T>(m, k, A, lda, B + c, ldb, O + c, ldo);
  if (nc - c >= 2 * QL) cols<2, T>(m, k, A, lda, B + c, ldb, O + c, ldo), c += 2 * QL;
  if (nc - c >= QL) cols<1, T>(m, k, A, lda, B + c, ldb, O + c, ldo);
}
static inline R hsum(Q s) {
  R r = 0;
  for (int i = 0; i < QL; i++) r += s[i];
  return r;
}
static inline R dot(int D, const R *a, const R *b) {
  Q s{};
  for (int i = 0; i < D; i += QL) s += ld(a + i) * ld(b + i);
  return hsum(s);
}
static inline void axpy(int D, R a, const R *__restrict x, R *__restrict y) {
  for (int i = 0; i < D; i += QL) st(y + i, ld(y + i) + a * ld(x + i));
}

// value, gradient (rows of length DS, padded with zeros) and Laplacian of scalar functions
struct Tri {
  int DS;
  Rs v, j, l;
  Tri(int m, int DS) : DS(DS), v(m), j(m * DS), l(m) {}
  void zero(int m) { std::fill(v.begin(), v.begin() + m, R(0)), std::fill(j.begin(), j.begin() + m * DS, R(0)), std::fill(l.begin(), l.begin() + m, R(0)); }
};
// o[off..] = M (rows x cols) applied to t[col0..]
static void lin(const R *M, int rows, int cols, const Tri &t, int col0, Tri &o, int off = 0) {
  int D = t.DS;
  gemm(rows, cols, M, cols, &t.j[col0 * D], D, &o.j[off * D], D, D);
  for (int r = 0; r < rows; r++) {
    R v = 0, l = 0;
    for (int c = 0; c < cols; c++) v += M[r * cols + c] * t.v[col0 + c], l += M[r * cols + c] * t.l[col0 + c];
    o.v[off + r] = v, o.l[off + r] = l;
  }
}
// o[oi] += s a[ai] b[bi]
static inline void addmul(R s, const Tri &a, int ai, const Tri &b, int bi, Tri &o, int oi) {
  int D = a.DS;
  const R *__restrict x = &a.j[ai * D], *__restrict y = &b.j[bi * D];
  R *__restrict J = &o.j[oi * D], u = s * a.v[ai], w = s * b.v[bi];
  Q d{};
  for (int i = 0; i < D; i += QL) {
    Q p = ld(x + i), q = ld(y + i);
    st(J + i, ld(J + i) + u * q + w * p), d += p * q;
  }
  o.v[oi] += u * b.v[bi], o.l[oi] += u * b.l[bi] + w * a.l[ai] + 2 * s * hsum(d);
}

// Ewald sum of the pair repulsion, lengths in bohr
struct Ewald {
  double L, alpha, zero, madelung;
  vector<double> g, w;
  double operator()(int n, const double *x) const {
    double e = 0;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < i; j++) {
        double ax = x[2 * i] - x[2 * j], ay = x[2 * i + 1] - x[2 * j + 1];
        ax -= L * std::nearbyint(ax / L), ay -= L * std::nearbyint(ay / L);
        for (int p = -1; p <= 1; p++)
          for (int q = -1; q <= 1; q++) {
            double r2 = (ax + p * L) * (ax + p * L) + (ay + q * L) * (ay + q * L);
            if (alpha * alpha * r2 > 34) continue; // erfc < 2e-16
            double r = std::sqrt(r2);
            e += std::erfc(alpha * r) / r;
          }
      }
    for (size_t k = 0; k < w.size(); k++) {
      double c = 0, s = 0, gx = g[2 * k], gy = g[2 * k + 1];
#pragma omp simd reduction(+ : c, s)
      for (int i = 0; i < n; i++) {
        double f = gx * x[2 * i] + gy * x[2 * i + 1];
        c += std::cos(f), s += std::sin(f);
      }
      e += .5 * w[k] * (c * c + s * s - n);
    }
    return e - zero * n * (n - 1) / 2 + n * madelung / 2;
  }
};

// the numbers of the state in the order the loops want them
struct Weights {
  struct Stage {
    Rs pair, P, Q, Pt, Qt, X1, X2, X3, W, b, uh, cv, ct; // pair: [like or unlike][k][channel]
  };
  vector<Stage> la;
  Rs pw, pwb, sw, swb; // per wave, divided by the number of electrons
  int C, CS;           // channels: sums over pairs of B(r) P(x, y) with P = 1 (scalars, u / 2), x and y (vectors, eta), x^2 - y^2 and 2 x y (tensors)
  Rs part[5];          // for each P which channels it belongs to (1 or 0)
  Weights(const Net &N, const double *p) {
    C = N.As + 1 + 2 * (N.Av + 1) + 2 * N.At, CS = (C + QL - 1) / QL * QL;
    const int size[5] = {N.As + 1, N.Av + 1, N.Av + 1, N.At, N.At};
    for (int g = 0, o = 0; g < 5; o += size[g++]) {
      part[g].assign(CS, R(0));
      for (int a = 0; a < size[g]; a++) part[g][o + a] = 1;
    }
    for (int l = 0; l < N.nl; l++) {
      const Layer &q = N.la[l];
      auto cut = [&](int o, int m) { return Rs(p + o, p + o + m); };
      Stage s;
      for (int c = 0; c < 2; c++)
        for (int k = 0; k < N.K; k++) {
          int ck = c * N.K + k;
          for (int a = 0; a < N.As; a++) s.pair.push_back(p[q.ws + ck * N.As + a]);
          s.pair.push_back(p[q.u + ck] / 2);
          for (int t = 0; t < 2; t++) {
            for (int a = 0; a < N.Av; a++) s.pair.push_back(p[q.wv + ck * N.Av + a]);
            s.pair.push_back(p[q.eta + ck]);
          }
          for (int t = 0; t < 2; t++)
            for (int a = 0; a < N.At; a++) s.pair.push_back(p[q.wt + ck * N.At + a]);
          s.pair.resize((ck + 1) * CS, R(0));
        }
      s.P = cut(q.P, N.Mv * N.Av), s.Q = cut(q.Q, N.Mv * N.Av), s.Pt = cut(q.Pt, N.Mt * N.At), s.Qt = cut(q.Qt, N.Mt * N.At);
      s.X1 = cut(q.X1, N.Mx * N.Av), s.X2 = cut(q.X2, N.Mx * N.Av), s.X3 = cut(q.X3, N.Mx * N.At);
      s.W = cut(q.W, N.H * q.nin), s.b = cut(q.b, N.H), s.uh = cut(q.uh, N.H), s.cv = cut(q.cv, N.Av * N.H), s.ct = cut(q.ct, N.Av * N.At);
      la.push_back(s);
    }
    for (int g : N.gi) pw.push_back(p[N.pw + g] / N.n), pwb.push_back(p[N.pwb + g] / N.n), sw.push_back(N.spin ? p[N.sw + g] / N.n : 0), swb.push_back(N.spin ? p[N.swb + g] / N.n : 0);
  }
};

struct Local {
  const Net &N;
  const Weights &H_;
  const Ewald &ew;
  const double *p;
  int n, D, DS, C, CS, K;
  vector<double> X, LX;
  Rs J, G, a0, a1, a2, dx, dy, B, gU, LXf, nJ, w0, w1, w2, knots;
  vector<Tri> hp, hn;
  Tri f, A, Bq, Cq, Dq, z, y, g, t1, t2, xi, m1, m2;
  Ds Z[2], W[2], X2[2], X3[2], X4[2], F2[2], H2[2]; // per spin: inverse and rows of derivatives times it
  vector<double> F, H;                              // first and second derivatives of the determinants over the moved coordinates
  Local(const Net &N, const Weights &H_, const Ewald &ew, const double *p)
      : N(N), H_(H_), ew(ew), p(p), n(N.n), D(2 * n), DS((D + QL - 1) / QL * QL), C(H_.C), CS(H_.CS), K(N.K), X(D), LX(D), J(D * DS), G(D * DS), a0(n * n * CS), a1(n * n * CS),
        a2(n * n * CS), dx(n * n), dy(n * n), B(D * CS), gU(DS), LXf(DS), nJ(D * DS), w0(K + QL), w1(K + QL), w2(K + QL), knots(K + QL), hp(n, Tri(N.H, DS)), hn(n, Tri(N.H, DS)), f(CS, DS), A(16, DS), Bq(16, DS), Cq(16, DS), Dq(16, DS),
        z(N.As + N.Mv + N.Mt + N.Mx + N.H, DS), y(N.H, DS), g(N.Av, DS), t1(N.Av, DS), t2(N.Av, DS), xi(2, DS), m1(16, DS), m2(16, DS), F(D), H(3 * n) {
    for (int k = 0; k < K; k++) knots[k] = R(.7) * k;
  }

  void gram() {
    for (int i = 0; i < D; i++)
      for (int j = 0; j <= i; j++) G[i * DS + j] = G[j * DS + i] = dot(DS, &J[i * DS], &J[j * DS]);
  }

  double U, lU, logpsi, sign, energy, kinetic_l, kinetic_g;

  void stages(const double *x) {
    const int As = N.As, Av = N.Av, At = N.At, Hn = N.H, nu = N.nup, m = N.gi.size();
    const double L = N.L;
    const R Lc = L / 2, rs = N.rs, Fc[2] = {R(2.4 / std::sqrt(N.rs)), R(1.5 / std::sqrt(N.rs))}, ga[2] = {rs / 3, rs};
    U = lU = 0;
    for (int i = 0; i < D; i++) X[i] = x[i] / N.rs;
    std::fill(gU.begin(), gU.end(), R(0)), std::fill(LX.begin(), LX.end(), 0.), std::fill(J.begin(), J.end(), R(0));
    for (int i = 0; i < D; i++) J[i * DS + i] = 1;
    vector<R> co(n * m), si(n * m);
    vector<double> rc(2 * m), rd(2 * m); // sums over all electrons, then over up minus down
    for (int l = 0; l < N.nl; l++) {
      const Weights::Stage &q = H_.la[l];
      const int nin = N.la[l].nin;
      for (int i = 0; i < n; i++) // pair functions
        for (int j = 0; j < i; j++) {
          double bx = X[2 * i] - X[2 * j], by = X[2 * i + 1] - X[2 * j + 1];
          bx -= L * std::nearbyint(bx / L), by -= L * std::nearbyint(by / L);
          R ax = bx, ay = by;
          dx[i * n + j] = ax, dy[i * n + j] = ay, dx[j * n + i] = -ax, dy[j * n + i] = -ay;
          R r2 = ax * ax + ay * ay, r = std::sqrt(r2);
          int c = (i < nu) != (j < nu);
          R *b0 = &a0[(i * n + j) * CS], *b1 = &a1[(i * n + j) * CS], *b2 = &a2[(i * n + j) * CS];
          std::fill(b0, b0 + CS, R(0)), std::fill(b1, b1 + CS, R(0)), std::fill(b2, b2 + CS, R(0));
          R s = 1 - r2 / (Lc * Lc);
          if (s > 0) {
            R c0 = s * s * s, c1 = -6 * r / (Lc * Lc) * s * s, c2 = -6 / (Lc * Lc) * s * s + 24 * r2 / (Lc * Lc * Lc * Lc) * s, ir = 1 / r, ir2 = 1 / r2;
            const R *Wk = q.pair.data() + c * K * CS, iw = R(1 / .36), c12 = 2 * c1;
            for (int k = 0; k < K; k += QL) { // Gaussians around 0.7 k, mirrored at zero, times the cutoff: value, (d/dr) / r, and that once more
              Q ck = ld(&knots[k]), u = r - ck, v = r + ck, a = Exp(R(-.5) * iw * u * u), b = Exp(R(-.5) * iw * v * v);
              Q g0 = a + b, g1 = (-u * a - v * b) * iw, g2 = ((u * u * iw - 1) * a + (v * v * iw - 1) * b) * iw, h1 = (g1 * c0 + g0 * c1) * ir, h2 = g2 * c0 + g1 * c12 + g0 * c2;
              st(&w0[k], g0 * c0), st(&w1[k], h1), st(&w2[k], (h2 - h1) * ir2);
            }
            for (int k = 0; k < K; k++) {
              const R *wk = Wk + k * CS;
              axpy(CS, w0[k], wk, b0), axpy(CS, w1[k], wk, b1), axpy(CS, w2[k], wk, b2);
            }
            if (l == 0) {
              R e = -ga[c] * Fc[c] * std::exp(-r / Fc[c]), e1 = -e / Fc[c], e2 = e / (Fc[c] * Fc[c]);
              R q0 = e * c0 * R(.5), q1 = (e1 * c0 + e * c1) * ir * R(.5), q2 = (e2 * c0 + 2 * e1 * c1 + e * c2) * R(.5);
              b0[As] += q0, b1[As] += q1, b2[As] += (q2 - q1) * ir2;
            }
          }
          std::copy(b0, b0 + CS, &a0[(j * n + i) * CS]), std::copy(b1, b1 + CS, &a1[(j * n + i) * CS]), std::copy(b2, b2 + CS, &a2[(j * n + i) * CS]);
        }
      if (l) gram();
      nJ = J;
      for (int k = 0; k < D; k++) LXf[k] = LX[k];
      vector<double> nX(X), nL(LX);
      if (l == 0) // plane waves act on the bare coordinates
        for (int k = 0; k < m; k++) {
          double Gx = N.Gd[2 * k], Gy = N.Gd[2 * k + 1], g2 = Gx * Gx + Gy * Gy, a = 0, b = 0, c = 0, d = 0;
          for (int i = 0; i < n; i++) {
            double f = X[2 * i] * Gx + X[2 * i + 1] * Gy, u = std::cos(f), v = std::sin(f);
            a += u, b += v, c += i < nu ? u : -u, d += i < nu ? v : -v, co[i * m + k] = u, si[i * m + k] = v;
          }
          rc[k] = a, rd[k] = b, rc[m + k] = c, rd[m + k] = d;
          for (int s = 0; s < (N.spin ? 2 : 1); s++) {
            double w = s ? H_.sw[k] : H_.pw[k], c = rc[s * m + k], d = rd[s * m + k], s2 = c * c + d * d;
            U += w * s2, lU += w * g2 * (2 * n - 2 * s2);
            for (int i = 0; i < n; i++) {
              R a = (s && i >= nu ? -2 : 2) * (co[i * m + k] * d - si[i * m + k] * c) * w;
              gU[2 * i] += a * R(Gx), gU[2 * i + 1] += a * R(Gy);
            }
          }
        }
      const int sv = As + 1, nv = Av + 1, vy = sv + nv, tx = vy + nv, ty = tx + At;
      for (int i = 0; i < n; i++) {
        Tri &F = f;
        // sums over the neighbours of B(r) P(x, y), all channels at once. b0 = B, b1 = B'/r, b2 = b1'/r; gradient b1 x_a P + b0 dP/dx_a, and so on
        const int HV = CS / QL;
        Q fv[8] = {}, fl[8] = {}, ex[8] = {}, ey[8] = {};
        for (int j = 0; j < n; j++) {
          if (j == i) continue;
          const R *b0 = &a0[(i * n + j) * CS], *b1 = &a1[(i * n + j) * CS], *b2 = &a2[(i * n + j) * CS];
          R x_ = dx[i * n + j], y_ = dy[i * n + j], pxx = 2, pyy = 2, pxy = 0; // p: inner products of the gradients of the two components
          if (l) {
            const R *Gm = G.data();
            int a = 2 * i, b = 2 * j;
            pxx = Gm[a * DS + a] + Gm[b * DS + b] - 2 * Gm[a * DS + b], pyy = Gm[(a + 1) * DS + a + 1] + Gm[(b + 1) * DS + b + 1] - 2 * Gm[(a + 1) * DS + b + 1];
            pxy = 2 * (Gm[a * DS + a + 1] + Gm[b * DS + b + 1] - Gm[a * DS + b + 1] - Gm[(a + 1) * DS + b]);
          }
          const R q1 = x_ * x_ - y_ * y_, q2 = 2 * x_ * y_, s1 = pxx + pyy, s2 = x_ * x_ * pxx + y_ * y_ * pyy + x_ * y_ * pxy, t1 = 2 * x_ * pxx + y_ * pxy, t2 = 2 * y_ * pyy + x_ * pxy, u1 = 2 * (pxx - pyy), u2 = 2 * pxy;
          R *ox = &B[2 * j * CS], *oy = ox + CS;
          for (int h = 0; h < HV; h++) {
            const int o = h * QL;
            Q one = ld(&H_.part[0][o]), kx = ld(&H_.part[1][o]), ky = ld(&H_.part[2][o]), kt = ld(&H_.part[3][o]), ku = ld(&H_.part[4][o]);
            Q P = one + x_ * kx + y_ * ky + q1 * kt + q2 * ku, Px = kx + 2 * x_ * kt + 2 * y_ * ku, Py = ky - 2 * y_ * kt + 2 * x_ * ku;
            Q e0 = ld(b0 + o), e1 = ld(b1 + o), e2 = ld(b2 + o), ep = e1 * P, gx = x_ * ep + e0 * Px, gy = y_ * ep + e0 * Py;
            fv[h] += e0 * P, fl[h] += s1 * ep + s2 * (e2 * P) + e1 * (t1 * Px + t2 * Py) + e0 * (u1 * kt + u2 * ku);
            st(ox + o, -gx), st(oy + o, -gy), ex[h] += gx, ey[h] += gy;
          }
        }
        for (int h = 0; h < HV; h++) st(&F.v[h * QL], fv[h]), st(&B[2 * i * CS + h * QL], ex[h]), st(&B[(2 * i + 1) * CS + h * QL], ey[h]);
        if (l == 0) {
          std::fill(F.j.begin(), F.j.end(), R(0));
          for (int k = 0; k < D; k++)
            for (int c = 0; c < C; c++) F.j[c * DS + k] = B[k * CS + c];
        } else {
          gemm<true>(C, D, B.data(), CS, J.data(), DS, F.j.data(), DS, DS);
          for (int k = 0; k < D; k++)
            for (int h = 0; h < HV; h++) fl[h] += LXf[k] * ld(&B[k * CS + h * QL]);
        }
        for (int h = 0; h < HV; h++) st(&F.l[h * QL], fl[h]);
        U += F.v[As], lU += F.l[As];
        axpy(DS, 1, &F.j[As * DS], gU.data());
        z.zero(nin); // features
        std::copy(F.v.begin(), F.v.begin() + As, z.v.begin()), std::copy(F.l.begin(), F.l.begin() + As, z.l.begin()), std::copy(F.j.begin(), F.j.begin() + As * DS, z.j.begin());
        int o = As;
        lin(q.P.data(), N.Mv, Av, F, sv, A), lin(q.Q.data(), N.Mv, Av, F, sv, Bq), lin(q.P.data(), N.Mv, Av, F, vy, Cq), lin(q.Q.data(), N.Mv, Av, F, vy, Dq);
        for (int a = 0; a < N.Mv; a++) addmul(1, A, a, Bq, a, z, o + a), addmul(1, Cq, a, Dq, a, z, o + a);
        o += N.Mv;
        lin(q.Pt.data(), N.Mt, At, F, tx, A), lin(q.Qt.data(), N.Mt, At, F, tx, Bq), lin(q.Pt.data(), N.Mt, At, F, ty, Cq), lin(q.Qt.data(), N.Mt, At, F, ty, Dq);
        for (int a = 0; a < N.Mt; a++) addmul(1, A, a, Bq, a, z, o + a), addmul(1, Cq, a, Dq, a, z, o + a);
        o += N.Mt;
        lin(q.X1.data(), N.Mx, Av, F, sv, A), lin(q.X1.data(), N.Mx, Av, F, vy, Bq), lin(q.X2.data(), N.Mx, Av, F, sv, Cq), lin(q.X2.data(), N.Mx, Av, F, vy, Dq);
        m1.zero(N.Mx), m2.zero(N.Mx);
        for (int a = 0; a < N.Mx; a++) addmul(1, A, a, Cq, a, m1, a), addmul(-1, Bq, a, Dq, a, m1, a), addmul(1, A, a, Dq, a, m2, a), addmul(1, Bq, a, Cq, a, m2, a);
        lin(q.X3.data(), N.Mx, At, F, tx, A), lin(q.X3.data(), N.Mx, At, F, ty, Bq);
        for (int a = 0; a < N.Mx; a++) addmul(1, A, a, m1, a, z, o + a), addmul(1, Bq, a, m2, a, z, o + a);
        o += N.Mx;
        if (l) std::copy(hp[i].v.begin(), hp[i].v.end(), z.v.begin() + o), std::copy(hp[i].l.begin(), hp[i].l.end(), z.l.begin() + o), std::copy(hp[i].j.begin(), hp[i].j.end(), z.j.begin() + o * DS);
        lin(q.W.data(), Hn, nin, z, 0, y);
        Tri &h = hn[i];
        for (int a = 0; a < Hn; a++) {
          R t = std::tanh(y.v[a] + q.b[a]), d = 1 - t * t;
          const R *u = &y.j[a * DS];
          R *b = &h.j[a * DS];
          for (int k = 0; k < DS; k += QL) st(b + k, d * ld(u + k));
          h.v[a] = t, h.l[a] = d * y.l[a] - 2 * t * d * dot(DS, u, u);
          U += q.uh[a] * t, lU += q.uh[a] * h.l[a];
          axpy(DS, q.uh[a], b, gU.data());
        }
        lin(q.cv.data(), Av, Hn, h, 0, g), lin(q.ct.data(), Av, At, F, tx, t1), lin(q.ct.data(), Av, At, F, ty, t2); // displacement
        for (int a = 0; a < 2; a++) {
          int c = a ? vy + Av : sv + Av;
          xi.v[a] = F.v[c], xi.l[a] = F.l[c], std::copy(&F.j[c * DS], &F.j[c * DS] + DS, &xi.j[a * DS]);
        }
        for (int v = 0; v < Av; v++) {
          addmul(1, g, v, F, sv + v, xi, 0), addmul(1, t1, v, F, sv + v, xi, 0), addmul(1, t2, v, F, vy + v, xi, 0);
          addmul(1, g, v, F, vy + v, xi, 1), addmul(-1, t1, v, F, vy + v, xi, 1), addmul(1, t2, v, F, sv + v, xi, 1);
        }
        if (l == 0)
          for (int s = 0; s < (N.spin ? 2 : 1); s++)
            for (int k = 0; k < m; k++) {
              R w = (s ? H_.swb[k] : H_.pwb[k]) * (s && i >= nu ? -1 : 1), c = rc[s * m + k], d = rd[s * m + k];
              R gx = N.Gd[2 * k], gy = N.Gd[2 * k + 1], g2 = gx * gx + gy * gy, bx = gx * w, by = gy * w, ci = co[i * m + k], sn = si[i * m + k], u = sn * c - ci * d, t = ci * c + sn * d;
              xi.v[0] += u * bx, xi.v[1] += u * by, xi.l[0] -= 2 * u * bx * g2, xi.l[1] -= 2 * u * by * g2;
              for (int j = 0; j < n; j++) {
                R cc = -(ci * co[j * m + k] + sn * si[j * m + k]) * (s && j >= nu ? -1 : 1) + (j == i ? t : 0);
                xi.j[2 * j] += cc * bx * gx, xi.j[2 * j + 1] += cc * bx * gy, xi.j[DS + 2 * j] += cc * by * gx, xi.j[DS + 2 * j + 1] += cc * by * gy;
              }
            }
        // smooth cap on the move
        R c2 = .81, t = (xi.v[0] * xi.v[0] + xi.v[1] * xi.v[1]) / c2, qq = 1 + t * t, f_ = std::pow(qq, R(-.25)), f1 = R(-.5) * t * std::pow(qq, R(-1.25));
        R f2 = R(-.5) * std::pow(qq, R(-1.25)) + R(1.25) * t * t * std::pow(qq, R(-2.25)), xa = xi.v[0], xb = xi.v[1];
        const R *ja = &xi.j[0], *jb = &xi.j[DS];
        R *ox = &nJ[2 * i * DS], *oy = ox + DS;
        Q jj{}, d2{}, da{}, db{};
        for (int k = 0; k < DS; k += QL) {
          Q a = ld(ja + k), b = ld(jb + k), dt = (2 / c2) * (xa * a + xb * b), df = f1 * dt;
          jj += a * a + b * b, d2 += dt * dt, da += a * df, db += b * df;
          st(ox + k, ld(ox + k) + f_ * a + xa * df), st(oy + k, ld(oy + k) + f_ * b + xb * df);
        }
        R lt = 2 * (xa * xi.l[0] + xb * xi.l[1] + hsum(jj)) / c2, lf = f1 * lt + f2 * hsum(d2);
        nX[2 * i] += xa * f_, nX[2 * i + 1] += xb * f_;
        nL[2 * i] += xi.l[0] * f_ + xa * lf + 2 * hsum(da), nL[2 * i + 1] += xi.l[1] * f_ + xb * lf + 2 * hsum(db);
      }
      X.swap(nX), J.swap(nJ), LX.swap(nL), std::swap(hp, hn);
    }
    if (!N.Gs.empty()) follow(x);
    gram();
  }

  // a crystal that moves with the electrons (wave.hpp): its shift, with gradient and Laplacian, is taken off the moved coordinates
  void follow(const double *x) {
    for (int k = 0; k < 2; k++) {
      const double *g = &N.Gs[2 * k], *q = &N.Ps[2 * k], g2 = g[0] * g[0] + g[1] * g[1];
      vector<double> co(n), si(n);
      double c = 0, s = 0, c2 = 0, s2 = 0;
      for (int i = 0; i < n; i++) {
        double a = (g[0] * x[2 * i] + g[1] * x[2 * i + 1]) / N.rs, z = i < N.nup ? 1 : N.zs[k];
        co[i] = z * std::cos(a), si[i] = z * std::sin(a), c += co[i], s += si[i], c2 += z * z * std::cos(2 * a), s2 += z * z * std::sin(2 * a);
      }
      double r2 = c * c + s * s, t = std::atan2(s, c), lap = g2 * (s2 * (c * c - s * s) - c2 * 2 * c * s) / (r2 * r2); // of the phase t
      for (int i = 0; i < n; i++)
        for (int d = 0; d < 2; d++) {
          int a = 2 * i + d;
          X[a] -= t * q[d], LX[a] -= lap * q[d];
          for (int j = 0; j < n; j++) {
            R w = (c * co[j] + s * si[j]) / r2 * q[d];
            J[a * DS + 2 * j] -= w * g[0], J[a * DS + 2 * j + 1] -= w * g[1];
          }
        }
    }
  }
#include "bracket.hpp"

  void run(const double *x) {
    stages(x), determinants(x);
    energy = kinetic_l + kinetic_g + ew(n, x);
  }
};
