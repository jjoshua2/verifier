// SPDX-License-Identifier: Apache-2.0
// CPU kernels for one state form: 3D electron gas, any spin polarization, fcc cell, Gamma point. Prepared by an AI system.
// From research/heg3d-fcc/claude-q15/sjb.cpp of jjoshua2/open-problems, 034411e89a73d0ed528ffcc14993ece79ec0237e. Used by capped3d.py.
// log|psi| = sum_{i<j} u_s(r) + sum_shell (pc |rho_G|^2 + ps |sigma_G|^2) + sum_i cap tanh(sum_cd T_cd V_ic.V_id / cap) + log|det_up(y)| +
// log|det_dn(y)| y_i = r_i + sum_j eta_s(r_ij) d_ij,  V_ic = sum_j g_c(r_ij) d_ij, s = same/opposite spin. Radial functions are (x-1)^3 x^k, x = r/Lc
// < 1.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>
typedef int64_t I;
typedef std::vector<double> V;
#define BL(n) scipy_##n##_64_
extern "C" {
void BL(dgemm)(const char *, const char *, const I *, const I *, const I *, const double *, const double *, const I *, const double *, const I *,
               const double *, double *, const I *);
void BL(dsyrk)(const char *, const char *, const I *, const I *, const double *, const double *, const I *, const double *, double *, const I *);
void BL(dgetrf)(const I *, const I *, double *, const I *, I *, I *);
void BL(dgetri)(const I *, double *, const I *, const I *, double *, const I *, I *);
void scipy_openblas_set_num_threads64_(int);
}
static const int KU = 9, KE = 8, NB = 4, NC = 8;
struct Sys {
  int n, m, ms[2], off[2], S, nG, nks[2], type;
  double A[9], Ai[9], ac, Lc, cu[2][KU], ce[2][KE], pc[32], ps[32], T[NC][NC];
  double cap = 2;
  bool tri;
  std::vector<double> G, k[2];
  std::vector<int> sh;
  double kap, vc;
  int mm;
  std::vector<int> ex, ey, ez0, ez1;
  V ew;
};
static Sys S;

// cell rows A (bohr); type 0 simple cubic side ac, 1 fcc with cubic side ac
static inline void wrap3(double *r) {
  double f[3];
  for (int a = 0; a < 3; a++) {
    f[a] = r[0] * S.Ai[a] + r[1] * S.Ai[3 + a] + r[2] * S.Ai[6 + a];
    f[a] = std::floor(f[a]);
  }
  for (int a = 0; a < 3; a++) r[a] -= f[0] * S.A[a] + f[1] * S.A[3 + a] + f[2] * S.A[6 + a];
}
extern "C" void setup(int nu, int nd, const double *A, const double *Ai, int type, double ac, double Lc, int ns, int nG, const double *G,
                      const int *sh, int nku, const double *ku, int nkd, const double *kd, double kap) {
  scipy_openblas_set_num_threads64_(1);
  int n = nu + nd;
  S.n = n;
  S.m = nu;
  S.ms[0] = nu;
  S.ms[1] = nd;
  S.off[0] = 0;
  S.off[1] = nu;
  memcpy(S.A, A, 72);
  memcpy(S.Ai, Ai, 72);
  S.type = type;
  S.ac = ac;
  S.Lc = Lc;
  S.S = ns;
  S.nG = nG;
  S.nks[0] = nku;
  S.nks[1] = nkd;
  S.G.assign(G, G + 3 * nG);
  S.sh.assign(sh, sh + nG);
  S.k[0].assign(ku, ku + 3 * nku);
  S.k[1].assign(kd, kd + 3 * nkd);
  S.kap = kap;
  double om = std::fabs(A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]));
  double cut = 4 * kap * kap * 29., tot = 0;
  S.ex.clear();
  S.ey.clear();
  S.ez0.clear();
  S.ez1.clear();
  S.ew.clear();
  int mm = 0;
  double B[9];
  for (int a = 0; a < 3; a++)
    for (int c = 0; c < 3; c++) B[3 * a + c] = 2 * M_PI * Ai[3 * c + a]; // rows b_a = 2 pi (A^-1)^T
  for (int a = 0; a < 3; a++) {
    double l = std::sqrt(A[3 * a] * A[3 * a] + A[3 * a + 1] * A[3 * a + 1] + A[3 * a + 2] * A[3 * a + 2]);
    mm = std::max(mm, (int)(std::sqrt(cut) * l / (2 * M_PI)) + 1);
  }
  auto g2 = [&](int a, int b, int z) {
    double q = 0;
    for (int c = 0; c < 3; c++) {
      double v = a * B[c] + b * B[3 + c] + z * B[6 + c];
      q += v * v;
    }
    return q;
  };
  int used = 0;
  for (int a = 0; a <= mm; a++)
    for (int b = -mm; b <= mm; b++) {
      int z0 = 1e6, z1 = -1e6;
      for (int z = -mm; z <= mm; z++) {
        if (!(a > 0 || (a == 0 && b > 0) || (a == 0 && b == 0 && z > 0))) continue;
        if (g2(a, b, z) > cut) continue;
        z0 = std::min(z0, z);
        z1 = std::max(z1, z);
      }
      if (z1 < z0) continue;
      S.ex.push_back(a);
      S.ey.push_back(b);
      S.ez0.push_back(z0);
      S.ez1.push_back(z1);
      for (int z = z0; z <= z1; z++) {
        double q = g2(a, b, z), w = 2 * (4 * M_PI / om) * std::exp(-q / (4 * kap * kap)) / q;
        S.ew.push_back(w);
        tot += w;
        used = std::max(used, std::max(std::abs(b), std::max(a, std::abs(z))));
      }
    }
  S.mm = used;
  double bg = M_PI / (kap * kap * om);
  double xi = tot - 2 * kap / std::sqrt(M_PI) - bg;
  for (int a = -3; a <= 3; a++)
    for (int b = -3; b <= 3; b++)
      for (int z = -3; z <= 3; z++) {
        double r = 0;
        for (int c = 0; c < 3; c++) {
          double v = a * A[c] + b * A[3 + c] + z * A[6 + c];
          r += v * v;
        }
        r = std::sqrt(r);
        if (r > 0) xi += std::erfc(kap * r) / r;
      }
  S.vc = -.5 * n * (n - 1) * bg + .5 * n * xi - .5 * n * tot;
}
extern "C" void setcap(double c) { S.cap = c; }
extern "C" void setpar(const double *cu, const double *ce, const double *pc, const double *ps, const double *T) {
  memcpy(S.cu, cu, sizeof S.cu);
  memcpy(S.ce, ce, sizeof S.ce);
  memcpy(S.pc, pc, 8 * S.S);
  memcpy(S.ps, ps, 8 * S.S);
  memcpy(S.T, T, sizeof S.T);
  S.tri = false;
  for (int i = 0; i < 64; i++)
    if (T[i] != 0) S.tri = true;
}

struct W {
  int n;
  V w3, f1, f2, U, dx, dy, dz, x, X[3], Y[3], Gd[3], Vc, Wc, ph[2], D[2][3], inv[2], J, K, B[3], work, co, si;
  std::vector<I> pv;
  W() {
    n = S.n;
    int m = std::max(S.ms[0], S.ms[1]);
    for (V *p : {&dx, &dy, &dz, &x}) p->resize(n * n);
    for (auto &v : X) v.resize(n);
    for (auto &v : Y) v.resize(n);
    for (auto &v : Gd) v.resize(n);
    Vc.resize(NC * 3 * n);
    Wc.resize(NC * 3 * n);
    U.resize(NC * 3 * n);
    w3.resize(n);
    f1.resize(n);
    f2.resize(n);
    for (int s = 0; s < 2; s++) {
      ph[s].resize(m * m);
      inv[s].resize(m * m);
      for (auto &v : D[s]) v.resize(m * m);
    }
    for (auto &v : B) v.resize(m * m);
    work.resize(64 * m);
    pv.resize(m);
    co.resize(n);
    si.resize(n);
  }
};
static inline void hor(const double *c, int K, double x, double &f, double &f1) {
  double v = 0, d = 0;
  for (int k = K - 1; k >= 0; k--) {
    d = d * x + v;
    v = v * x + c[k];
  }
  double q = x - 1, q2 = q * q;
  f = q2 * q * v;
  f1 = q2 * (3 * v + q * d);
}
static inline void hor2(const double *c, int K, double x, double &f, double &f1, double &f2) {
  double v = 0, d = 0, s = 0;
  for (int k = K - 1; k >= 0; k--) {
    s = s * x + 2 * d;
    d = d * x + v;
    v = v * x + c[k];
  }
  double q = x - 1, q2 = q * q;
  f = q2 * q * v;
  f1 = q2 * (3 * v + q * d);
  f2 = q * (6 * v + 6 * q * d + q2 * s);
}

// log|psi| and gradient; leaves y, inverses, G, V in w. det=false skips nothing (kept simple)
static double core(const double *R, double *g, W &w, bool gr = true) {
  const int n = S.n, m = S.m;
  const double L = S.ac, iL = 1 / L, Lc = S.Lc, iLc = 1 / Lc, hf = .5 * L;
  const bool fcc = S.type == 1;
  double lg = 0;
  double *X = w.X[0].data(), *Y = w.X[1].data(), *Z = w.X[2].data();
  for (int i = 0; i < n; i++) {
    X[i] = R[3 * i];
    Y[i] = R[3 * i + 1];
    Z[i] = R[3 * i + 2];
  }
  memset(g, 0, 24 * n);
  double u2 = 0;
  const bool tri = S.tri;
  if (tri) memset(w.Vc.data(), 0, 8 * w.Vc.size());
  for (int i = 0; i < n; i++) {
    double *dx = &w.dx[(size_t)i * n], *dy = &w.dy[(size_t)i * n], *dz = &w.dz[(size_t)i * n], *xx = &w.x[(size_t)i * n];
    const double xi = X[i], yi = Y[i], zi = Z[i];
    if (fcc)
#pragma omp simd
      for (int j = 0; j < n; j++) {
        double a = xi - X[j], b = yi - Y[j], c = zi - Z[j];
        a -= L * std::nearbyint(a * iL);
        b -= L * std::nearbyint(b * iL);
        c -= L * std::nearbyint(c * iL);
        double u = std::fabs(a), v = std::fabs(b), w_ = std::fabs(c), mn = std::min(u, std::min(v, w_));
        double on = (u + v + w_ - mn > hf) ? hf : 0.;
        a -= std::copysign(u > mn ? on : 0., a);
        b -= std::copysign(v > mn ? on : 0., b);
        c -= std::copysign(w_ > mn ? on : 0., c);
        dx[j] = a;
        dy[j] = b;
        dz[j] = c;
        xx[j] = std::sqrt(a * a + b * b + c * c) * iLc;
      }
    else
      for (int j = 0; j < n; j++) {
        double a = xi - X[j], b = yi - Y[j], c = zi - Z[j];
        a -= L * std::nearbyint(a * iL);
        b -= L * std::nearbyint(b * iL);
        c -= L * std::nearbyint(c * iL);
        dx[j] = a;
        dy[j] = b;
        dz[j] = c;
        xx[j] = std::sqrt(a * a + b * b + c * c) * iLc;
      }
    xx[i] = 2;
    double gx = 0, gy = 0, gz = 0, bx = 0, by = 0, bz = 0;
    for (int s = 0; s < 2; s++) {
      int t_ = (i < m) == (s == 0) ? 0 : 1, j0 = t_ ? m : 0, mc = S.ms[t_];
      const double *cu = S.cu[s], *ce = S.ce[s];
#pragma omp simd reduction(+ : u2, gx, gy, gz, bx, by, bz)
      for (int j = j0; j < j0 + mc; j++) {
        double x = xx[j], on = x < 1 ? 1. : 0., xq = x < 1 ? x : 1., u, u1, e, e1;
        hor(cu, KU, xq, u, u1);
        hor(ce, KE, xq, e, e1);
        u2 += u;
        double q = on * u1 / (xq * Lc * Lc);
        gx += q * dx[j];
        gy += q * dy[j];
        gz += q * dz[j];
        bx += e * dx[j];
        by += e * dy[j];
        bz += e * dz[j];
      }
      if (tri) {
        double a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0, a2 = 0, b2 = 0, c2 = 0, a3 = 0, b3 = 0, c3 = 0;
#pragma omp simd reduction(+ : a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3)
        for (int j = j0; j < j0 + mc; j++) {
          double x = xx[j], q = x < 1 ? x - 1 : 0., f0 = q * q * q, f1 = f0 * x, f2 = f1 * x, f3 = f2 * x, X_ = dx[j], Y_ = dy[j], Z_ = dz[j];
          a0 += f0 * X_;
          b0 += f0 * Y_;
          c0 += f0 * Z_;
          a1 += f1 * X_;
          b1 += f1 * Y_;
          c1 += f1 * Z_;
          a2 += f2 * X_;
          b2 += f2 * Y_;
          c2 += f2 * Z_;
          a3 += f3 * X_;
          b3 += f3 * Y_;
          c3 += f3 * Z_;
        }
        double *v = &w.Vc[NB * s * 3 * n];
        v[0 * n + i] = a0;
        v[1 * n + i] = b0;
        v[2 * n + i] = c0;
        v[3 * n + i] = a1;
        v[4 * n + i] = b1;
        v[5 * n + i] = c1;
        v[6 * n + i] = a2;
        v[7 * n + i] = b2;
        v[8 * n + i] = c2;
        v[9 * n + i] = a3;
        v[10 * n + i] = b3;
        v[11 * n + i] = c3;
      }
    }
    g[3 * i] = gx;
    g[3 * i + 1] = gy;
    g[3 * i + 2] = gz;
    w.Y[0][i] = X[i] + bx;
    w.Y[1][i] = Y[i] + by;
    w.Y[2][i] = Z[i] + bz;
  }
  lg += .5 * u2;
  // plane waves
  for (int k = 0; k < S.nG; k++) {
    double kx = S.G[3 * k], ky = S.G[3 * k + 1], kz = S.G[3 * k + 2], pc = S.pc[S.sh[k]], ps = S.ps[S.sh[k]];
    if (pc == 0 && ps == 0) continue;
    double *c = w.co.data(), *s = w.si.data();
    double C[2] = {0, 0}, Q[2] = {0, 0};
#pragma omp simd
    for (int i = 0; i < n; i++) {
      double p = kx * X[i] + ky * Y[i] + kz * Z[i];
      c[i] = std::cos(p);
      s[i] = std::sin(p);
    }
    for (int i = 0; i < n; i++) {
      C[i >= m] += c[i];
      Q[i >= m] += s[i];
    }
    double Ct = C[0] + C[1], Qt = Q[0] + Q[1], Cs = C[0] - C[1], Qs = Q[0] - Q[1];
    lg += pc * (Ct * Ct + Qt * Qt - n) + ps * (Cs * Cs + Qs * Qs - n);
    for (int i = 0; i < n; i++) {
      double z = i < m ? 1 : -1, f = 2 * pc * (-Ct * s[i] + Qt * c[i]) + 2 * ps * z * (-Cs * s[i] + Qs * c[i]);
      g[3 * i] += f * kx;
      g[3 * i + 1] += f * ky;
      g[3 * i + 2] += f * kz;
    }
  }
  // determinants: ph[a + m*i]
  for (int s = 0; s < 2; s++) {
    const int m = S.ms[s], of = S.off[s];
    if (!m) continue;
    I M = m, info, lw = 64 * m;
    double *P = w.ph[s].data();
    const int nk = S.nks[s];
    for (int i = 0; i < m; i++) {
      double *p = P + (size_t)m * i, *d0 = &w.D[s][0][(size_t)m * i], *d1 = &w.D[s][1][(size_t)m * i], *d2 = &w.D[s][2][(size_t)m * i];
      double yx = w.Y[0][of + i], yy = w.Y[1][of + i], yz = w.Y[2][of + i];
      p[0] = 1;
      d0[0] = d1[0] = d2[0] = 0;
      const double *k = S.k[s].data();
#pragma omp simd
      for (int a = 0; a < nk; a++) {
        double f = k[3 * a] * yx + k[3 * a + 1] * yy + k[3 * a + 2] * yz, c = std::cos(f), q = std::sin(f);
        p[1 + a] = c;
        p[1 + nk + a] = q;
        d0[1 + a] = -k[3 * a] * q;
        d1[1 + a] = -k[3 * a + 1] * q;
        d2[1 + a] = -k[3 * a + 2] * q;
        d0[1 + nk + a] = k[3 * a] * c;
        d1[1 + nk + a] = k[3 * a + 1] * c;
        d2[1 + nk + a] = k[3 * a + 2] * c;
      }
    }
    double *A = w.inv[s].data();
    memcpy(A, P, 8 * m * m);
    BL(dgetrf)(&M, &M, A, &M, w.pv.data(), &info);
    for (int i = 0; i < m; i++) lg += std::log(std::fabs(A[i + m * i]));
    if (!gr) continue;
    BL(dgetri)(&M, A, &M, w.pv.data(), w.work.data(), &lw, &info); // inv[i + m*a]
    for (int c = 0; c < 3; c++)
      for (int i = 0; i < m; i++) {
        double q = 0;
        const double *d = &w.D[s][c][(size_t)m * i];
#pragma omp simd reduction(+ : q)
        for (int a = 0; a < m; a++) q += d[a] * A[i + (size_t)m * a];
        w.Gd[c][of + i] = q;
      }
  }
  // three-body value and adjoint
  if (tri) {
    double f = 0;
    std::fill(w.w3.begin(), w.w3.end(), 0.);
    for (int c = 0; c < NC; c++) {
      double *o = &w.U[c * 3 * n];
      memset(o, 0, 24 * n);
      for (int d = 0; d < NC; d++) {
        double t = S.T[c][d];
        if (t == 0) continue;
        const double *v = &w.Vc[d * 3 * n];
        for (int i = 0; i < 3 * n; i++) o[i] += 2 * t * v[i];
      }
      const double *v = &w.Vc[c * 3 * n];
      for (int a = 0; a < 3; a++)
        for (int i = 0; i < n; i++) w.w3[i] += .5 * o[a * n + i] * v[a * n + i];
    }
    for (int i = 0; i < n; i++) {
      double t = std::tanh(w.w3[i] / S.cap);
      f += S.cap * t;
      w.f1[i] = 1 - t * t;
      w.f2[i] = -2 * t * (1 - t * t) / S.cap;
    }
    for (int c = 0; c < 3 * NC; c++) {
      const double *u = &w.U[c * n];
      double *o = &w.Wc[c * n];
      for (int i = 0; i < n; i++) o[i] = u[i] * w.f1[i];
    }
    lg += f;
  }
  if (!gr) return lg;
  // back-propagation through pairs
  const double *Gx = w.Gd[0].data(), *Gy = w.Gd[1].data(), *Gz = w.Gd[2].data();
  for (int i = 0; i < n; i++) {
    const double *dx = &w.dx[(size_t)i * n], *dy = &w.dy[(size_t)i * n], *dz = &w.dz[(size_t)i * n], *xx = &w.x[(size_t)i * n];
    double gx = Gx[i], gy = Gy[i], gz = Gz[i];
    for (int s = 0; s < 2; s++) {
      int t_ = (i < m) == (s == 0) ? 0 : 1, j0 = t_ ? m : 0, mc = S.ms[t_];
      const double *ce = S.ce[s];
      const double ax = Gx[i], ay = Gy[i], az = Gz[i];
#pragma omp simd reduction(+ : gx, gy, gz)
      for (int j = j0; j < j0 + mc; j++) {
        double x = xx[j], on = x < 1 ? 1. : 0., xq = x < 1 ? x : 1., e, e1;
        hor(ce, KE, xq, e, e1);
        double a = ax - Gx[j], b = ay - Gy[j], c = az - Gz[j], q = on * e1 / (xq * Lc * Lc) * (a * dx[j] + b * dy[j] + c * dz[j]);
        gx += e * a + q * dx[j];
        gy += e * b + q * dy[j];
        gz += e * c + q * dz[j];
      }
      if (tri) {
        const double *w0 = &w.Wc[NB * s * 3 * n];
        const double *p00 = w0 + 0 * n, q00 = p00[i];
        const double *p01 = w0 + 1 * n, q01 = p01[i];
        const double *p02 = w0 + 2 * n, q02 = p02[i];
        const double *p10 = w0 + 3 * n, q10 = p10[i];
        const double *p11 = w0 + 4 * n, q11 = p11[i];
        const double *p12 = w0 + 5 * n, q12 = p12[i];
        const double *p20 = w0 + 6 * n, q20 = p20[i];
        const double *p21 = w0 + 7 * n, q21 = p21[i];
        const double *p22 = w0 + 8 * n, q22 = p22[i];
        const double *p30 = w0 + 9 * n, q30 = p30[i];
        const double *p31 = w0 + 10 * n, q31 = p31[i];
        const double *p32 = w0 + 11 * n, q32 = p32[i];
#pragma omp simd reduction(+ : gx, gy, gz)
        for (int j = j0; j < j0 + mc; j++) {
          double x = xx[j], q = x < 1 ? x - 1 : 0., xq = x < 1 ? x : 1., ix = 1 / xq, X_ = dx[j], Y_ = dy[j], Z_ = dz[j], q2 = q * q, z = 0, sx = 0,
                 sy = 0, sz = 0, e, a, b, c, xk = 1;
          a = q00 - p00[j];
          b = q01 - p01[j];
          c = q02 - p02[j];
          e = q2 * q * xk;
          sx += e * a;
          sy += e * b;
          sz += e * c;
          z += q2 * xk * (3 + 0 * q * ix) * (a * X_ + b * Y_ + c * Z_);
          xk *= xq;
          a = q10 - p10[j];
          b = q11 - p11[j];
          c = q12 - p12[j];
          e = q2 * q * xk;
          sx += e * a;
          sy += e * b;
          sz += e * c;
          z += q2 * xk * (3 + 1 * q * ix) * (a * X_ + b * Y_ + c * Z_);
          xk *= xq;
          a = q20 - p20[j];
          b = q21 - p21[j];
          c = q22 - p22[j];
          e = q2 * q * xk;
          sx += e * a;
          sy += e * b;
          sz += e * c;
          z += q2 * xk * (3 + 2 * q * ix) * (a * X_ + b * Y_ + c * Z_);
          xk *= xq;
          a = q30 - p30[j];
          b = q31 - p31[j];
          c = q32 - p32[j];
          e = q2 * q * xk;
          sx += e * a;
          sy += e * b;
          sz += e * c;
          z += q2 * xk * (3 + 3 * q * ix) * (a * X_ + b * Y_ + c * Z_);
          xk *= xq;
          z *= ix / (Lc * Lc);
          gx += sx + z * X_;
          gy += sy + z * Y_;
          gz += sz + z * Z_;
        }
      }
    }
    g[3 * i] += gx;
    g[3 * i + 1] += gy;
    g[3 * i + 2] += gz;
  }
  return lg;
}

static double potential(const double *R, W &w) {
  const int n = S.n, m2 = S.mm;
  double v = S.vc, e = 0;
  for (int i = 0; i < n; i++) {
    const double *xx = &w.x[(size_t)i * n];
    for (int j = 0; j < i; j++) {
      double r = xx[j] * S.Lc;
      e += std::erfc(S.kap * r) / r;
    }
  }
  v += e;
  static thread_local V t[3][2];
  int st = 2 * m2 + 1;
  for (int a = 0; a < 3; a++) {
    for (int q = 0; q < 2; q++) t[a][q].resize(st * n);
    for (int i = 0; i < n; i++) {
      double fr = 2 * M_PI * (R[3 * i] * S.Ai[a] + R[3 * i + 1] * S.Ai[3 + a] + R[3 * i + 2] * S.Ai[6 + a]), cc = std::cos(fr), ss = std::sin(fr),
             p = 1, q = 0;
      for (int k = 0; k <= m2; k++) {
        t[a][0][(m2 + k) * n + i] = t[a][0][(m2 - k) * n + i] = p;
        t[a][1][(m2 + k) * n + i] = q;
        t[a][1][(m2 - k) * n + i] = -q;
        double z = p * cc - q * ss;
        q = p * ss + q * cc;
        p = z;
      }
    }
  }
  V pc(n), ps(n);
  const double *W_ = S.ew.data();
  double rs = 0;
  for (size_t l = 0; l < S.ex.size(); l++) {
    const double *a0 = &t[0][0][(m2 + S.ex[l]) * n], *a1 = &t[0][1][(m2 + S.ex[l]) * n], *b0 = &t[1][0][(m2 + S.ey[l]) * n],
                 *b1 = &t[1][1][(m2 + S.ey[l]) * n];
    double *p = pc.data(), *q = ps.data();
#pragma omp simd
    for (int i = 0; i < n; i++) {
      p[i] = a0[i] * b0[i] - a1[i] * b1[i];
      q[i] = a0[i] * b1[i] + a1[i] * b0[i];
    }
    for (int z = S.ez0[l]; z <= S.ez1[l]; z++) {
      const double *c0 = &t[2][0][(m2 + z) * n], *c1 = &t[2][1][(m2 + z) * n];
      double C = 0, Q = 0;
#pragma omp simd reduction(+ : C, Q)
      for (int i = 0; i < n; i++) {
        C += p[i] * c0[i] - q[i] * c1[i];
        Q += p[i] * c1[i] + q[i] * c0[i];
      }
      rs += *W_++ * (C * C + Q * Q);
    }
  }
  return v + .5 * rs;
}

// out: potential energy, Laplacian of log|psi|, |grad log|psi||^2, log|psi|
static void full(const double *R, double *out, W &w, double *g) {
  const int n = S.n, m = S.m, N3 = 3 * n;
  const double Lc = S.Lc, iL2 = 1 / (Lc * Lc);
  double lg = core(R, g, w);
  out[3] = lg;
  out[0] = potential(R, w);
  double gg = 0;
  for (int i = 0; i < N3; i++) gg += g[i] * g[i];
  out[2] = gg;
  double lap = 0;
  const double *Gx = w.Gd[0].data(), *Gy = w.Gd[1].data(), *Gz = w.Gd[2].data();
  w.J.resize((size_t)N3 * N3);
  double *J = w.J.data(); // J[k-coord + N3*(i-coord)] = d y_i / d r_k
  const bool tri = S.tri;
  for (int i = 0; i < n; i++) {
    const double *dx = &w.dx[(size_t)i * n], *dy = &w.dy[(size_t)i * n], *dz = &w.dz[(size_t)i * n], *xx = &w.x[(size_t)i * n];
    double sm[6] = {1, 0, 0, 1, 0, 1}, ly[3] = {0, 0, 0};
    double *j0p = J + (size_t)N3 * 3 * i, *j1p = j0p + N3, *j2p = j1p + N3;
    double SM[NC][6], LV[NC][3];
    memset(SM, 0, sizeof SM);
    memset(LV, 0, sizeof LV);
    double MM[2][NB][NB];
    memset(MM, 0, sizeof MM);
    double gs[3] = {0, 0, 0}, g2s = 0;
    for (int s = 0; s < 2; s++) {
      int t_ = (i < m) == (s == 0) ? 0 : 1, j0 = t_ ? m : 0, mc = S.ms[t_];
      for (int j = j0; j < j0 + mc; j++) {
        double x = xx[j];
        if (x >= 1) {
          for (int a = 0; a < 3; a++) j0p[3 * j + a] = j1p[3 * j + a] = j2p[3 * j + a] = 0;
          continue;
        }
        double u, u1, u2, e, e1, e2, ix = 1 / x;
        hor2(S.cu[s], KU, x, u, u1, u2);
        hor2(S.ce[s], KE, x, e, e1, e2);
        lap += (u2 + 2 * u1 * ix) * iL2;
        double xp;
        double a = dx[j], b = dy[j], c = dz[j];
        double q = e1 * ix * iL2, M[6] = {e + q * a * a, q * a * b, q * a * c, e + q * b * b, q * b * c, e + q * c * c};
        for (int l = 0; l < 6; l++) sm[l] += M[l];
        j0p[3 * j] = -M[0];
        j0p[3 * j + 1] = j1p[3 * j] = -M[1];
        j0p[3 * j + 2] = j2p[3 * j] = -M[2];
        j1p[3 * j + 1] = -M[3];
        j1p[3 * j + 2] = j2p[3 * j + 1] = -M[4];
        j2p[3 * j + 2] = -M[5];
        double z = 2 * (e2 + 4 * e1 * ix) * iL2;
        ly[0] += z * a;
        ly[1] += z * b;
        ly[2] += z * c;
        if (tri) {
          double gv[NB], g1[NB], g2;
          xp = 1;
          double q0 = x - 1;
          for (int k = 0; k < NB; k++) {
            gv[k] = q0 * q0 * q0 * xp;
            double xk1 = k ? xp * ix : 0, xk2 = k > 1 ? xk1 * ix : 0;
            g1[k] = 3 * q0 * q0 * xp + k * q0 * q0 * q0 * xk1;
            g2 = 6 * q0 * xp + 6 * k * q0 * q0 * xk1 + k * (k - 1) * q0 * q0 * q0 * xk2;
            xp *= x;
            double t = g1[k] * ix * iL2, *sk = SM[k + NB * s];
            sk[0] += gv[k] + t * a * a;
            sk[1] += t * a * b;
            sk[2] += t * a * c;
            sk[3] += gv[k] + t * b * b;
            sk[4] += t * b * c;
            sk[5] += gv[k] + t * c * c;
            double y = 2 * (g2 + 4 * g1[k] * ix) * iL2;
            double *lv = LV[k + NB * s];
            lv[0] += y * a;
            lv[1] += y * b;
            lv[2] += y * c;
          }
          {
            double h[3] = {0, 0, 0}, z_ = 0;
            for (int k = 0; k < NB; k++) {
              const double *u_ = &w.U[(k + NB * s) * 3 * n];
              double ux = u_[i], uy = u_[n + i], uz = u_[2 * n + i];
              h[0] += gv[k] * ux;
              h[1] += gv[k] * uy;
              h[2] += gv[k] * uz;
              z_ += g1[k] * ix * iL2 * (ux * a + uy * b + uz * c);
            }
            h[0] += z_ * a;
            h[1] += z_ * b;
            h[2] += z_ * c;
            for (int l = 0; l < 3; l++) {
              gs[l] += h[l];
              g2s += h[l] * h[l];
            }
          }
          for (int k = 0; k < NB; k++)
            for (int l = k; l < NB; l++) MM[s][k][l] += 3 * gv[k] * gv[l] + x * (gv[k] * g1[l] + gv[l] * g1[k]) + x * x * g1[k] * g1[l];
        }
      }
    }
    j0p[3 * i] = sm[0];
    j0p[3 * i + 1] = j1p[3 * i] = sm[1];
    j0p[3 * i + 2] = j2p[3 * i] = sm[2];
    j1p[3 * i + 1] = sm[3];
    j1p[3 * i + 2] = j2p[3 * i + 1] = sm[4];
    j2p[3 * i + 2] = sm[5];
    lap += Gx[i] * ly[0] + Gy[i] * ly[1] + Gz[i] * ly[2];
    if (tri)
      for (int c = 0; c < NC; c++)
        for (int d = c; d < NC; d++) {
          double t = S.T[c][d] * (c == d ? 1 : 2);
          if (t == 0) continue;
          double q = 0;
          for (int a = 0; a < 3; a++) q += w.Vc[(c * 3 + a) * n + i] * LV[d][a] + w.Vc[(d * 3 + a) * n + i] * LV[c][a];
          const double *A = SM[c], *B = SM[d];
          q += 2 * (A[0] * B[0] + A[3] * B[3] + A[5] * B[5] + 2 * (A[1] * B[1] + A[2] * B[2] + A[4] * B[4]));
          if (c / NB == d / NB) q += 2 * MM[c / NB][c % NB][d % NB];
          lap += t * q * w.f1[i];
        }
    if (tri) lap += w.f2[i] * (g2s + gs[0] * gs[0] + gs[1] * gs[1] + gs[2] * gs[2]);
  }
  for (int k = 0; k < S.nG; k++) {
    double kx = S.G[3 * k], ky = S.G[3 * k + 1], kz = S.G[3 * k + 2], k2 = kx * kx + ky * ky + kz * kz, C[2] = {0, 0}, Q[2] = {0, 0};
    for (int i = 0; i < n; i++) {
      double p = kx * w.X[0][i] + ky * w.X[1][i] + kz * w.X[2][i];
      C[i >= m] += std::cos(p);
      Q[i >= m] += std::sin(p);
    }
    double a = (C[0] + C[1]) * (C[0] + C[1]) + (Q[0] + Q[1]) * (Q[0] + Q[1]) - n,
           b = (C[0] - C[1]) * (C[0] - C[1]) + (Q[0] - Q[1]) * (Q[0] - Q[1]) - n;
    int s = S.sh[k];
    lap -= 2 * k2 * (S.pc[s] * a + S.ps[s] * b);
  }
  // determinant curvature
  double one = 1, zero = 0;
  for (int s = 0; s < 2; s++) {
    const int m = S.ms[s], m3 = 3 * m;
    if (!m) continue;
    w.K.resize((size_t)m3 * m3);
    I M3 = m3, NN = N3, M = m;
    BL(dsyrk)("U", "T", &M3, &NN, &one, J + (size_t)N3 * 3 * S.off[s], &NN, &zero, w.K.data(), &M3);
    double *K = w.K.data();
    for (int c = 0; c < 3; c++)
      BL(dgemm)("T", "T", &M, &M, &M, &one, w.D[s][c].data(), &M, w.inv[s].data(), &M, &zero, w.B[c].data(),
                &M); // B[c][i+m*j]=sum_a D[c][a,i] inv[j,a]
    const double *P = w.ph[s].data(), *A = w.inv[s].data();
    const int nk = S.nks[s];
    const double *kv = S.k[s].data();
    auto Kx = [&](int a, int b) { return a <= b ? K[a + (size_t)m3 * b] : K[b + (size_t)m3 * a]; };
    double q = 0;
    for (int i = 0; i < m; i++) {
      double k00 = Kx(3 * i, 3 * i), k01 = Kx(3 * i, 3 * i + 1), k02 = Kx(3 * i, 3 * i + 2), k11 = Kx(3 * i + 1, 3 * i + 1),
             k12 = Kx(3 * i + 1, 3 * i + 2), k22 = Kx(3 * i + 2, 3 * i + 2);
      for (int a = 0; a < nk; a++) {
        double x = kv[3 * a], y = kv[3 * a + 1], z = kv[3 * a + 2],
               kk = x * x * k00 + y * y * k11 + z * z * k22 + 2 * (x * y * k01 + x * z * k02 + y * z * k12);
        q -= kk * (P[1 + a + (size_t)m * i] * A[i + (size_t)m * (1 + a)] + P[1 + nk + a + (size_t)m * i] * A[i + (size_t)m * (1 + nk + a)]);
      }
      for (int j = 0; j <= i; j++) {
        double z = 0;
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++)
            z +=
                w.B[a][i + (size_t)m * j] * w.B[b][j + (size_t)m * i] * (j == i ? Kx(3 * i + a, 3 * j + b) : K[3 * j + b + (size_t)m3 * (3 * i + a)]);
        q -= (i == j ? 1 : 2) * z;
      }
    }
    lap += q;
  }
  out[1] = lap;
}

static inline void ftz() { _mm_setcsr(_mm_getcsr() | 0x8040); }
extern "C" void energy(int nw, const double *R, double *out) {
#pragma omp parallel
  {
    ftz();
    W w;
    V g(3 * S.n);
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nw; k++) full(R + (size_t)k * 3 * S.n, out + 4 * k, w, g.data());
  }
}

// ---- value-only kernels for the verifier's Metropolis moves (same function as core, no derivatives)
#define DIST(a, b, c)                                                                                                                                \
  if (fcc) {                                                                                                                                         \
    a -= L * std::nearbyint(a * iL);                                                                                                                 \
    b -= L * std::nearbyint(b * iL);                                                                                                                 \
    c -= L * std::nearbyint(c * iL);                                                                                                                 \
    double u_ = std::fabs(a), v_ = std::fabs(b), w_ = std::fabs(c), mn = std::min(u_, std::min(v_, w_)), on = (u_ + v_ + w_ - mn > hf) ? hf : 0.;    \
    a -= std::copysign(u_ > mn ? on : 0., a);                                                                                                        \
    b -= std::copysign(v_ > mn ? on : 0., b);                                                                                                        \
    c -= std::copysign(w_ > mn ? on : 0., c);                                                                                                        \
  } else {                                                                                                                                           \
    a -= L * std::nearbyint(a * iL);                                                                                                                 \
    b -= L * std::nearbyint(b * iL);                                                                                                                 \
    c -= L * std::nearbyint(c * iL);                                                                                                                 \
  }
#define POLY9(c, x) (c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * (c[4] + x * (c[5] + x * (c[6] + x * (c[7] + x * c[8]))))))))
#define POLY8(c, x) (c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * (c[4] + x * (c[5] + x * (c[6] + x * c[7])))))))
struct F {
  int n;
  double sg = 1;
  V X[3], Y, Vc, P[2], A, co, si, Gc, Gs;
  double u2, C[2][256], Q[2][256];
  std::vector<I> pv;
  std::vector<char> ch;
  F() {
    n = S.n;
    for (auto &v : X) v.resize(n + 8);
    Y.resize(3 * n + 8);
    Vc.resize(NC * 3 * n + 8);
    int m = std::max(S.ms[0], S.ms[1]);
    for (int s = 0; s < 2; s++) P[s].resize(S.ms[s] * S.ms[s]);
    A.resize((m + 8) * (m + 8) + 8);
    pv.resize(m);
    co.resize(std::max(n, S.nG));
    si.resize(std::max(n, S.nG));
    ch.resize(n);
  }
};
// GCC does not auto-vectorize sin/cos with -fno-finite-math-only.
// Use the vector ABI of the already linked glibc libmvec for whole groups
// of eight while keeping nonfinite checks enabled throughout the kernel.
extern "C" __m512d _ZGVeN8v_sin(__m512d);
extern "C" __m512d _ZGVeN8v_cos(__m512d);

static inline void orb(double *p, double yx, double yy, double yz, const double *k, int nk) {
  p[0] = 1;
  int a = 0;
  for (; a + 8 <= nk; a += 8) {
    alignas(64) double angles[8];
#pragma omp simd
    for (int j = 0; j < 8; ++j) {
      const double *q = k + 3 * (a + j);
      angles[j] = q[0] * yx + q[1] * yy + q[2] * yz;
    }
    __m512d f = _mm512_load_pd(angles);
    _mm512_storeu_pd(p + 1 + a, _ZGVeN8v_cos(f));
    _mm512_storeu_pd(p + 1 + nk + a, _ZGVeN8v_sin(f));
  }
  for (; a < nk; a++) {
    double f = k[3 * a] * yx + k[3 * a + 1] * yy + k[3 * a + 2] * yz;
    p[1 + a] = std::cos(f);
    p[1 + nk + a] = std::sin(f);
  }
}
// Apply eight pivoted columns to the rest of the matrix. ld is a multiple of 8.
// Process eight columns per microkernel. Loads in the tail only use initialized
// row padding. Partial pivoting and the order of the panel updates are unchanged.
template<int Width>
static inline __attribute__((always_inline))
void trailing(double *a, int ld, int k, int col, const int *pv) {
    const double *l = a + k + (size_t)ld*k;
    double *d = a + k + (size_t)ld*col;
    alignas(64) double u[8][Width];
    #pragma GCC unroll 8
    for (int z=0; z<Width; ++z) {
        double *p = d + (size_t)ld*z;
        #pragma GCC unroll 8
        for (int j=0; j<8; ++j) std::swap(p[j],p[pv[j]-k]);
    }
    // Solve the small triangular system together for all right-hand sides.
    #pragma GCC unroll 8
    for (int j=0; j<8; ++j) {
        #pragma GCC unroll 8
        for (int z=0; z<Width; ++z) {
            double t = d[(size_t)ld*z+j];
            #pragma GCC unroll 8
            for (int h=0; h<j; ++h) t -= l[(size_t)ld*h+j]*u[h][z];
            u[j][z] = t;
        }
    }
    // Only the trailing rows are needed for a determinant.
    int i = k+8;
    for (; i+16<=ld; i+=16) {
        __m512d x[Width], y[Width];
        #pragma GCC unroll 8
        for (int z=0; z<Width; ++z) {
            const double *p = d + (size_t)ld*z + (i-k);
            x[z] = _mm512_load_pd(p);
            y[z] = _mm512_load_pd(p+8);
        }
        #pragma GCC unroll 8
        for (int h=0; h<8; ++h) {
            const double *p = l + (size_t)ld*h + (i-k);
            __m512d l0 = _mm512_load_pd(p), l1 = _mm512_load_pd(p+8);
            #pragma GCC unroll 8
            for (int z=0; z<Width; ++z) {
                __m512d f = _mm512_set1_pd(u[h][z]);
                x[z] = _mm512_fnmadd_pd(f,l0,x[z]);
                y[z] = _mm512_fnmadd_pd(f,l1,y[z]);
            }
        }
        #pragma GCC unroll 8
        for (int z=0; z<Width; ++z) {
            double *p = d + (size_t)ld*z + (i-k);
            _mm512_store_pd(p,x[z]);
            _mm512_store_pd(p+8,y[z]);
        }
    }
    if (i < ld) {
        #pragma GCC unroll 8
        for (int z=0; z<Width; ++z) {
            double *p = d + (size_t)ld*z + (i-k);
            __m512d t = _mm512_load_pd(p);
            #pragma GCC unroll 8
            for (int h=0; h<8; ++h)
                t = _mm512_fnmadd_pd(_mm512_set1_pd(u[h][z]),
                                      _mm512_load_pd(l+(size_t)ld*h+(i-k)),t);
            _mm512_store_pd(p,t);
        }
    }
}

// blocked right-looking LU with partial pivoting, column-major, lda multiple of 8; returns log|det| and multiplies sg by the sign
static double lu(double *A, int n, int ld, double &sg) {
  const int nb = 8;
  double lg = 0, pr = 1;
  for (int k = 0; k < n; k += nb) {
    int b = std::min(nb, n - k);
    int pv[8];
    for (int j = k; j < k + b; j++) {
      double *c = A + (size_t)ld * j;
      int p = j;
      double mx = std::fabs(c[j]);
      {
        __m512d v = _mm512_set1_pd(mx);
        int i = j + 1;
        for (; i + 8 <= n; i += 8) v = _mm512_max_pd(v, _mm512_abs_pd(_mm512_loadu_pd(c + i)));
        double m2 = _mm512_reduce_max_pd(v);
        for (; i < n; i++) m2 = std::max(m2, std::fabs(c[i]));
        if (m2 > mx) {
          p = j + 1;
          while (p < n - 1 && std::fabs(c[p]) != m2) p++;
          mx = m2;
        }
      }
      if (c[p] < 0) sg = -sg;
      if (p != j) {
        sg = -sg;
        for (int q = k; q < k + b; q++) std::swap(A[j + (size_t)ld * q], A[p + (size_t)ld * q]);
      }
      pv[j - k] = p;
      pr *= mx;
      if ((j & 7) == 7) {
        lg += std::log(pr);
        pr = 1;
      }
      double iv = 1 / c[j];
#pragma omp simd
      for (int i = j + 1; i < n; i++) c[i] *= iv;
      for (int q = j + 1; q < k + b; q++) {
        double *d = A + (size_t)ld * q, f = d[j];
#pragma omp simd
        for (int i = j + 1; i < n; i++) d[i] -= f * c[i];
      }
    }
    int k2 = k + b;
    if (k2 >= n) break;
    int q = k2;
    for (; q + 8 <= n; q += 8) trailing<8>(A, ld, k, q, pv);
    for (; q < n; ++q) trailing<1>(A, ld, k, q, pv);
  }
  return lg + std::log(pr);
}
static double ldet(F &f) {
  double lg = 0;
  f.sg = 1;
  for (int s = 0; s < 2; s++) {
    int M = S.ms[s];
    if (!M) continue;
    int ld = (M + 7) & ~7;
    double *a = f.A.data();
    a += (-(intptr_t)a >> 3) & 7;
    for (int j = 0; j < M; j++) memcpy(a + (size_t)ld * j, &f.P[s][(size_t)M * j], 8 * M);
    lg += lu(a, M, ld, f.sg);
  }
  return lg;
}
static double tri3(const V &Vc, int n) {
  static thread_local V w3;
  w3.assign(n, 0.);
  double *w = w3.data();
  const double *v = Vc.data();
  for (int c = 0; c < NC; c++)
    for (int d = 0; d <= c; d++) {
      double t = S.T[c][d] * (c == d ? 1 : 2);
      if (t == 0) continue;
      const double *a = v + c * 3 * n, *b = v + d * 3 * n;
#pragma omp simd
      for (int i = 0; i < n; i++) w[i] += t * (a[i] * b[i] + a[n + i] * b[n + i] + a[2 * n + i] * b[2 * n + i]);
    }
  double f = 0;
  const double q = S.cap, iq = 1 / q;
#pragma omp simd reduction(+ : f)
  for (int i = 0; i < n; i++) f += std::tanh(w[i] * iq);
  return q * f;
}
static double shells(const double C[2][256], const double Q[2][256]) {
  double lg = 0;
  for (int k = 0; k < S.nG; k++) {
    double Ct = C[0][k] + C[1][k], Qt = Q[0][k] + Q[1][k], Cs = C[0][k] - C[1][k], Qs = Q[0][k] - Q[1][k];
    lg += S.pc[S.sh[k]] * (Ct * Ct + Qt * Qt - S.n) + S.ps[S.sh[k]] * (Cs * Cs + Qs * Qs - S.n);
  }
  return lg;
}
static double value(const double *R, F &f) {
  const int n = S.n, m = S.m;
  const double L = S.ac, iL = 1 / L, Lc = S.Lc, iLc = 1 / Lc, hf = .5 * L;
  const bool fcc = S.type == 1, tri = S.tri;
  double *X = f.X[0].data(), *Y = f.X[1].data(), *Z = f.X[2].data(), *yx = f.Y.data(), *yy = yx + n, *yz = yy + n;
  for (int i = 0; i < n; i++) {
    yx[i] = X[i] = R[3 * i];
    yy[i] = Y[i] = R[3 * i + 1];
    yz[i] = Z[i] = R[3 * i + 2];
  }
  memset(f.Vc.data(), 0, 8 * f.Vc.size());
  double u2 = 0;
  for (int i = 1; i < n; i++)
    for (int s = 0; s < 2; s++) {
      int j0 = (s == 0 && i >= m) ? m : 0, j1 = s == 0 ? i : (i >= m ? m : 0);
      if (j1 <= j0) continue;
      const int je = j0 + ((j1 - j0 + 7) & ~7);
      const double *cu = S.cu[s], *ce = S.ce[s];
      const double xi = X[i], yi = Y[i], zi = Z[i];
      double *v = &f.Vc[NB * s * 3 * n];
      double bx = 0, by = 0, bz = 0;
      double c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0, c9 = 0, c10 = 0, c11 = 0;
      double *v0 = v, *v1 = v + n, *v2 = v + 2 * n, *v3 = v + 3 * n, *v4 = v + 4 * n, *v5 = v + 5 * n, *v6 = v + 6 * n, *v7 = v + 7 * n,
             *v8 = v + 8 * n, *v9 = v + 9 * n, *v10 = v + 10 * n, *v11 = v + 11 * n;
#pragma omp simd reduction(+ : u2, bx, by, bz, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11)
      for (int j = j0; j < je; j++) {
        double a = xi - X[j], b = yi - Y[j], c = zi - Z[j];
        DIST(a, b, c) double x = std::sqrt(a * a + b * b + c * c) * iLc;
        x = x < 1 ? x : 1.;
        double q = j < j1 ? x - 1 : 0., q3 = q * q * q, e = q3 * POLY8(ce, x);
        u2 += q3 * POLY9(cu, x);
        double t;
        t = e * a;
        bx += t;
        yx[j] -= t;
        t = e * b;
        by += t;
        yy[j] -= t;
        t = e * c;
        bz += t;
        yz[j] -= t;
        double f0 = q3, f1 = f0 * x, f2 = f1 * x, f3 = f2 * x;
        t = f0 * a;
        c0 += t;
        v0[j] -= t;
        t = f0 * b;
        c1 += t;
        v1[j] -= t;
        t = f0 * c;
        c2 += t;
        v2[j] -= t;
        t = f1 * a;
        c3 += t;
        v3[j] -= t;
        t = f1 * b;
        c4 += t;
        v4[j] -= t;
        t = f1 * c;
        c5 += t;
        v5[j] -= t;
        t = f2 * a;
        c6 += t;
        v6[j] -= t;
        t = f2 * b;
        c7 += t;
        v7[j] -= t;
        t = f2 * c;
        c8 += t;
        v8[j] -= t;
        t = f3 * a;
        c9 += t;
        v9[j] -= t;
        t = f3 * b;
        c10 += t;
        v10[j] -= t;
        t = f3 * c;
        c11 += t;
        v11[j] -= t;
      }
      yx[i] += bx;
      yy[i] += by;
      yz[i] += bz;
      v0[i] += c0;
      v1[i] += c1;
      v2[i] += c2;
      v3[i] += c3;
      v4[i] += c4;
      v5[i] += c5;
      v6[i] += c6;
      v7[i] += c7;
      v8[i] += c8;
      v9[i] += c9;
      v10[i] += c10;
      v11[i] += c11;
    }
  f.u2 = u2;
  double lg = u2;
  for (int k = 0; k < S.nG; k++) {
    double kx = S.G[3 * k], ky = S.G[3 * k + 1], kz = S.G[3 * k + 2];
    double *c = f.co.data(), *s = f.si.data();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
      __m512d p = _mm512_set1_pd(kx) * _mm512_loadu_pd(X+j)
                + _mm512_set1_pd(ky) * _mm512_loadu_pd(Y+j)
                + _mm512_set1_pd(kz) * _mm512_loadu_pd(Z+j);
      _mm512_storeu_pd(c+j, _ZGVeN8v_cos(p));
      _mm512_storeu_pd(s+j, _ZGVeN8v_sin(p));
    }
    for (; j < n; ++j) {
      double p = kx * X[j] + ky * Y[j] + kz * Z[j];
      c[j] = std::cos(p);
      s[j] = std::sin(p);
    }
    double a = 0, b = 0, c2 = 0, d = 0;
    for (int i = 0; i < m; i++) {
      a += c[i];
      b += s[i];
    }
    for (int i = m; i < n; i++) {
      c2 += c[i];
      d += s[i];
    }
    f.C[0][k] = a;
    f.C[1][k] = c2;
    f.Q[0][k] = b;
    f.Q[1][k] = d;
  }
  lg += shells(f.C, f.Q);
  if (tri) lg += tri3(f.Vc, n);
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < S.ms[s]; i++) {
      int o = S.off[s] + i;
      orb(&f.P[s][(size_t)S.ms[s] * i], yx[o], yy[o], yz[o], S.k[s].data(), S.nks[s]);
    }
  return lg + ldet(f);
}
// one-electron move of electron i to (xn,yn,zn): fills g from f, returns the new log|psi|
static double move1(const F &f, F &g, int i, const double *rn) {
  const int n = S.n, m = S.m;
  const double L = S.ac, iL = 1 / L, iLc = 1 / S.Lc, hf = .5 * L;
  const bool fcc = S.type == 1, tri = S.tri;
  for (int a = 0; a < 3; a++) memcpy(g.X[a].data(), f.X[a].data(), 8 * n);
  memcpy(g.Vc.data(), f.Vc.data(), 8 * f.Vc.size());
  memcpy(g.Y.data(), f.Y.data(), 24 * n);
  const double *X = f.X[0].data(), *Y = f.X[1].data(), *Z = f.X[2].data();
  double *yx = g.Y.data(), *yy = yx + n, *yz = yy + n;
  const double xo = X[i], yo = Y[i], zo = Z[i], xn = rn[0], yn = rn[1], zn = rn[2];
  double u2 = f.u2, Yi[3] = {xn, yn, zn}, Vi[2][12];
  char *ch = g.ch.data();
  for (int s = 0; s < 2; s++) {
    int t_ = (i < m) == (s == 0) ? 0 : 1, j0 = t_ ? m : 0, mc = S.ms[t_];
    const double *cu = S.cu[s], *ce = S.ce[s];
    double *v = &g.Vc[NB * s * 3 * n];
    double bx = 0, by = 0, bz = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0, c9 = 0, c10 = 0, c11 = 0;
    double *v0 = v, *v1 = v + n, *v2 = v + 2 * n, *v3 = v + 3 * n, *v4 = v + 4 * n, *v5 = v + 5 * n, *v6 = v + 6 * n, *v7 = v + 7 * n,
           *v8 = v + 8 * n, *v9 = v + 9 * n, *v10 = v + 10 * n, *v11 = v + 11 * n;
#pragma omp simd reduction(+ : u2, bx, by, bz, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11)
    for (int j = j0; j < j0 + mc; j++) {
      double on = j == i ? 0. : 1.;
      double a = xn - X[j], b = yn - Y[j], c = zn - Z[j];
      DIST(a, b, c) double x = std::sqrt(a * a + b * b + c * c) * iLc;
      x = x < 1 ? x : 1.;
      double q = x - 1, q3 = on * q * q * q, e = q3 * POLY8(ce, x);
      double a_ = xo - X[j], b_ = yo - Y[j], c_ = zo - Z[j];
      DIST(a_, b_, c_) double x_ = std::sqrt(a_ * a_ + b_ * b_ + c_ * c_) * iLc;
      x_ = x_ < 1 ? x_ : 1.;
      double p = x_ - 1, p3 = on * p * p * p, e_ = p3 * POLY8(ce, x_);
      u2 += q3 * POLY9(cu, x) - p3 * POLY9(cu, x_);
      double t;
      t = e * a;
      bx += t;
      yx[j] += e_ * a_ - t;
      t = e * b;
      by += t;
      yy[j] += e_ * b_ - t;
      t = e * c;
      bz += t;
      yz[j] += e_ * c_ - t;
      double f0 = q3, f1 = f0 * x, f2 = f1 * x, f3 = f2 * x, h0 = p3, h1 = h0 * x_, h2 = h1 * x_, h3 = h2 * x_;
      t = f0 * a;
      c0 += t;
      v0[j] += h0 * a_ - t;
      t = f0 * b;
      c1 += t;
      v1[j] += h0 * b_ - t;
      t = f0 * c;
      c2 += t;
      v2[j] += h0 * c_ - t;
      t = f1 * a;
      c3 += t;
      v3[j] += h1 * a_ - t;
      t = f1 * b;
      c4 += t;
      v4[j] += h1 * b_ - t;
      t = f1 * c;
      c5 += t;
      v5[j] += h1 * c_ - t;
      t = f2 * a;
      c6 += t;
      v6[j] += h2 * a_ - t;
      t = f2 * b;
      c7 += t;
      v7[j] += h2 * b_ - t;
      t = f2 * c;
      c8 += t;
      v8[j] += h2 * c_ - t;
      t = f3 * a;
      c9 += t;
      v9[j] += h3 * a_ - t;
      t = f3 * b;
      c10 += t;
      v10[j] += h3 * b_ - t;
      t = f3 * c;
      c11 += t;
      v11[j] += h3 * c_ - t;
    }
    Yi[0] += bx;
    Yi[1] += by;
    Yi[2] += bz;
    double z[12] = {c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11};
    memcpy(Vi[s], z, sizeof z);
  }
  yx[i] = Yi[0];
  yy[i] = Yi[1];
  yz[i] = Yi[2];
  for (int s = 0; s < 2; s++)
    for (int l = 0; l < 12; l++) g.Vc[(NB * s * 3 + l) * n + i] = Vi[s][l];
  g.X[0][i] = xn;
  g.X[1][i] = yn;
  g.X[2][i] = zn;
  g.u2 = u2;
  double lg = u2;
  int sp = i >= m;
  double *co = g.co.data(), *si = g.si.data();
  const double *G = S.G.data();
  const int nG = S.nG;
  double *Cn = g.C[sp], *Qn = g.Q[sp];
  const double *Co = f.C[sp], *Qo = f.Q[sp];
  memcpy(g.C[1 - sp], f.C[1 - sp], 8 * nG);
  memcpy(g.Q[1 - sp], f.Q[1 - sp], 8 * nG);
#pragma omp simd
  for (int k = 0; k < nG; k++) {
    double p = G[3 * k] * xn + G[3 * k + 1] * yn + G[3 * k + 2] * zn, q = G[3 * k] * xo + G[3 * k + 1] * yo + G[3 * k + 2] * zo;
    Cn[k] = Co[k] + std::cos(p) - std::cos(q);
    Qn[k] = Qo[k] + std::sin(p) - std::sin(q);
  }
  lg += shells(g.C, g.Q);
  if (tri) lg += tri3(g.Vc, n);
  const double *ox = f.Y.data(), *oy = ox + n, *oz = oy + n;
  for (int s = 0; s < 2; s++) {
    const int M = S.ms[s];
    for (int l = 0; l < M; l++) {
      int o = S.off[s] + l;
      double *p = &g.P[s][(size_t)M * l];
      if (yx[o] == ox[o] && yy[o] == oy[o] && yz[o] == oz[o])
        memcpy(p, &f.P[s][(size_t)M * l], 8 * M);
      else
        orb(p, yx[o], yy[o], yz[o], S.k[s].data(), S.nks[s]);
    }
  }
  return lg + ldet(g);
}

// Metropolis moves with the proposals and the logarithms of the uniform numbers drawn by the caller, t = 0 .. nt-1 and chain by chain.
// one: electron e[t,k] moves by step * d[t,k,3]. Otherwise all electrons move by step * d[t,k,3n]. R and lp are updated, acc: accepted moves.
extern "C" void moves(int nw, double *R, double *lp, int nt, double step, int one, const int *e, const double *d, const double *lu_, int *acc) {
  const int N = 3 * S.n;
#pragma omp parallel
  {
    ftz();
    F f0, f1;
    F *f = &f0, *g = &f1;
    V x(N);
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nw; k++) {
      double *r = R + (size_t)k * N, l = lp[k];
      int a = 0;
      if (one) value(r, *f);
      for (int t = 0; t < nt; t++) {
        const size_t q = (size_t)t * nw + k;
        const double lim = lu_[q];
        if (!one) {
          const double *z = d + q * N;
          for (int i = 0; i < N; i++) x[i] = r[i] + step * z[i];
          for (int i = 0; i < N; i += 3) wrap3(&x[i]);
          double m = value(x.data(), *g);
          if (lim < 2 * (m - l)) {
            memcpy(r, x.data(), 8 * N);
            l = m;
            a++;
          }
        } else {
          const int i = e[q];
          const double *z = d + 3 * q;
          double y[3];
          for (int c = 0; c < 3; c++) y[c] = r[3 * i + c] + step * z[c];
          wrap3(y);
          double m = move1(*f, *g, i, y);
          if (lim < 2 * (m - l)) {
            memcpy(r + 3 * i, y, 24);
            l = m;
            a++;
            std::swap(f, g);
          }
        }
      }
      if (one && a) l = value(r, *f); // no drift of the updated sums from one call to the next
      lp[k] = l;
      acc[k] = a;
    }
  }
}
extern "C" void logs(int nw, const double *R, double *lp, double *sg) {
#pragma omp parallel
  {
    ftz();
    F f;
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nw; k++) {
      lp[k] = value(R + (size_t)k * 3 * S.n, f);
      sg[k] = f.sg;
    }
  }
}
