  // Part of struct Local (energy.hpp): the determinants, the bracket 1 + x and their Laplacian.
  static int pad(int m) { return (m + QL - 1) / QL * QL; }

  // matrices for x, kept between walkers
  struct Spin {
    int m, lo, s1, s2, nK;               // electrons, first of them, lengths of padded rows for m and 2 m
    Rs FY, HY, JF, JH, FYt;              // derivatives of F and H over the moved coordinates; the same times J
    Rs Zr, Zt, Wt[2], X2t[3];            // inverse, and transposed matrices
    Rs fr, fi, Pr, Pi, Rr[2], Ri[2], Rt, Vr, Vi, Tr, Ti, S1[2], Br, Bi, Er, Ei; // lifts
    vector<int> pairs;                   // pairs of empty and occupied wave that occur
  } sp[2];
  Rs Gud, T1, T2, T3, Qr, Qi, Yr, Yi;
  vector<int> pu, pd;                    // member -> pair of either spin
  // law of all lifts: strength for each time and transfer, past densities (real and imaginary part) of either spin and their gradients
  Rs Fl, past[2], dAr[2], dAi[2], Lr, Li;
  vector<double> gY, gx, aF, aH;
  bool ready = false;

  void prepare() {
    ready = true;
    for (int s = 0; s < 2; s++) {
      Spin &q = sp[s];
      q.m = s ? n - N.nup : N.nup, q.lo = s ? N.nup : 0, q.s1 = pad(q.m), q.s2 = pad(2 * q.m), q.nK = N.Kx[s].size();
      int m = q.m, k = q.nK;
      q.FY.resize(2 * m * q.s2), q.FYt.resize(2 * m * q.s2), q.HY.resize(3 * m * q.s2), q.JF.resize(2 * m * DS), q.JH.resize(3 * m * DS);
      q.Zr.resize(m * q.s1), q.Zt.resize(m * q.s1);
      for (Rs &w : q.Wt) w.resize(m * q.s1);
      for (Rs &w : q.X2t) w.resize(m * q.s1);
      for (Rs *w : {&q.fr, &q.fi, &q.Pr, &q.Pi, &q.Rr[0], &q.Rr[1], &q.Ri[0], &q.Ri[1], &q.Vr, &q.Vi, &q.Tr, &q.Ti}) w->assign(k * q.s1, R(0));
      q.Rt.resize(m * pad(k)), q.S1[0].resize(m * q.s1), q.S1[1].resize(m * q.s1), q.Er.resize(m * q.s1), q.Ei.resize(m * q.s1);
      // pairs of waves that occur in lifts
      vector<int> at(k * m, -1), &to = s ? pd : pu;
      for (size_t e = 0; e < N.mem.size() / 4; e++) {
        int c = N.mem[4 * e + 2 * s] * m + N.mem[4 * e + 2 * s + 1];
        if (at[c] < 0) at[c] = q.pairs.size(), q.pairs.push_back(c);
        to.push_back(at[c]);
      }
      q.Br.assign(q.pairs.size() * q.s2, R(0)), q.Bi.assign(q.pairs.size() * q.s2, R(0));
    }
    int m = 2 * sp[0].m, k = sp[1].pairs.size();
    Gud.assign(m * sp[1].s2, R(0)), T1.assign(m * sp[1].s2, R(0)), T2.assign(m * sp[1].s2, R(0)), T3.assign(sp[1].s1 * pad(256), R(0));
    Qr.assign(k * sp[0].s2, R(0)), Qi.assign(k * sp[0].s2, R(0)), Yr.assign(k * sp[1].s2, R(0)), Yi.assign(k * sp[1].s2, R(0));
    gY.resize(D), gx.resize(D), aF.resize(D), aH.resize(3 * n);
    if (N.nb) {
      const int r = N.nb * N.nq;
      vector<double> d = N.strength(p + N.cq);
      Fl.assign(d.begin(), d.end());
      for (int s = 0; s < 2; s++) past[s].resize(2 * r), dAr[s].resize(r * sp[s].s2), dAi[s].resize(r * sp[s].s2);
      Lr.resize(r * sp[1].s2), Li.resize(r * sp[1].s2);
    }
  }

  // log|det| and inverse, row pivots
  static double inverse(double *a, int q, double &sign, vector<int> &piv) {
    double l = 0;
    piv.resize(q);
    for (int c = 0; c < q; c++) {
      int p = c;
      for (int r = c + 1; r < q; r++)
        if (std::fabs(a[r * q + c]) > std::fabs(a[p * q + c])) p = r;
      piv[c] = p;
      if (p != c) std::swap_ranges(a + p * q, a + p * q + q, a + c * q), sign = -sign;
      double d = a[c * q + c], *ac = a + c * q;
      if (d < 0) sign = -sign;
      l += std::log(std::fabs(d)), d = 1 / d, ac[c] = 1;
#pragma GCC ivdep
      for (int j = 0; j < q; j++) ac[j] *= d;
      for (int r = 0; r < q; r++) {
        if (r == c) continue;
        double g_ = a[r * q + c], *ar = a + r * q;
        ar[c] = 0;
#pragma GCC ivdep
        for (int j = 0; j < q; j++) ar[j] -= g_ * ac[j];
      }
    }
    for (int c = q - 1; c >= 0; c--)
      if (piv[c] != c)
        for (int r = 0; r < q; r++) std::swap(a[r * q + c], a[r * q + piv[c]]);
    return l;
  }
  vector<int> piv;

  // F, H and the Laplacian of log|det| from the rows of derivatives times the inverse (W, X2)
  void trace(int s, double &lp) {
    const int m = s ? n - N.nup : N.nup, lo = s ? N.nup : 0;
    const double *W0 = W[s].data(), *W1 = W0 + m * m, *xx = X2[s].data(), *xy = xx + m * m, *yy = xy + m * m;
    for (int i = 0; i < m; i++) {
      int a = 2 * (lo + i), e = i * m + i;
      const R *Gx = &G[a * DS + 2 * lo], *Gy = &G[(a + 1) * DS + 2 * lo];
      F[a] = W0[e], F[a + 1] = W1[e], H[3 * (lo + i)] = xx[e], H[3 * (lo + i) + 1] = xy[e], H[3 * (lo + i) + 2] = yy[e];
      lp += F[a] * LX[a] + F[a + 1] * LX[a + 1] + xx[e] * Gx[2 * i] + 2 * xy[e] * Gx[2 * i + 1] + yy[e] * Gy[2 * i + 1];
      for (int j = 0; j < m; j++) {
        double wx = W0[i * m + j], wy = W1[i * m + j], vx = W0[j * m + i], vy = W1[j * m + i];
        lp -= wx * (vx * Gx[2 * j] + vy * Gx[2 * j + 1]) + wy * (vx * Gy[2 * j] + vy * Gy[2 * j + 1]);
      }
    }
  }

  // orbitals around lattice sites (wave.hpp): matrix, inverse, and first and second derivatives times the inverse
  void crystal(int s, double &sign) {
    const double g_ = 2 * M_PI / N.L, k0 = p[N.gk], k1 = p[N.gk + 1], k2 = p[N.gk + 2];
    const int m = s ? n - N.nup : N.nup, lo = s ? N.nup : 0, ns = N.site[s].size() / 2, no = N.mix[s].size() / ns;
    const double *mix = N.mix[s].data();
    Ds M(m * m), T(5 * m * ns), near(no ? m * ns : 0), B(no ? ns * m : 0);
    for (int i = 0; i < m; i++)
      for (int j = 0; j < ns; j++) {
        double a = g_ * (X[2 * (lo + i)] - N.site[s][2 * j]), b = g_ * (X[2 * (lo + i) + 1] - N.site[s][2 * j + 1]), c = std::cos(a), sa = std::sin(a), d = std::cos(b), t = std::sin(b);
        double f = std::exp(k0 * (c - 1) + k1 * (d - 1) + k2 * sa * t), ex = g_ * (k2 * c * t - k0 * sa), ey = g_ * (k2 * sa * d - k1 * t), *o = &T[5 * (i * ns + j)];
        (no ? near[i * ns + j] : M[i * m + j]) = f, o[0] = f * ex, o[1] = f * ey;
        o[2] = f * (ex * ex - g_ * g_ * (k0 * c + k2 * sa * t)), o[3] = f * (ex * ey + g_ * g_ * k2 * c * d), o[4] = f * (ey * ey - g_ * g_ * (k1 * d + k2 * sa * t));
      }
    auto wave = [&](int i, int j) {
      const double *e = &N.extra[s][3 * (j - no)];
      return e[0] * X[2 * (lo + i)] + e[1] * X[2 * (lo + i) + 1] + e[2];
    };
    if (no)
      for (int i = 0; i < m; i++) {
        for (int j = no; j < m; j++) M[i * m + j] = std::cos(wave(i, j));
        for (int k = 0; k < ns; k++)
          for (int j = 0; j < no; j++) M[i * m + j] += near[i * ns + k] * mix[k * no + j];
      }
    logpsi += inverse(M.data(), m, sign, piv);
    for (int k = 0; k < (no ? ns : 0); k++)
      for (int j = 0; j < no; j++)
        for (int i = 0; i < m; i++) B[k * m + i] += mix[k * no + j] * M[j * m + i];
    Z[s].swap(M), W[s].assign(2 * m * m, 0.), X2[s].assign(3 * m * m, 0.);
    const Ds &back = no ? B : Z[s];
    auto add = [&](int i, const double *o, const double *z) {
      for (int d = 0; d < 5; d++) {
        double w = o[d], *q = d < 2 ? &W[s][(d * m + i) * m] : &X2[s][((d - 2) * m + i) * m];
#pragma GCC ivdep
        for (int j = 0; j < m; j++) q[j] += w * z[j];
      }
    };
    for (int i = 0; i < m; i++) {
      for (int k = 0; k < ns; k++) add(i, &T[5 * (i * ns + k)], &back[k * m]);
      for (int j = no; no && j < m; j++) {
        const double *e = &N.extra[s][3 * (j - no)], c = std::cos(wave(i, j)), t = std::sin(wave(i, j));
        const double o[5] = {-e[0] * t, -e[1] * t, -e[0] * e[0] * c, -e[0] * e[1] * c, -e[1] * e[1] * c};
        add(i, o, &Z[s][j * m]);
      }
    }
  }

  // sets log|psi|, sign and the two parts of the kinetic energy
  void determinants(const double *x) {
    const double g_ = 2 * M_PI / N.L;
    const bool pair = N.ncl >= 0 && !N.crystal();
    if (pair && !ready) prepare();
    logpsi = U, sign = 1;
    double lp = lU;
    for (int s = 0; s < 2; s++) {
      const int m = s ? n - N.nup : N.nup, lo = s ? N.nup : 0, nk = N.kx[s].size();
      if (!m) continue;
      if (N.crystal()) {
        crystal(s, sign), trace(s, lp);
        continue;
      }
      Ds M(m * m), u(m), v(m);
      vector<double> cs(m * nk), sn(m * nk);
      for (int i = 0; i < m; i++) {
        M[i * m] = 1;
        for (int k = 0; k < nk; k++) {
          double f = g_ * (X[2 * (lo + i)] * N.kx[s][k] + X[2 * (lo + i) + 1] * N.ky[s][k]);
          M[i * m + 1 + k] = cs[i * nk + k] = std::cos(f), M[i * m + 1 + nk + k] = sn[i * nk + k] = std::sin(f);
        }
      }
      logpsi += inverse(M.data(), m, sign, piv);
      Z[s].swap(M);
      const Ds &Zs = Z[s];
      W[s].assign(2 * m * m, 0.), X2[s].assign(3 * m * m, 0.);
      if (pair) X3[s].assign(4 * m * m, 0.), X4[s].assign(5 * m * m, 0.);
      for (int i = 0; i < m; i++)
        for (int k = 0; k < nk; k++) {
          double kx = N.kx[s][k] * g_, ky = N.ky[s][k] * g_, c = cs[i * nk + k], d = sn[i * nk + k];
          const double *ac = &Zs[(1 + k) * m], *as = &Zs[(1 + nk + k) * m];
#pragma GCC ivdep
          for (int j = 0; j < m; j++) u[j] = c * as[j] - d * ac[j], v[j] = -(c * ac[j] + d * as[j]);
          auto add = [&](Ds &A, int which, double w, const Ds &t) {
            double *o = &A[(which * m + i) * m];
#pragma GCC ivdep
            for (int j = 0; j < m; j++) o[j] += w * t[j];
          };
          add(W[s], 0, kx, u), add(W[s], 1, ky, u), add(X2[s], 0, kx * kx, v), add(X2[s], 1, kx * ky, v), add(X2[s], 2, ky * ky, v);
          if (!pair) continue;
          add(X3[s], 0, -kx * kx * kx, u), add(X3[s], 1, -kx * kx * ky, u), add(X3[s], 2, -kx * ky * ky, u), add(X3[s], 3, -ky * ky * ky, u);
          add(X4[s], 0, -kx * kx * kx * kx, v), add(X4[s], 1, -kx * kx * kx * ky, v), add(X4[s], 2, -kx * kx * ky * ky, v), add(X4[s], 3, -kx * ky * ky * ky, v), add(X4[s], 4, -ky * ky * ky * ky, v);
        }
      trace(s, lp);
    }
    Rs total(DS);
    std::copy(gU.begin(), gU.end(), total.begin());
    for (int k = 0; k < D; k++) axpy(DS, R(F[k]), &J[k * DS], total.data());
    if (pair) {
      Rs gO(DS);
      double lO = 0, O = bracket(x, gO, lO), q = 1 + O, iq = 1 / q, g2 = 0;
      logpsi += std::log(std::fabs(q));
      if (q < 0) sign = -sign;
      for (int k = 0; k < D; k++) g2 += double(gO[k]) * gO[k];
      lp += lO * iq - g2 * iq * iq;
      axpy(DS, R(iq), gO.data(), total.data());
    }
    double g2 = 0;
    for (int k = 0; k < D; k++) g2 += double(total[k]) * total[k];
    const double e = -.5 / (N.rs * N.rs);
    kinetic_l = e * lp, kinetic_g = e * g2;
  }

  // x with its gradient over the bare coordinates and its Laplacian
  double bracket(const double *x, Rs &gO, double &lap) {
    double O = 0;
    lap = 0;
    std::fill(gY.begin(), gY.end(), 0.), std::fill(gx.begin(), gx.end(), 0.), std::fill(aF.begin(), aF.end(), 0.), std::fill(aH.begin(), aH.end(), 0.);
    for (int s = 0; s < 2; s++) { // F and H as functions of the moved coordinates: gradient, and second derivatives contracted with G
      Spin &q = sp[s];
      const int m = q.m, lo = q.lo;
      const Ds &w = W[s], &x2 = X2[s], &x3 = X3[s], &x4 = X4[s];
      Ds Zc(2 * m * m), Rm(m * m, 0.);
      for (int j = 0; j < m; j++) {
        const R *gx_ = &G[2 * (lo + j) * DS + 2 * lo], *gy_ = gx_ + DS;
        const double *w0 = &w[j * m], *w1 = &w[(m + j) * m], *a = &x2[j * m], *b = &x2[(m + j) * m], *c = &x2[(2 * m + j) * m];
        double gxx = gx_[2 * j], gxy = gx_[2 * j + 1], gyy = gy_[2 * j + 1], *z0 = &Zc[j * m], *z1 = &Zc[(m + j) * m], *r = &Rm[j * m];
        for (int l = 0; l < m; l++) z0[l] = gx_[2 * l] * w0[l] + gy_[2 * l] * w1[l], z1[l] = gx_[2 * l + 1] * w0[l] + gy_[2 * l + 1] * w1[l];
        for (int l = 0; l < m; l++) {
          const double *u0 = &w[l * m], *u1 = &w[(m + l) * m], p0 = 2 * z0[l], p1 = 2 * z1[l];
#pragma GCC ivdep
          for (int i = 0; i < m; i++) r[i] += p0 * u0[i] + p1 * u1[i];
        }
        for (int i = 0; i < m; i++) r[i] -= gxx * a[i] + 2 * gxy * b[i] + gyy * c[i];
      }
      // t: the matrix whose diagonal is wanted; c0, c1: one more derivative; e0, e1, e2: two more
      auto second = [&](const double *t, const double *c0, const double *c1, const double *e0, const double *e1, const double *e2, int i) {
        const R *gx_ = &G[2 * (lo + i) * DS + 2 * lo], *gy_ = gx_ + DS;
        int d = i * m + i;
        double r = gx_[2 * i] * e0[d] + 2 * gx_[2 * i + 1] * e1[d] + gy_[2 * i + 1] * e2[d];
        for (int j = 0; j < m; j++) r += t[i * m + j] * Rm[j * m + i] - 2 * (c0[i * m + j] * Zc[j * m + i] + c1[i * m + j] * Zc[(m + j) * m + i]);
        return r;
      };
      auto first = [&](const double *t, const double *c0, const double *c1, int i, R *o) {
        for (int l = 0; l < m; l++) o[2 * l] = -t[i * m + l] * w[l * m + i], o[2 * l + 1] = -t[i * m + l] * w[(m + l) * m + i];
        o[2 * i] += c0[i * m + i], o[2 * i + 1] += c1[i * m + i];
      };
      const int mm = m * m;
      F2[s].resize(2 * m), H2[s].resize(3 * m);
      for (int i = 0; i < m; i++) {
        for (int a = 0; a < 2; a++) {
          F2[s][2 * i + a] = second(&w[a * mm], &x2[a * mm], &x2[(a + 1) * mm], &x3[a * mm], &x3[(a + 1) * mm], &x3[(a + 2) * mm], i);
          first(&w[a * mm], &x2[a * mm], &x2[(a + 1) * mm], i, &q.FY[(2 * i + a) * q.s2]);
        }
        for (int a = 0; a < 3; a++) {
          H2[s][3 * i + a] = second(&x2[a * mm], &x3[a * mm], &x3[(a + 1) * mm], &x4[a * mm], &x4[(a + 1) * mm], &x4[(a + 2) * mm], i);
          first(&x2[a * mm], &x3[a * mm], &x3[(a + 1) * mm], i, &q.HY[(3 * i + a) * q.s2]);
        }
      }
      gemm(2 * m, 2 * m, q.FY.data(), q.s2, &J[2 * lo * DS], DS, q.JF.data(), DS, DS);
      gemm(3 * m, 2 * m, q.HY.data(), q.s2, &J[2 * lo * DS], DS, q.JH.data(), DS, DS);
      for (int i = 0; i < 2 * m; i++)
        for (int j = 0; j < 2 * m; j++) q.FYt[j * q.s2 + i] = q.FY[i * q.s2 + j];
    }
    const int nu = N.nup, nd = n - nu;
    for (int i = 0; i < 2 * nu; i++)
      for (int j = 0; j < 2 * nd; j++) Gud[i * sp[1].s2 + j] = G[i * DS + 2 * nu + j];
    // inner products of the gradients of F of either spin
    gemm(2 * nu, 2 * nu, sp[0].FY.data(), sp[0].s2, Gud.data(), sp[1].s2, T1.data(), sp[1].s2, sp[1].s2);
    gemm(2 * nu, 2 * nd, T1.data(), sp[1].s2, sp[1].FYt.data(), sp[1].s2, T2.data(), sp[1].s2, sp[1].s2);
    // sum over pairs: T = a + b d d, S = c + e d d; all four are functions of s = d^2 with derivatives over s
    const double L = N.L, Lc = L / 2;
    alignas(64) double kn[32] = {}, wp[4][32] = {};
    for (int k = 0; k < K; k++) {
      kn[k] = .7 * k;
      for (int t = 0; t < 4; t++) wp[t][k] = p[N.f0 + t * K + k];
    }
    double bare = 0, mixed = 0;
    for (int i = 0; i < nu; i++)
      for (int j = nu; j < n; j++) {
        double d[2] = {(x[2 * i] - x[2 * j]) / N.rs, (x[2 * i + 1] - x[2 * j + 1]) / N.rs};
        d[0] -= L * std::nearbyint(d[0] / L), d[1] -= L * std::nearbyint(d[1] / L);
        double s = d[0] * d[0] + d[1] * d[1], r = std::sqrt(s), cu = 1 - s / (Lc * Lc);
        if (cu <= 0) continue;
        double c0 = cu * cu * cu, c1 = -3 * cu * cu / (Lc * Lc), c2 = 6 * cu / (Lc * Lc * Lc * Lc), v[4] = {}, v1[4] = {}, v2[4] = {};
        for (int k = 0; k < K; k += 8) {
          V8 ck = *(const V8 *)&kn[k], u = r - ck, t = r + ck, a = Exp(-.5 / .36 * u * u), b = Exp(-.5 / .36 * t * t), g0 = a + b, g1 = (-u * a - t * b) * (1 / .36);
          V8 g2 = ((u * u / .36 - 1) * a + (t * t / .36 - 1) * b) * (1 / .36), h1 = g1 / (2 * r), h2 = (g2 - g1 / r) / (4 * s);
          V8 f0 = g0 * c0, f1 = h1 * c0 + g0 * c1, f2 = h2 * c0 + 2 * h1 * c1 + g0 * c2;
          for (int t = 0; t < 4; t++) {
            const V8 w = *(const V8 *)&wp[t][k];
            v[t] += _mm512_reduce_add_pd((__m512d)(w * f0)), v1[t] += _mm512_reduce_add_pd((__m512d)(w * f1)), v2[t] += _mm512_reduce_add_pd((__m512d)(w * f2));
          }
        }
        double ex = std::exp(-4 * s), h = -std::expm1(-4 * s) / s, h1 = (4 * ex - h) / s, h2 = (-16 * ex - 2 * h1) / s;
        double a[2], a1[2], a2[2], b[2], b1[2], b2[2];
        for (int t = 0; t < 2; t++) {
          const int e = 2 * t, o = 2 * t + 1;
          b[t] = h * v[o], b1[t] = h1 * v[o] + h * v1[o], b2[t] = h2 * v[o] + 2 * h1 * v1[o] + h * v2[o];
          a[t] = v[e] - .5 * s * b[t], a1[t] = v1[e] - .5 * b[t] - .5 * s * b1[t], a2[t] = v2[e] - b1[t] - .5 * s * b2[t];
        }
        const double *u = &F[2 * i], *w = &F[2 * j], *hi = &H[3 * i], *hj = &H[3 * j];
        double T[2][2], dT[2][2][2], S[3], dS[3][2];
        for (int e = 0; e < 2; e++)
          for (int f_ = 0; f_ < 2; f_++) {
            T[e][f_] = (e == f_) * a[0] + b[0] * d[e] * d[f_];
            for (int c = 0; c < 2; c++) dT[e][f_][c] = (e == f_) * 2 * a1[0] * d[c] + 2 * b1[0] * d[c] * d[e] * d[f_] + b[0] * ((e == c) * d[f_] + (f_ == c) * d[e]);
          }
        for (int t = 0; t < 3; t++) { // xx, 2 xy, yy
          int e = t == 2, f_ = t > 0;
          double w_ = t == 1 ? 2 : 1;
          S[t] = w_ * ((e == f_) * a[1] + b[1] * d[e] * d[f_]);
          for (int c = 0; c < 2; c++) dS[t][c] = w_ * ((e == f_) * 2 * a1[1] * d[c] + 2 * b1[1] * d[c] * d[e] * d[f_] + b[1] * ((e == c) * d[f_] + (f_ == c) * d[e]));
        }
        double hh[3] = {hi[0] + hj[0], hi[1] + hj[1], hi[2] + hj[2]}, du = d[0] * u[0] + d[1] * u[1], dw = d[0] * w[0] + d[1] * w[1], uw = u[0] * w[0] + u[1] * w[1];
        double along = d[0] * d[0] * hh[0] + 2 * d[0] * d[1] * hh[1] + d[1] * d[1] * hh[2], tr = hh[0] + hh[2];
        O += a[0] * uw + b[0] * du * dw + a[1] * tr + b[1] * along;
        bare += (4 * s * a2[0] + 4 * a1[0] + 2 * b[0]) * uw + (4 * s * b2[0] + 12 * b1[0]) * du * dw + (4 * s * a2[1] + 4 * a1[1] + 2 * b[1]) * tr + (4 * s * b2[1] + 12 * b1[1]) * along;
        const int jd = j - nu;
        for (int e = 0; e < 2; e++) {
          aF[2 * i + e] += T[e][0] * w[0] + T[e][1] * w[1], aF[2 * j + e] += T[0][e] * u[0] + T[1][e] * u[1];
          for (int f_ = 0; f_ < 2; f_++) lap += 2 * T[e][f_] * T2[(2 * i + e) * sp[1].s2 + 2 * jd + f_];
          const R *vi = &sp[0].JF[(2 * i + e) * DS], *vj = &sp[1].JF[(2 * jd + e) * DS];
          for (int c = 0; c < 2; c++) {
            double t0 = dT[e][0][c] * w[0] + dT[e][1][c] * w[1], t1 = dT[0][e][c] * u[0] + dT[1][e][c] * u[1];
            gx[2 * i + c] += t0 * u[e], gx[2 * j + c] -= t0 * u[e];
            mixed += t0 * (vi[2 * i + c] - vi[2 * j + c]) + t1 * (vj[2 * i + c] - vj[2 * j + c]);
          }
        }
        for (int t = 0; t < 3; t++) {
          aH[3 * i + t] += S[t], aH[3 * j + t] += S[t];
          const R *vi = &sp[0].JH[(3 * i + t) * DS], *vj = &sp[1].JH[(3 * jd + t) * DS];
          for (int c = 0; c < 2; c++) {
            gx[2 * i + c] += dS[t][c] * hh[t], gx[2 * j + c] -= dS[t][c] * hh[t];
            mixed += dS[t][c] * (vi[2 * i + c] - vi[2 * j + c] + vj[2 * i + c] - vj[2 * j + c]);
          }
        }
      }
    lap += 2 * bare + 2 * mixed;
    for (int s = 0; s < 2; s++) {
      Spin &q = sp[s];
      for (int i = 0; i < q.m; i++) {
        for (int a = 0; a < 2; a++) {
          double t = aF[2 * (q.lo + i) + a];
          const R *r = &q.FY[(2 * i + a) * q.s2];
          lap += t * F2[s][2 * i + a];
          for (int k = 0; k < 2 * q.m; k++) gY[2 * q.lo + k] += t * r[k];
        }
        for (int a = 0; a < 3; a++) {
          double t = aH[3 * (q.lo + i) + a];
          const R *r = &q.HY[(3 * i + a) * q.s2];
          lap += t * H2[s][3 * i + a];
          for (int k = 0; k < 2 * q.m; k++) gY[2 * q.lo + k] += t * r[k];
        }
      }
    }
    if (N.lifted()) O += lifts(lap);
    for (int k = 0; k < D; k++) lap += gY[k] * LX[k], gO[k] = gx[k];
    for (int k = 0; k < D; k++) axpy(DS, R(gY[k]), &J[k * DS], gO.data());
    return O;
  }

  // lifts of two electrons: value; adds the gradient over the moved coordinates to gY and second derivatives contracted with G to lap
  double lifts(double &lap) {
    const double g_ = 2 * M_PI / N.L;
    for (int s = 0; s < 2; s++) {
      Spin &q = sp[s];
      const int m = q.m, lo = q.lo, nk = N.kx[s].size(), k1 = q.s1;
      for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
          q.Zr[i * k1 + j] = Z[s][i * m + j], q.Zt[j * k1 + i] = Z[s][i * m + j];
          for (int a = 0; a < 2; a++) q.Wt[a][j * k1 + i] = W[s][(a * m + i) * m + j];
          for (int a = 0; a < 3; a++) q.X2t[a][j * k1 + i] = X2[s][(a * m + i) * m + j];
        }
      double c[14], d[14], e[14], f_[14];
      c[0] = e[0] = 1, d[0] = f_[0] = 0;
      for (int i = 0; i < m; i++) { // empty waves from powers
        double u = X[2 * (lo + i)] * g_, v = X[2 * (lo + i) + 1] * g_, cu = std::cos(u), su = std::sin(u), cv = std::cos(v), sv = std::sin(v);
        for (int k = 1; k < 14; k++) c[k] = c[k - 1] * cu - d[k - 1] * su, d[k] = c[k - 1] * su + d[k - 1] * cu, e[k] = e[k - 1] * cv - f_[k - 1] * sv, f_[k] = e[k - 1] * sv + f_[k - 1] * cv;
        for (int k = 0; k < q.nK; k++) {
          int a = std::abs(N.Kx[s][k]), b = std::abs(N.Ky[s][k]);
          double ac = c[a], as = N.Kx[s][k] < 0 ? -d[a] : d[a], bc = e[b], bs = N.Ky[s][k] < 0 ? -f_[b] : f_[b];
          q.fr[k * k1 + i] = ac * bc - as * bs, q.fi[k * k1 + i] = as * bc + ac * bs;
        }
      }
      Rs pr(q.nK * k1), pi(q.nK * k1);
      gemm(q.nK, m, q.fr.data(), k1, q.Zt.data(), k1, pr.data(), k1, k1), gemm(q.nK, m, q.fi.data(), k1, q.Zt.data(), k1, pi.data(), k1, k1);
      for (int k = 0; k < q.nK; k++) { // from cosines and sines to exponentials: 0, +k, -k
        const R *a = &pr[k * k1], *b = &pi[k * k1];
        R *re = &q.Pr[k * k1], *im = &q.Pi[k * k1];
        re[0] = a[0], im[0] = b[0];
        for (int j = 1; j <= nk; j++) re[j] = (a[j] + b[nk + j]) / 2, im[j] = (b[j] - a[nk + j]) / 2, re[nk + j] = (a[j] - b[nk + j]) / 2, im[nk + j] = (b[j] + a[nk + j]) / 2;
      }
      for (int j = 0; j < m; j++) q.Er[j] = q.Zr[j], q.Ei[j] = 0;
      for (int k = 1; k <= nk; k++)
        for (int j = 0; j < m; j++) {
          R a = q.Zr[k * k1 + j] / 2, b = q.Zr[(nk + k) * k1 + j] / 2;
          q.Er[k * k1 + j] = q.Er[(nk + k) * k1 + j] = a, q.Ei[k * k1 + j] = -b, q.Ei[(nk + k) * k1 + j] = b;
        }
      for (int a = 0; a < 2; a++) { // gradient of a replaced wave: i K f - f W^T
        gemm(q.nK, m, q.fr.data(), k1, q.Wt[a].data(), k1, q.Rr[a].data(), k1, k1), gemm(q.nK, m, q.fi.data(), k1, q.Wt[a].data(), k1, q.Ri[a].data(), k1, k1);
        for (int k = 0; k < q.nK; k++) {
          R kk = g_ * (a ? N.Ky[s][k] : N.Kx[s][k]);
          for (int j = 0; j < m; j++) q.Rr[a][k * k1 + j] = -kk * q.fi[k * k1 + j] - q.Rr[a][k * k1 + j], q.Ri[a][k * k1 + j] = kk * q.fr[k * k1 + j] - q.Ri[a][k * k1 + j];
        }
      }
      for (size_t e_ = 0; e_ < q.pairs.size(); e_++) {
        int K_ = q.pairs[e_] / m, k = q.pairs[e_] % m;
        const R *er = &q.Er[k * k1], *ei = &q.Ei[k * k1];
        R *br = &q.Br[e_ * q.s2], *bi = &q.Bi[e_ * q.s2];
        const R *r0 = &q.Rr[0][K_ * k1], *i0 = &q.Ri[0][K_ * k1], *r1 = &q.Rr[1][K_ * k1], *i1 = &q.Ri[1][K_ * k1];
#pragma GCC ivdep
        for (int j = 0; j < m; j++) br[j] = r0[j] * er[j] - i0[j] * ei[j], bi[j] = r0[j] * ei[j] + i0[j] * er[j], br[m + j] = r1[j] * er[j] - i1[j] * ei[j], bi[m + j] = r1[j] * ei[j] + i1[j] * er[j];
      }
      std::fill(q.Tr.begin(), q.Tr.end(), R(0)), std::fill(q.Ti.begin(), q.Ti.end(), R(0));
    }
    // members: the value, the other spin's amplitude for each replacement, and the up gradients for each pair of down waves
    Spin &u = sp[0], &d = sp[1];
    double O = 0;
    std::fill(Qr.begin(), Qr.end(), R(0)), std::fill(Qi.begin(), Qi.end(), R(0));
    for (int c = 0; c < N.ncl; c++) {
      const R t = 2 * p[N.cl + c];
      double sum = 0;
      for (int e = N.first[c]; e < N.first[c + 1]; e++) {
        const int *k = &N.mem[4 * e], a = k[0] * u.s1 + k[1], b = k[2] * d.s1 + k[3];
        R ar = u.Pr[a], ai = u.Pi[a], br = d.Pr[b], bi = d.Pi[b];
        sum += ar * br - ai * bi;
        u.Tr[a] += t * br, u.Ti[a] += t * bi, d.Tr[b] += t * ar, d.Ti[b] += t * ai;
        axpy(u.s2, t, &u.Br[pu[e] * u.s2], &Qr[pd[e] * u.s2]), axpy(u.s2, t, &u.Bi[pu[e] * u.s2], &Qi[pd[e] * u.s2]);
      }
      O += t * sum;
    }
    if (N.nb) { // all lifts by the law: products of two past densities
      const int nb = N.nb, nq = N.nq;
      for (int s = 0; s < 2; s++) {
        Spin &q = sp[s];
        const int m = q.m, *e = N.law[s].data();
        const double *w = N.lw[s].data();
        std::fill(past[s].begin(), past[s].end(), R(0)), std::fill(dAr[s].begin(), dAr[s].end(), R(0)), std::fill(dAi[s].begin(), dAi[s].end(), R(0));
        Rs br(q.s2), bi(q.s2);
        for (size_t k = 0; k < N.law[s].size() / 4; k++, e += 4, w += nb) {
          const int a = e[0] * q.s1, c = a + e[1];
          const R *er = &q.Er[e[1] * q.s1], *ei = &q.Ei[e[1] * q.s1], *r0 = &q.Rr[0][a], *i0 = &q.Ri[0][a], *r1 = &q.Rr[1][a], *i1 = &q.Ri[1][a];
#pragma GCC ivdep
          for (int j = 0; j < m; j++) br[j] = r0[j] * er[j] - i0[j] * ei[j], bi[j] = r0[j] * ei[j] + i0[j] * er[j], br[m + j] = r1[j] * er[j] - i1[j] * ei[j], bi[m + j] = r1[j] * ei[j] + i1[j] * er[j];
          for (int t = 0; t < nb; t++) {
            const int o = t * nq + e[2];
            past[s][2 * o] += R(w[t]) * q.Pr[c], past[s][2 * o + 1] += R(w[t] * e[3]) * q.Pi[c];
            axpy(q.s2, R(w[t]), br.data(), &dAr[s][o * q.s2]), axpy(q.s2, R(w[t] * e[3]), bi.data(), &dAi[s][o * q.s2]);
          }
        }
      }
      for (int o = 0; o < nb * nq; o++) O += double(Fl[o]) * (past[0][2 * o] * past[1][2 * o] + past[0][2 * o + 1] * past[1][2 * o + 1]);
      for (int s = 0; s < 2; s++) {
        Spin &q = sp[s];
        const int *e = N.law[s].data();
        const double *w = N.lw[s].data();
        for (size_t k = 0; k < N.law[s].size() / 4; k++, e += 4, w += nb)
          for (int t = 0; t < nb; t++) {
            const int o = t * nq + e[2], c = e[0] * q.s1 + e[1];
            q.Tr[c] += R(w[t]) * Fl[o] * past[1 - s][2 * o], q.Ti[c] -= R(w[t] * e[3]) * Fl[o] * past[1 - s][2 * o + 1];
          }
      }
    }
    for (int s = 0; s < 2; s++) {
      Spin &q = sp[s];
      const int m = q.m, lo = q.lo, k1 = q.s1, kp = pad(q.nK);
      gemm(q.nK, m, q.Tr.data(), k1, q.Er.data(), k1, q.Vr.data(), k1, k1), gemm(q.nK, m, q.Ti.data(), k1, q.Er.data(), k1, q.Vi.data(), k1, k1);
      Rs t1_(q.nK * k1), t2_(q.nK * k1);
      gemm(q.nK, m, q.Ti.data(), k1, q.Ei.data(), k1, t1_.data(), k1, k1), gemm(q.nK, m, q.Tr.data(), k1, q.Ei.data(), k1, t2_.data(), k1, k1);
      for (size_t k = 0; k < t1_.size(); k++) q.Vr[k] -= t1_[k], q.Vi[k] += t2_[k];
      for (int a = 0; a < 2; a++) { // real part of sum over empty waves of the replaced gradients
        Rs o(m * k1);
        for (int k = 0; k < q.nK; k++)
          for (int j = 0; j < m; j++) q.Rt[j * kp + k] = q.Rr[a][k * k1 + j];
        gemm(m, q.nK, q.Rt.data(), kp, q.Vr.data(), k1, q.S1[a].data(), k1, k1);
        for (int k = 0; k < q.nK; k++)
          for (int j = 0; j < m; j++) q.Rt[j * kp + k] = q.Ri[a][k * k1 + j];
        gemm(m, q.nK, q.Rt.data(), kp, q.Vi.data(), k1, o.data(), k1, k1);
        for (size_t k = 0; k < o.size(); k++) q.S1[a][k] -= o[k];
        for (int i = 0; i < m; i++) gY[2 * (lo + i) + a] += q.S1[a][i * k1 + i];
      }
      for (int i = 0; i < m; i++) {
        const R *gx_ = &G[2 * (lo + i) * DS + 2 * lo], *gy_ = gx_ + DS, *s0 = &q.S1[0][i * k1], *s1 = &q.S1[1][i * k1], *w0 = &q.Wt[0][i * k1], *w1 = &q.Wt[1][i * k1];
        double r = 0;
        for (int j = 0; j < m; j++) r += s0[j] * (gx_[2 * j] * w0[j] + gx_[2 * j + 1] * w1[j]) + s1[j] * (gy_[2 * j] * w0[j] + gy_[2 * j + 1] * w1[j]);
        lap -= 2 * r;
      }
      for (int a = 0; a < 3; a++) {
        gemm(q.nK, m, q.fr.data(), k1, q.X2t[a].data(), k1, t1_.data(), k1, k1), gemm(q.nK, m, q.fi.data(), k1, q.X2t[a].data(), k1, t2_.data(), k1, k1);
        vector<double> r(m, 0.);
        for (int k = 0; k < q.nK; k++) {
          R kx = g_ * N.Kx[s][k], ky = g_ * N.Ky[s][k], kk = a == 0 ? kx * kx : a == 1 ? kx * ky : ky * ky;
          for (int j = 0; j < m; j++) r[j] += (-kk * q.fr[k * k1 + j] - t1_[k * k1 + j]) * q.Vr[k * k1 + j] - (-kk * q.fi[k * k1 + j] - t2_[k * k1 + j]) * q.Vi[k * k1 + j];
        }
        for (int j = 0; j < m; j++) {
          int e = 2 * (lo + j);
          lap += r[j] * (a == 0 ? G[e * DS + e] : a == 1 ? 2 * G[e * DS + e + 1] : G[(e + 1) * DS + e + 1]);
        }
      }
    }
    // both electrons at once: gradients in the order x of all electrons, then y
    const int nu = u.m, nd = d.m, np_ = d.pairs.size();
    for (int i = 0; i < nu; i++)
      for (int a = 0; a < 2; a++)
        for (int j = 0; j < nd; j++)
          for (int b = 0; b < 2; b++) T1[(a * nu + i) * d.s2 + b * nd + j] = G[(2 * i + a) * DS + 2 * (nu + j) + b];
    gemm(np_, 2 * nu, Qr.data(), u.s2, T1.data(), d.s2, Yr.data(), d.s2, d.s2), gemm(np_, 2 * nu, Qi.data(), u.s2, T1.data(), d.s2, Yi.data(), d.s2, d.s2);
    double r = 0;
    for (int e = 0; e < np_; e++) r += dot(d.s2, &Yr[e * d.s2], &d.Br[e * d.s2]) - dot(d.s2, &Yi[e * d.s2], &d.Bi[e * d.s2]);
    if (N.nb) {
      const int no = N.nb * N.nq;
      gemm(no, 2 * nu, dAr[0].data(), u.s2, T1.data(), d.s2, Lr.data(), d.s2, d.s2), gemm(no, 2 * nu, dAi[0].data(), u.s2, T1.data(), d.s2, Li.data(), d.s2, d.s2);
      for (int o = 0; o < no; o++) r += Fl[o] * (dot(d.s2, &Lr[o * d.s2], &dAr[1][o * d.s2]) + dot(d.s2, &Li[o * d.s2], &dAi[1][o * d.s2]));
    }
    lap += 2 * r;
    return O;
  }
