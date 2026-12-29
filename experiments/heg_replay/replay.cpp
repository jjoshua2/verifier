// Included after the pinned sjb.cpp with signed LU instrumentation. Diagnostic only.
static bool finite_bits(double d) {
    uint64_t bits;
    memcpy(&bits, &d, sizeof bits);
    return ((bits >> 52) & 2047) != 2047;
}

// 0 rebuild, 1 incremental, 2 incremental checked against a fresh reference at each proposal.
extern "C" void replay(int nw, double *R, int moves, double step, int mode, double *out) {
    const int n = S.n;
    #pragma omp parallel
    {
        ftz();
        F a, b, ref;
        #pragma omp for schedule(dynamic,1)
        for (int k = 0; k < nw; ++k) {
            F *cur = &a, *tmp = &b;
            std::mt19937_64 rng(20261229ULL * 1000003 + k);
            std::normal_distribution<double> normal;
            std::uniform_real_distribution<double> uniform;
            double *r = R + k*3*n, *s = out + k*9;
            double lp = value(r, *cur);
            int age = 0;
            for (int t = 0; t < moves; ++t) {
                int e = int(uniform(rng)*n);
                double q[3], old[3], *x = r + 3*e;
                memcpy(old, x, 24);
                for (int j = 0; j < 3; ++j) q[j] = x[j] + step*normal(rng);
                wrap3(q);
                double u = std::log(uniform(rng));
                double fresh = mode == 2 ? value(r, ref) : lp;
                memcpy(x, q, 24);
                double next = mode ? move1(*cur, *tmp, e, q) : value(r, *tmp);
                int sg = parity;
                bool accept = u < 2*(next-lp);
                if (mode == 2) {
                    double check = value(r, ref);
                    s[2] += parity != sg;
                    s[3] += accept != (u < 2*(check-fresh));
                    s[4] = std::max(s[4], std::abs(next-check));
                    s[5] = std::max(s[5], std::abs(lp-fresh));
                    s[6] += !finite_bits(next+lp+check+fresh);
                }
                s[7] += e >= S.m;
                if (!accept) {
                    memcpy(x, old, 24);
                    continue;
                }
                s[0]++;
                std::swap(cur, tmp);
                lp = next;
                if (++age == 100) {
                    lp = value(r, *cur);
                    age = 0;
                    s[1]++;
                }
            }
            s[8] = value(r, *cur);
        }
    }
}

// Independent signed three-point kinetics. No accumulated changes across axes.
// 0 rebuild, 1 incremental, 2 incremental with a matched zero displacement.
extern "C" void stencil(int nw, const double *R, double h, int mode, double *out, double *ratios) {
    const int n = S.n;
    #pragma omp parallel
    {
        ftz();
        F base, tmp;
        #pragma omp for schedule(dynamic,1)
        for (int k = 0; k < nw; ++k) {
            const double *r = R + k*3*n;
            V x(r, r+3*n);
            double *s = out + 4*k;
            double lp = value(r, base);
            s[0] = lp;
            s[1] = parity;
            long double lap = 0;
            for (int i = 0; i < n; ++i) {
                double center = mode == 2 ? move1(base, tmp, i, r+3*i) : lp;
                for (int d = 3*i; d < 3*i+3; ++d) {
                    for (int side : {-1,1}) {
                        x[d] = r[d] + side*h;
                        double p = mode ? move1(base, tmp, i, x.data()+3*i) : value(x.data(), tmp);
                        x[d] = r[d];
                        bool flip = parity != s[1];
                        s[2] += flip;
                        double delta = std::expm1(p-center);
                        double v = flip ? -2-delta : delta;
                        ratios[6*n*k + 2*d + (side>0)] = v;
                        lap += v;
                    }
                }
            }
            s[3] = -0.5L*lap/(h*h);
        }
    }
}

// The independent energy path needs the first derivative and V but never the analytic Laplacian.
extern "C" void gradient_potential(int nw, const double *R, double *out) {
    #pragma omp parallel
    {
        ftz();
        W w;
        V g(3*S.n);
        #pragma omp for schedule(dynamic,1)
        for (int k = 0; k < nw; ++k) {
            const double *x = R+k*3*S.n;
            double *s = out+3*k;
            s[0] = core(x, g.data(), w);
            s[1] = potential(x, w);
            s[2] = 0;
            for (double v : g) s[2] += 0.5*v*v;
        }
    }
}
