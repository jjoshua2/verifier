// Fixed-configuration diagnostic for the archived square BCS solver. No sampling.
// Compile against the pinned code/pair.cpp. All neighbours are rebuilt from scratch.
#include "pair.cpp"

extern "C" void exchanges(int N, int nb, const int *bi, const int *bj, const double *J,
                          const double *f, const int *ptr, const int *idx, const double *tw,
                          const int *x, const int *ij, int count, double *out) {
    Lat L{N, N/2, nb, bi, bj, J, f};
    Near nr{ptr, idx};
    Par2 target{tw[0], tw[1], tw[2], tw[3], tw[4], 0., tw[7]};
    Par guide{tw[5], tw[1], tw[2], 2.};
    State parent(L);
    parent.set(x);
    #pragma omp parallel for
    for (int t = 0; t < count; t++) {
        int i = ij[2*t], j = ij[2*t+1];  // up, down or (0,0) for the reference
        vector<int> y(x, x+N);
        std::swap(y[i], y[j]);
        State next(L);
        next.set(y.data());
        vector<double> h(nb);
        auto o = obs2(next, nr, h);
        // Converting from sorted up and down indices to site order contributes (-1)^(j-i).
        double r = std::exp(next.lg - parent.lg) * next.sg * parent.sg * ((i+j)%2 ? -1 : 1);
        double *v = out + 6*t;
        v[0] = r;
        v[1] = guide.F({o.E,o.R});
        v[2] = target.F(o);
        v[3] = i==j ? 1. : parent.ratio(i,j);
        v[4] = v[1];
        v[5] = v[2];
        if (i!=j) {
            next.assign(parent);
            next.swap(i,j);
            v[4] = guide.F(parent.elx(i,j));
            v[5] = target.F(obs2(next,nr,h));
        }
    }
}
