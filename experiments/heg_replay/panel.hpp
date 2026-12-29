// Specialization for the fixed odd sizes of the fcc replay. ld is a multiple of 8.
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
