// Reversible exchange proposals for a positive determinant guide.
// Block inverse algebra adapted from jjoshua2/open-problems f6b0b5d,
// research/x-j1j2-sq196-frust/{code/pair.cpp,transfer/full/host.cpp}.
// The six-row product for 196 sites follows transfer/entry/square.cpp
// in that same frozen tree. It only reads the guide, never the full state.
// The verifier independently evaluates the true target at both endpoints.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
using std::vector;
namespace {
// Use the native vector width on AVX2 targets. A 64-byte return value
// there can force the compiler to emulate every lane of the row products.
#if defined(__AVX2__) && !defined(__AVX512F__)
constexpr int lanes=4;
#else
constexpr int lanes=8;
#endif
static_assert(8 % lanes == 0);
struct Lat { int N, n; const double *f; };
// For 196 sites an accepted exchange changes a pair of pivot rows. Its
// effect on every OTHER row depends only on that row and on the two
// normalized pivot rows at acceptance. Retain those two vectors until
// the row is requested, then apply the identical operations in order.
// There are at most 196 accepts before a rebuild or a dense endpoint.
struct alignas(64) Exchange {
    static constexpr int sites = 196;
    static constexpr int stride = (sites+7)/8*8;
    double u[stride], v[stride];
    double i0, i1, i2, i3;
    int ci;
};

struct State {
  // Round the block stride to whole groups of eight doubles. The four
  // extra lanes for N=108 and N=196 are scratch. No spin or slot indexes them.
  const Lat &L; int N, n, pitch; vector<int> spin, slot, up, dn; vector<double> M, w, z; double lg; int sg;
  vector<Exchange> history;
  int cursor[Exchange::sites/2], used;
  void reset_history() {
    used = 0;
    std::fill_n(cursor, Exchange::sites/2, 0);
  }
  void catch_up(int j) {
    constexpr int width = Exchange::stride;
    const int row = slot[j];
    double *mj = blk(j);
    for (int t = cursor[row]; t < used; ++t) {
      const Exchange &e = history[t];
      const int ci = e.ci;
      // Reuse the two pivot vectors for both rows of this slot.
      double *m0=mj, *m1=mj+width;
      const double a=m0[ci], b=m0[ci+1], c=m1[ci], d=m1[ci+1];
      #pragma omp simd
      for (int q=0;q<width;q++) {
          m0[q] -= a*e.u[q] + b*e.v[q];
          m1[q] -= c*e.u[q] + d*e.v[q];
      }
      m0[ci] = a*e.i0 + b*e.i2;
      m0[ci+1] = -(a*e.i1 + b*e.i3);
      m1[ci] = c*e.i0 + d*e.i2;
      m1[ci+1] = -(c*e.i1 + d*e.i3);
    }
    cursor[row] = used;
  }
  State(const Lat &l) : L(l), N(l.N), n(l.n), pitch((N+7)/8*8), spin(N), slot(N), up(n), dn(n), M(size_t(N) * pitch), w(pitch), z(pitch) {}
  double *blk(int q) { return &M[size_t(2 * slot[q]) * pitch]; } const double *blk(int q) const { return &M[size_t(2 * slot[q]) * pitch]; }
  double ratio(int p, int q) const { const double *m = blk(q) + 2 * slot[p]; return -(m[0] * m[pitch + 1] - m[1] * m[pitch]); }
  template<int dim> void swap(int i, int j) {
    constexpr int N=(dim+7)/8*8, n=dim/2;
    double *mj = blk(j); int ci = 2 * slot[i], sj = slot[j], si = slot[i]; double q0 = mj[ci], q1 = mj[ci + 1], q2 = mj[N + ci], q3 = mj[N + ci + 1], d = 1 / (q0 * q3 - q1 * q2), i0 = q3 * d, i1 = -q1 * d, i2 = -q2 * d, i3 = q0 * d; double de = q0 * q3 - q1 * q2; lg += std::log(std::fabs(de)); if (-de < 0) sg = -sg;
    double *__restrict__ u = w.data(), *__restrict__ v = z.data(); for (int k = 0; k < N; k++) { u[k] = i0 * mj[k] + i1 * mj[N + k]; v[k] = i2 * mj[k] + i3 * mj[N + k]; }   // Q^-1 M(j, .)
    if constexpr (dim == Exchange::sites) {
      Exchange &e = history[used++];
      std::copy_n(u, N, e.u);
      std::copy_n(v, N, e.v);
      e.ci = ci;
      e.i0 = i0; e.i1 = i1; e.i2 = i2; e.i3 = i3;
      // The pivot is installed directly below. This cursor belongs
      // to the storage slot, even as its occupant changes.
      cursor[sj] = used;
    } else {
      for (int s = 0; s < n; s++) if (s != sj) for (int k = 0; k < 2; k++) {
        double *m = &M[size_t(2 * s + k) * N], a = m[ci], b = m[ci + 1];
        for (int c = 0; c < N; c++) m[c] -= a * u[c] + b * v[c];
        m[ci] = a * i0 + b * i2;
        m[ci + 1] = -(a * i1 + b * i3);
      }
    }
    for (int c = 0; c < N; c++) { mj[c] = -u[c]; mj[N + c] = v[c]; } mj[ci] = i0; mj[ci + 1] = -i1; mj[N + ci] = -i2; mj[N + ci + 1] = i3;
    up[si] = j; dn[sj] = i; slot[j] = si; slot[i] = sj; spin[i] = -1; spin[j] = 1;
  }
};
template<int n>
void make_blocks(State& s) {
    // In-place Gauss-Jordan inverse with partial pivoting. When rows are
    // permuted, undo the permutation on the inverse's columns using order.
    constexpr int N=2*n;
    const auto &f=s.L.f;
    constexpr int P = N == 196 ? (n+7)/8*8 : n;
    alignas(64) double D[n][P]{}, A[n][P]{}, B[n][P]{};
    int order[n];
    for(int i=0;i<n;i++) {
        order[i]=i;
        for(int j=0;j<n;j++) {
            D[i][j]=f[s.up[i]*N+s.dn[j]];
            A[i][j]=f[s.up[i]*N+s.up[j]];
        }
    }
    s.lg=0; s.sg=1;
    for(int k=0;k<n;k++) {
        int p=k;
        double largest=std::abs(D[k][k]);
        for(int i=k+1;i<n;i++) {
            const double v=std::abs(D[i][k]);
            if(v>largest) { largest=v; p=i; }
        }
        if(p!=k) {
            std::swap(order[k],order[p]); s.sg=-s.sg;
            for(int j=0;j<P;j++) std::swap(D[k][j],D[p][j]);
        }
        double r=D[k][k];
        s.lg+=std::log(std::abs(r));
        if(r<0) s.sg=-s.sg;
        double b=1./r;
        D[k][k]=1.;
        for(int j=0;j<P;j++) D[k][j]*=b;
        for(int i=0;i<n;i++) if(i!=k) {
            double v=D[i][k];
            D[i][k]=0.;
            #pragma omp simd
            for(int j=0;j<P;j++) D[i][j]-=v*D[k][j];
        }
    }
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) B[i][order[j]]=D[i][j];
    if constexpr (N == 196) {
        // Six rows of Fdd B, then six rows each of Fdu - X Fuu and B Fuu.
        // Keep a vector of FP64 columns in registers. The final partial row block
        // duplicates the last input row in scratch space, storing each output once.
        using Vec=double __attribute__((vector_size(lanes*sizeof(double))));
        auto load=[](const double *row) {
            Vec acc;
            __builtin_memcpy(&acc,row,sizeof(acc));
            return acc;
        };
        constexpr int R=6;
        alignas(64) double S[R][P]{},X[R][P]{},V[R][P]{},Y[R][P]{};
        for(int i=0;i<n;i+=R){
            int ids[R];
            for(int r=0;r<R;r++) {
                ids[r]=std::min(i+r,n-1);
                const double *row=f+s.dn[ids[r]]*N;
                for(int j=0;j<n;j++) {
                    V[r][j]=row[s.up[j]];
                    S[r][j]=row[s.dn[j]];
                }
            }
            for(int c=0;c<P;c+=lanes) {
                Vec v[R]{};
                for(int k=0;k<n;k++) {
                    Vec t=load(&B[k][c]);
                    #pragma GCC unroll 8
                    for(int r=0;r<R;r++) v[r]+=S[r][k]*t;
                }
                for(int r=0;r<R;r++) __builtin_memcpy(X[r]+c,&v[r],sizeof(Vec));
            }
            for(int c=0;c<P;c+=lanes) {
                Vec v[R]{},y[R]{};
                for(int r=0;r<R;r++) v[r]=load(&V[r][c]);
                for(int k=0;k<n;k++) {
                    Vec t=load(&A[k][c]);
                    #pragma GCC unroll 8
                    for(int r=0;r<R;r++) {
                        v[r]-=X[r][k]*t;
                        y[r]+=B[ids[r]][k]*t;
                    }
                }
                for(int r=0;r<R;r++) {
                    __builtin_memcpy(V[r]+c,&v[r],sizeof(Vec));
                    __builtin_memcpy(Y[r]+c,&y[r],sizeof(Vec));
                }
            }
            for(int r=0;r<R && i+r<n;r++) {
                constexpr int pitch=(N+7)/8*8;
                double *m=s.M.data()+2*(i+r)*pitch;
                for(int j=0;j<n;j++) {
                    m[2*j]=X[r][j]; m[2*j+1]=V[r][j];
                    m[pitch+2*j]=-B[i+r][j]; m[pitch+2*j+1]=Y[r][j];
                }
            }
        }
        return;
    }
    for(int i=0;i<n;i++){
        alignas(64) double X[n]={},V[n],Y[n]={};
        const double *row=f+s.dn[i]*N;
        for(int j=0;j<n;j++) V[j]=row[s.up[j]];
        for(int k=0;k<n;k++){
            double v=row[s.dn[k]];
            for(int j=0;j<n;j++) X[j]+=v*B[k][j];
        }
        for(int k=0;k<n;k++){
            double v=X[k],u=B[i][k];
            for(int j=0;j<n;j++) {
                V[j]-=v*A[k][j];
                Y[j]+=u*A[k][j];
            }
        }
        double *m=s.M.data()+2*i*s.pitch;
        for(int j=0;j<n;j++) {
            m[2*j]=X[j]; m[2*j+1]=V[j];
            m[s.pitch+2*j]=-B[i][j]; m[s.pitch+2*j+1]=Y[j];
        }
    }
}


template<int N> void build(State &s) {
    int a=0,b=0;
    for(int i=0;i<N;i++){
        if(s.spin[i]>0){s.up[a]=i; s.slot[i]=a++;}
        else {s.dn[b]=i; s.slot[i]=b++;}
    }
    if constexpr (N == Exchange::sites) s.reset_history();
    make_blocks<N/2>(s);
}

// Independent partial-pivot LU on the 98 by 98 spin submatrix.
// No inverse, ratio history or proposal data enters this calculation.
template<int n, int P>
double dense_panels(double (&D)[n][P]) {
    // Work on eight columns at a time. Store the panel by columns so
    // that pivot scans and division use consecutive memory. Permute
    // previously computed multipliers along with the remaining rows.
    constexpr int W=8;
    static_assert(P == ((n+W-1)/W)*W);
    double out=0.;
    alignas(64) double panel[W][P]{};
    for(int start=0;start<n;start+=W) {
        const int cols=std::min(W,n-start);
        // The final panel can include initialized scratch columns.
        for(int i=start;i<n;i++)
            for(int j=0;j<W;j++) panel[j][i]=D[i][start+j];
        for(int a=0;a<cols;a++) {
            const int k=start+a;
            int p=k;
            double largest=std::abs(panel[a][k]);
            for(int i=k+1;i<n;i++) {
                const double v=std::abs(panel[a][i]);
                if(v>largest) { largest=v; p=i; }
            }
            if(p!=k) {
                for(int j=0;j<W;j++) std::swap(panel[j][k],panel[j][p]);
                for(int j=start+W;j<P;j++) std::swap(D[k][j],D[p][j]);
            }
            const double pivot=panel[a][k];
            out+=std::log(std::abs(pivot));
            #pragma omp simd
            for(int i=k+1;i<n;i++) panel[a][i]/=pivot;
            for(int b=a+1;b<cols;b++) {
                const double w=panel[b][k];
                #pragma omp simd
                for(int i=k+1;i<n;i++) panel[b][i]-=panel[a][i]*w;
            }
            // Finish the pivot row in chronological order before it is read.
            for(int b=0;b<a;b++) {
                const double w=panel[b][k];
                #pragma omp simd
                for(int j=start+W;j<P;j++) D[k][j]-=w*D[start+b][j];
            }
        }
        // Apply all eight eliminations to each trailing vector in order.
        // A partial final panel has no trailing rows or columns.
        for(int i=start+W;i<n;i++) {
            for(int j=start+W;j<P;j+=lanes) {
                using Vec=double __attribute__((vector_size(lanes*sizeof(double))));
                Vec v;
                __builtin_memcpy(&v,&D[i][j],sizeof(Vec));
                #pragma GCC unroll 8
                for(int a=0;a<W;a++) {
                    Vec t;
                    __builtin_memcpy(&t,&D[start+a][j],sizeof(Vec));
                    v-=panel[a][i]*t;
                }
                __builtin_memcpy(&D[i][j],&v,sizeof(Vec));
            }
        }
    }
    return out;
}

// Independent LU log determinant. Use on every endpoint and random interior probes.
template<int N> double dense(const State& s){
    constexpr int n=N/2;
    int u[n],d[n],a=0,b=0;
    for(int i=0;i<N;i++) {
        if(s.spin[i]>0) u[a++]=i;
        else d[b++]=i;
    }
    constexpr int P = N == 196 ? (n+7)/8*8 : n;
    alignas(64) double D[n][P]{};
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) D[i][j]=s.L.f[N*u[i]+d[j]];
    if constexpr (N == 196) return dense_panels<n,P>(D);
    double out=0;
    for(int k=0;k<n;k++) {
        int p=k;
        for(int i=k+1;i<n;i++) if(std::abs(D[i][k])>std::abs(D[p][k]))p=i;
        if(p!=k) for(int j=k;j<P;j++) std::swap(D[k][j],D[p][j]);
        double pivot=D[k][k];
        out+=std::log(std::abs(pivot));
        for(int i=k+1;i<n;i++){
            double w=D[i][k]/pivot;
            #pragma omp simd
            for(int j=k+1;j<P;j++) D[i][j]-=w*D[k][j];
        }
    }
    return out;
}
constexpr int MaxSites = 196;
struct Graph {
    int m;
    const int *edges;
    int neighbors[MaxSites][MaxSites]={},degree[MaxSites]={};
    void add(int i,int j){ neighbors[i][degree[i]++]=j; }
    int count(const int *s) const{
        int v=0;
        for(int i=0;i<m;i++) v+=s[edges[i*2]]!=s[edges[i*2+1]];
        return v;
    }
    int delta(const int *s,int i,int j) const{
        int sum=0;
        for(int k=0;k<degree[i];k++) sum+=s[neighbors[i][k]];
        return sum*s[i]-s[i]*s[j]; // shared, opposite-spin edge stays hoppable
    }
};

template<int N> int one(State& s, const Graph& g, const int8_t *start, int8_t *output,
                      double beta, uint64_t seed, double *meta, int ref){
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> index(0,g.m-1);
    auto choose=[&](int &i,int &j){
        do {int k=2*index(rng);i=g.edges[k];j=g.edges[k+1];} while(s.spin[i]==s.spin[j]);
    };
    std::copy_n(start,N,s.spin.begin());
    int active=g.count(s.spin.data()), accepted=0, refreshes=0;
    if(active<=0) return 1;
    if(ref<0){ // direct exchange with the usual Hastings correction
        int i,j; choose(i,j);
        std::swap(s.spin[i],s.spin[j]);
        meta[0]=std::log(double(active)/g.count(s.spin.data()));
        std::copy_n(s.spin.begin(),N,output);
        return 0;
    }
    // A dense replay computes every proposal from the spin vector by LU.
    // It never uses the inverse, even after a move is accepted.
    if(!ref) {
        build<N>(s);
        if(!std::isfinite(s.lg)) return 2;
    }
    const double initial=dense<N>(s);
    if(!std::isfinite(initial)) return 2;
    s.lg=initial;
    double error=0;
    int probe=seed%N;
    for(int step=0;step<N;step++) {
        int i,j; choose(i,j);
        if(s.spin[i]<0) std::swap(i,j);
        int m=active+g.delta(s.spin.data(),i,j)+g.delta(s.spin.data(),j,i);
        if(m<=0) return 3;
        if constexpr (N == Exchange::sites) {
            if(!ref) s.catch_up(j);
        }
        double r=ref ? 1. : std::abs(s.ratio(i,j)), log_r=std::log(r);
        bool fresh=ref || !std::isfinite(r) || r<.01 || r>100.;
        double canonical=0.;
        if(fresh || step==probe) {
            std::swap(s.spin[i],s.spin[j]);
            double next=canonical=dense<N>(s);
            if(g.count(s.spin.data())!=m || !std::isfinite(next)) return 4;
            std::swap(s.spin[i],s.spin[j]);
            if(!fresh) error=std::max(error,std::abs(next-(s.lg+log_r)));
            log_r=next-s.lg;
        }
        double threshold=2*beta*log_r+std::log(double(active)/m);
        const double u=std::log((double(rng()>>12)+.5)*0x1.0p-52);
        if(!std::isfinite(threshold)) return 5;
        if(u<threshold){
            if(fresh){
                std::swap(s.spin[i],s.spin[j]);
                if(!ref) build<N>(s);
                s.lg=canonical;
                refreshes++;
            } else s.swap<N>(i,j);
            accepted++;active=m;
        }
    }
    double end=dense<N>(s);
    if(!std::isfinite(end)||!std::isfinite(s.lg)||g.count(s.spin.data())!=active) return 6;
    meta[0]=end-initial;
    meta[1]=accepted;
    meta[2]=std::max(error,std::abs(end-s.lg));
    meta[3]=refreshes;
    std::copy_n(s.spin.begin(),N,output);
    return 0;
}
}

extern "C" int proposals(int n,int count,int m,const int *edges,const double *f,const int8_t *start,
                         int8_t *output,const double *beta,const uint64_t *seeds,double *meta,int ref){
    if((n!=8 && n!=16 && n!=64 && n!=96 && n!=108 && n!=196)||count<1||m<1) return 7;
    Graph graph{m,edges};
    bool used[MaxSites][MaxSites]={};
    for(int k=0;k<m;k++){
        int i=edges[2*k],j=edges[2*k+1];
        if(i<0||i>=n||j<0||j>=n||i==j||used[i][j]) return 8;
        used[i][j]=used[j][i]=true;
        graph.add(i,j); graph.add(j,i);
    }
    const Lat lat{n,n/2,f};
    auto run=n==8?one<8>:n==16?one<16>:n==64?one<64>:n==96?one<96>:n==108?one<108>:one<196>;
    int err=0;
    #pragma omp parallel if(count>=32) reduction(max:err)
    {
        State s(lat);
        if(!ref && n == Exchange::sites) s.history.resize(n);
        #pragma omp for schedule(static)
        for(int i=0;i<count;i++) {
            int sum=0,bad=0;
            for(int j=0;j<n;j++){
                int v=start[i*n+j];
                bad|=(v!=1 && v!=-1);sum+=v;
            }
            if(bad || sum || !(beta[i]>0 && beta[i]<=1)){err=9;continue;}
            auto proposal=[&](int mode){
                return run(s,graph,start+i*n,output+i*n,beta[i],seeds[i],meta+6*i,mode);
            };
            int rc=proposal(ref);
            double *z=meta+6*i;
            // Rerun the whole proposal with the same random numbers when
            // the accumulated ratios disagree with independent LU. Never
            // discard a proposal or choose a different random seed.
            if(!ref && (rc || !std::isfinite(z[2]) || z[2]>1.e-8)){
                z[4]=1;
                z[5]=z[2];
                rc=proposal(1);
            }
            err=std::max(err,rc);
        }
    }
    return err;
}
