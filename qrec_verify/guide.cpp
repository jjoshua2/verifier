// Reversible exchange proposals for a positive determinant guide.
// Block inverse algebra adapted from jjoshua2/open-problems f6b0b5d,
// research/x-j1j2-sq196-frust/{code/pair.cpp,transfer/full/host.cpp}.
// The verifier independently evaluates the true target at both endpoints.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
using std::vector;
namespace {
struct Lat { int N, n; const double *f; };
struct State {
  const Lat &L; int N, n; vector<int> spin, slot, up, dn; vector<double> M, w, z; double lg; int sg;
  State(const Lat &l) : L(l), N(l.N), n(l.n), spin(N), slot(N), up(n), dn(n), M(size_t(N) * N), w(2 * N), z(2 * N) {}
  double *blk(int q) { return &M[size_t(2 * slot[q]) * N]; } const double *blk(int q) const { return &M[size_t(2 * slot[q]) * N]; }
  double ratio(int p, int q) const { const double *m = blk(q) + 2 * slot[p]; return -(m[0] * m[N + 1] - m[1] * m[N]); }
  template<int dim> void swap(int i, int j) {
    constexpr int N=dim, n=dim/2;
    double *mj = blk(j); int ci = 2 * slot[i], sj = slot[j], si = slot[i]; double q0 = mj[ci], q1 = mj[ci + 1], q2 = mj[N + ci], q3 = mj[N + ci + 1], d = 1 / (q0 * q3 - q1 * q2), i0 = q3 * d, i1 = -q1 * d, i2 = -q2 * d, i3 = q0 * d; double de = q0 * q3 - q1 * q2; lg += std::log(std::fabs(de)); if (-de < 0) sg = -sg;
    double *u = w.data(), *v = z.data(); for (int k = 0; k < N; k++) { u[k] = i0 * mj[k] + i1 * mj[N + k]; v[k] = i2 * mj[k] + i3 * mj[N + k]; }   // Q^-1 M(j, .)
    for (int s = 0; s < n; s++) if (s != sj) for (int k = 0; k < 2; k++) { double *m = &M[size_t(2 * s + k) * N], a = m[ci], b = m[ci + 1]; for (int c = 0; c < N; c++) m[c] -= a * u[c] + b * v[c]; m[ci] = a * i0 + b * i2; m[ci + 1] = -(a * i1 + b * i3); }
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
    alignas(64) double D[n][n], A[n][n], B[n][n];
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
        for(int i=k+1;i<n;i++) if(std::abs(D[i][k])>std::abs(D[p][k])) p=i;
        if(p!=k) {
            std::swap(order[k],order[p]); s.sg=-s.sg;
            for(int j=0;j<n;j++) std::swap(D[k][j],D[p][j]);
        }
        double r=D[k][k];
        s.lg+=std::log(std::abs(r));
        if(r<0) s.sg=-s.sg;
        double b=1./r;
        D[k][k]=1.;
        for(int j=0;j<n;j++) D[k][j]*=b;
        for(int i=0;i<n;i++) if(i!=k) {
            double v=D[i][k];
            D[i][k]=0.;
            #pragma omp simd
            for(int j=0;j<n;j++) D[i][j]-=v*D[k][j];
        }
    }
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) B[i][order[j]]=D[i][j];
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
        double *m=s.M.data()+2*i*N;
        for(int j=0;j<n;j++) {
            m[2*j]=X[j]; m[2*j+1]=V[j];
            m[N+2*j]=-B[i][j]; m[N+2*j+1]=Y[j];
        }
    }
}


template<int N> void build(State &s) {
    int a=0,b=0;
    for(int i=0;i<N;i++){
        if(s.spin[i]>0){s.up[a]=i; s.slot[i]=a++;}
        else {s.dn[b]=i; s.slot[i]=b++;}
    }
    make_blocks<N/2>(s);
}

// Independent LU log determinant. Use on every endpoint and random interior probes.
template<int N> double dense(const State& s){
    constexpr int n=N/2;
    int u[n],d[n],a=0,b=0;
    for(int i=0;i<N;i++) {
        if(s.spin[i]>0) u[a++]=i;
        else d[b++]=i;
    }
    alignas(64) double D[n][n];
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) D[i][j]=s.L.f[N*u[i]+d[j]];
    double out=0;
    for(int k=0;k<n;k++) {
        int p=k;
        for(int i=k+1;i<n;i++) if(std::abs(D[i][k])>std::abs(D[p][k]))p=i;
        if(p!=k) for(int j=k;j<n;j++) std::swap(D[k][j],D[p][j]);
        double pivot=D[k][k];
        out+=std::log(std::abs(pivot));
        for(int i=k+1;i<n;i++){
            double w=D[i][k]/pivot;
            #pragma omp simd
            for(int j=k+1;j<n;j++) D[i][j]-=w*D[k][j];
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
    if((n!=8 && n!=16 && n!=64 && n!=96 && n!=196)||count<1||m<1) return 7;
    Graph graph{m,edges};
    bool used[MaxSites][MaxSites]={};
    for(int k=0;k<m;k++){
        int i=edges[2*k],j=edges[2*k+1];
        if(i<0||i>=n||j<0||j>=n||i==j||used[i][j]) return 8;
        used[i][j]=used[j][i]=true;
        graph.add(i,j); graph.add(j,i);
    }
    const Lat lat{n,n/2,f};
    auto run=n==8?one<8>:n==16?one<16>:n==64?one<64>:n==96?one<96>:one<196>;
    int err=0;
    #pragma omp parallel if(count>=32) reduction(max:err)
    {
        State s(lat);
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
