// Metropolis chains on a tabulated state of N <= 25 sites, the verifier's second spin sampler: random starts, burn sweeps, then n samples one sweep apart.
// tab TABLE N MODE(0 flips, 1 bond exchanges) CHAINS BURN SAMPLES REPEATS SEED OUT [THIN] ; TABLE = 2^N float64 log psi (-inf outside the sector). OUT = int32 [repeat][chain][sample] configurations, then the same shape: sweeps that changed the chain since the last sample
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
int main(int ac, char **av) {
    int N = atoi(av[2]), mode = atoi(av[3]), nc = atoi(av[4]), nb = atoi(av[5]), ns = atoi(av[6]), nr = atoi(av[7]); uint64_t seed = atoll(av[8]); int th = ac > 10 ? atoi(av[10]) : 1; int L = lround(sqrt(N));
    std::vector<double> t(1ull << N); FILE *h = fopen(av[1], "rb"); if (fread(t.data(), 8, t.size(), h) != t.size()) return 1; fclose(h); std::vector<int32_t> o((size_t)nr * nc * ns), moved((size_t)nr * nc * ns), b;
    for (int x = 0; x < L; x++) for (int y = 0; y < L; y++) { int i = x * L + y; b.push_back(1 << i | 1 << (((x + 1) % L) * L + y)); b.push_back(1 << i | 1 << (x * L + (y + 1) % L)); }
#pragma omp parallel for schedule(dynamic)
    for (int q = 0; q < nr * nc; q++) { std::mt19937_64 g(seed * 1000003ull + q); std::uniform_real_distribution<double> u; int s;
        do s = g() & ((1 << N) - 1); while (mode && __builtin_popcount(s) != N / 2);
        for (int k = 0; k < nb + ns; k++) { int c = s, w = 0; for (int j = 0; j < N * (k < nb ? 1 : th); j++) { if (j && j % N == 0) { w += c != s; c = s; } int m = mode ? b[g() % b.size()] : 1 << g() % N, p = s ^ m; if (mode && (__builtin_popcount(s & m) != 1)) continue; double d = 2 * (t[p] - t[s]); if (d >= 0 || u(g) < exp(d)) s = p; }
            w += c != s; if (k >= nb) { o[(size_t)q * ns + k - nb] = s; moved[(size_t)q * ns + k - nb] = w; } } }
    h = fopen(av[9], "wb"); fwrite(o.data(), 4, o.size(), h); fwrite(moved.data(), 4, moved.size(), h); fclose(h); }
