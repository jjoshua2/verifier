// SPDX-License-Identifier: Apache-2.0
// Entry points of the kernel for the 2D iterated-backflow state form, see wave.hpp. Called from ../pair2d.py. Prepared by an AI system.
// This folder comes from research/heg2d-ladder/claude-pair-motion/train of jjoshua2/open-problems, 6d7eb07f0cf95efee78fc71d1397a9fcdfdde990:
// energy.hpp and bracket.hpp are unchanged, wave.hpp has the compensated sum of audit/heg-reference/compensated.patch (research-index of
// that repository, by Codex), and this file lost the trainer's sampler and the crystals.
#include <immintrin.h>
#include <omp.h>
#include <cstdint>
#include "energy.hpp"

// tails of the pair functions fall below the smallest normal numbers, which makes a processor crawl: they count as zero inside the loops
struct Flush {
  unsigned old = _mm_getcsr();
  Flush() { _mm_setcsr(old | 0x8040); }
  ~Flush() { _mm_setcsr(old); }
};

extern "C" {
// dims: n nup K As Av At Mv Mt Mx H nl npw ncl spin nG; G: waves (2 nG, per rs) and their shells gi; occ[s]: pairs of integers; lifts: empty waves of
// both spins, members (4 integers each, sorted by class) and the first member of every class
Net *net_new(const int *d, double L, double rs, const double *G, const int *gi, const int *occ_u, const int *occ_d, int nKu, const int *Ku, int nKd, const int *Kd, int nm, const int *mem, const int *first) {
  Net *N = new Net();
  N->n = d[0], N->nup = d[1], N->K = d[2], N->As = d[3], N->Av = d[4], N->At = d[5], N->Mv = d[6], N->Mt = d[7], N->Mx = d[8], N->H = d[9], N->nl = d[10], N->npw = d[11], N->ncl = d[12], N->spin = d[13];
  N->L = L, N->rs = rs;
  N->G.assign(G, G + 2 * d[14]), N->Gd.assign(G, G + 2 * d[14]), N->gi.assign(gi, gi + d[14]);
  auto split = [](int k, const int *q, vector<int> &x, vector<int> &y) {
    for (int i = 0; i < k; i++) x.push_back(q[2 * i]), y.push_back(q[2 * i + 1]);
  };
  split((N->nup - 1) / 2, occ_u, N->kx[0], N->ky[0]);
  if (N->n > N->nup) split((N->n - N->nup - 1) / 2, occ_d, N->kx[1], N->ky[1]);
  split(nKu, Ku, N->Kx[0], N->Ky[0]), split(nKd, Kd, N->Kx[1], N->Ky[1]);
  N->mem.assign(mem, mem + 4 * nm), N->first.assign(first, first + std::max(0, N->ncl) + 1);
  N->layout();
  return N;
}
// the law of all lifts: nr[s] lifts of one electron (4 integers each, both spins one after the other), weights (nb each), shapes (ns x nq)
void net_law(Net *N, int nb, int ns, int nq, const int *nr, const int *e, const double *w, const double *lq) {
  N->nb = nb, N->ns = ns, N->nq = nq;
  for (int s = 0; s < 2; e += 4 * nr[s], w += nb * nr[s], s++) N->law[s].assign(e, e + 4 * nr[s]), N->lw[s].assign(w, w + nb * nr[s]);
  N->lq.assign(lq, lq + ns * nq);
  N->layout();
}
void net_free(Net *N) { delete N; }
int net_size(const Net *N) { return N->np; }

// x: walkers x 2n in bohr. level 0: la, sg; 1: also g (per bohr); 2: also o (walkers x numbers)
void net_run(Net *N, const Re *p, long nw, const double *x, int level, double *la, double *sg, double *g, Re *o) {
  N->p.assign(p, p + N->np);
  const int D = 2 * N->n;
#pragma omp parallel
  {
    Flush zero;
    Wave w(*N);
#pragma omp for schedule(dynamic, 1)
    for (long b = 0; b < (nw + VL - 1) / VL; b++) {
      for (int i = 0; i < D; i++)
        for (int k = 0; k < VL; k++) w.X[i][k] = x[std::min(b * VL + k, nw - 1) * D + i] / N->rs;
      w.run(level);
      for (int k = 0; k < VL && b * VL + k < nw; k++) {
        long r = b * VL + k;
        la[r] = w.la[k], sg[r] = w.sg[k];
        if (level > 0)
          for (int i = 0; i < D; i++) g[r * D + i] = w.gx[i][k] / N->rs;
        if (level > 1)
          for (int i = 0; i < N->np; i++) o[r * N->np + i] = w.gp[i][k];
      }
    }
  }
}

// local energies in double precision for everything but the pair functions and the products of derivatives (type REAL). out: walkers x (energy,
// log|psi|, sign, -lap ln|psi| / 2, -|grad ln|psi||^2 / 2). ew: alpha, zero, madelung; waves g (2 per wave) with weights w
void net_energy(Net *N, const double *p, long nw, const double *x, const double *ew, int ng, const double *g, const double *w, double *out) {
  Ewald E;
  E.L = N->L * N->rs, E.alpha = ew[0], E.zero = ew[1], E.madelung = ew[2], E.g.assign(g, g + 2 * ng), E.w.assign(w, w + ng);
  Weights H(*N, p);
  const int D = 2 * N->n;
#pragma omp parallel
  {
    Flush zero;
    Local q(*N, H, E, p);
#pragma omp for schedule(dynamic, 4)
    for (long k = 0; k < nw; k++) {
      q.run(x + k * D);
      double *o = out + 5 * k;
      o[0] = q.energy, o[1] = q.logpsi, o[2] = q.sign, o[3] = q.kinetic_l, o[4] = q.kinetic_g;
    }
  }
}
}
