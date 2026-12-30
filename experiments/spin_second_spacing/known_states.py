# How often do 1,024 x 64 and 256 x 256 pass, on 16-site states whose energy is known from the full sum? known_states.py REPEATS (40 takes 6 minutes on 4 cores)
# first: g++ -O3 -march=native -fopenmp tab.cpp -o tab
import sys, subprocess, numpy as np, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from qrec_verify.stats import diagnose
N, L = 16, 4; S = np.arange(1 << N); z = 1. - 2 * ((S[:, None] >> np.arange(N)) & 1); site = lambda x, y: (x % L) * L + y % L
bonds = [(site(x, y), q) for x in range(L) for y in range(L) for q in (site(x + 1, y), site(x, y + 1))]
B = sum(z[:, i] * z[:, j] for i, j in bonds); M = z.sum(1); D = sum(z[:, site(x, y)] * z[:, site(x + 1, y + s)] for x in range(L) for y in range(L) for s in (1, -1)); stag = z @ np.array([(-1.) ** (x + y) for x in range(L) for y in range(L)])
def tfi(l, h=3.05): return -B - h * sum(np.exp(l[S ^ (1 << i)] - l) for i in range(N))
def heis(l):
    e = B / 4.
    for i, j in bonds:
        m = z[:, i] != z[:, j]; e = e - np.where(m, .5 * np.exp(np.where(m, l[S ^ (1 << i | 1 << j)] - np.where(np.isfinite(l), l, 0), -np.inf)), 0)
    return e                                                                                        # after the sublattice sign, so every exchange term is negative
lad = lambda k, b=0.: (k * B + b * M, 0, tfi)
def hs(j, c=0.): l = np.where(M == 0, -j * B + c * abs(stag), -np.inf); return l, 1, heis
def col(c, b): st = sum(z[:, site(x, y)] * (-1.) ** x for x in range(L) for y in range(L)); sr = sum(z[:, site(x, y)] * (-1.) ** y for x in range(L) for y in range(L)); return np.where(M == 0, np.maximum(c * abs(st) + b, c * abs(sr)), -np.inf), 1, heis   # two stripe patterns, unequal weights, exchanges must cross between them
states = {'Ising pair .10': lad(.10), 'Ising pair .16': lad(.16), 'Ising pair .20': lad(.20), 'Ising pair .24': lad(.24), 'Ising pair .28': lad(.28), 'Ising pair .32': lad(.32),
    'Ising stuck .45, tilt .02': lad(.45, .02), 'Ising stuck .6, tilt .03': lad(.6, .03), 'Ising stuck .8, tilt .05': lad(.8, .05),
    'Heisenberg pair .15': hs(.15), 'Heisenberg pair .25': hs(.25), 'Heisenberg order .1': hs(.1, .1), 'Heisenberg stuck, two stripes .6': col(.6, .4), 'Heisenberg stuck, two stripes 1.0': col(1., .5)}
R = int(sys.argv[1]); out = []
for k, (l, mode, ham) in states.items():
    l = l - l.max(); p = np.exp(2 * l); p /= p.sum(); e = ham(l); e = np.where(p > 0, np.nan_to_num(e), 0); E = (p * e).sum(); l.tofile('t.bin'); sd = np.sqrt((p * (e - E) ** 2).sum())
    for nc, ns, th in ((1024, 64, 1), (256, 256, 1), (1024, 64, 4)):
        subprocess.run(['./tab', 't.bin', str(N), str(mode), str(nc), '4096', str(ns), str(R), str(len(out) + 77), 'o.bin', str(th)], check=True); o = np.fromfile('o.bin', np.int32).reshape(R, nc, ns); r = []
        for s in o:
            pv = np.concatenate([s[:, :1], s[:, :-1]], 1); acc = (s != pv).reshape(nc, -1, 16).mean(2); d = diagnose(e[s], l[s], acc); g = {q.name: q.status for q in d.gates}
            r.append((d.status != 'fail', g.get('rhat'), max(d.values.get('e_rhat', 1), d.values.get('logabs_rhat', 1)), (d.mean - E) / max(d.sigma, 1e-12), (d.mean - E) / N, '+'.join(q for q, v in g.items() if v == 'fail')))
        z_ = np.array([q[3] for q in r]); row = dict(state=k, chains=nc, samples=ns, sweeps_between=th, repeats=R, exact=E / N, sd=sd / N, passed=float(np.mean([q[0] for q in r])), rhat=float(np.mean([q[2] for q in r])), rhat_max=float(max(q[2] for q in r)), z_rms=float(np.sqrt((z_ ** 2).mean())), wrong_but_passed=int(sum(q[0] and abs(q[3]) > 4 for q in r)), max_err=float(max(abs(q[4]) for q in r)), failed=sorted({q[5] for q in r if q[5]}))
        out.append(row); print(f"{k:36s} {nc:5d}x{ns:<4d}/{th} pass {row['passed']:.2f}  R-hat {row['rhat']:.4f} (max {row['rhat_max']:.4f})  rms z {row['z_rms']:.2f}  wrong and passed {row['wrong_but_passed']}  largest error/site {row['max_err']:.1e}  {row['failed']}", flush=True)
json.dump(out, open('known_states.json', 'w'), indent=1)
