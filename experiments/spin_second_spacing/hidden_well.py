# What fewer chains cost: a narrow, very heavy well that a chain only finds by chance. How often does each layout notice it?
import subprocess, sys, numpy as np; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from qrec_verify.stats import diagnose
sys.argv = ['', '0']; c = {}; exec(open('known_states.py').read().split('\nR = int')[0].replace('__file__', repr(__file__)), c); c = __import__('types').SimpleNamespace(**c)
R = 40; rows = []
for k in (-.10, -.13, -.16, -.19):
    l = k * c.B; l = l - l.max(); w = c.M == 16; p = np.exp(2 * l); l[w] = .5 * np.log(p.sum()); e = c.tfi(l); p = np.exp(2 * l); p /= p.sum(); E = (p * e).sum(); l.tofile('t2.bin')   # the all-up configuration holds half of all weight
    for nc, ns, th in ((1024, 64, 1), (256, 256, 1), (1024, 64, 4)):
        subprocess.run(['./tab', 't2.bin', '16', '0', str(nc), '4096', str(ns), str(R), str(nc), 'o2.bin', str(th)], check=True); o = np.fromfile('o2.bin', np.int32).reshape(R, nc, ns); f = []; ps = []
        for s in o:
            a = (s != np.concatenate([s[:, :1], s[:, :-1]], 1)).reshape(nc, -1, 16).mean(2); d = diagnose(e[s], l[s], a); ps.append(d.status != 'fail'); f.append((s == 0).any())
        print(f'pair factor {k:+.2f}: {nc:5d}x{ns:<4d}/{th} well seen in {np.mean(f):.2f} of the runs, share of samples in it {np.mean(o == 0):.4f}, passed {np.mean(ps):.2f}', flush=True)
