"""Small spin controls. Recompute every energy after a fixed-cap tensor-train SVD."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from scipy.sparse.linalg import eigsh
from transfer import CELLS, I, matrix, parents, words

HOLDOUT = ['J1J2/square_16_P_0.7', 'J1J2/square_16_P_1.0',
           'Heisenberg/triangular_16_P', 'ShastrySutherland/square_16_P_J0.7_Jd1']


def compress(x, n, basis, cap):
    """Sweep from the high bit down. Keep the largest cap values across sectors."""
    fixed = len(basis) != 2**n
    right = np.zeros(2**n)
    right[basis] = x
    left = np.ones((1, 1))
    charges = np.array([0])
    for cut in range(1, n):
        a = right.reshape(2 * len(charges), -1)
        q = np.repeat(charges, 2) + np.tile([0, 1], len(charges))
        if not fixed:
            q[:] = 0
        if min(a.shape) <= cap and a.shape[0] <= cap:
            u = np.eye(a.shape[0])
            charges = q
        elif a.shape[1] <= cap:
            break
        else:
            cols = []
            for c in np.unique(q):
                ii = np.flatnonzero(q == c)
                jj = (np.flatnonzero(np.bitwise_count(np.arange(a.shape[1])) == n//2 - c)
                      if fixed else np.arange(a.shape[1]))
                if len(jj):
                    v, s, _ = np.linalg.svd(a[np.ix_(ii, jj)], full_matrices=False)
                    cols.extend((z, c, ii, col) for z, col in zip(s, v.T))
            top = sorted(cols, key=lambda t: -t[0])[:cap]
            u = np.zeros((len(a), len(top)))
            charges = np.array([c for _, c, _, _ in top])
            for j, (_, _, ii, col) in enumerate(top):
                u[ii, j] = col
        left = (left @ u.reshape(left.shape[1], -1)).reshape(-1, len(charges))
        right = u.T @ a
    dense = (left @ right.reshape(left.shape[1], -1)).ravel()
    y = dense[basis]
    assert abs(dense @ dense - y @ y) < 1e-11
    return y / np.linalg.norm(y)


def iterate(h, x, project, history, steps=12, backtrack=False):
    scale = 1.0
    hx = h @ x
    previous = None
    rows = []
    for _ in range(steps):
        e = x @ hx
        r = hx - e*x
        var = r @ r
        r /= np.sqrt(var)
        q, hq = [x, r], [hx, h @ r]
        if history and previous is not None:
            v, hv = previous
            for a, b in zip(q, hq):
                c = a @ v
                v, hv = v - c*a, hv - c*b
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                q.append(v / norm)
                hq.append(hv / norm)
        small = np.array(q) @ np.array(hq).T
        assert np.max(abs(small - small.T)) < 1e-8
        vals, u = np.linalg.eigh((small + small.T) / 2)
        vec = u[:, 0] @ np.array(q)
        if vec @ x < 0:
            vec = -vec
        vec = (1-scale)*x + scale*vec
        vec /= np.linalg.norm(vec)
        trial = project(vec)
        ht = h @ trial
        new = trial @ ht
        rows.append(dict(energy=e, variance=var, ritz=vals[0], scale=scale, measured=new,
                         accepted=bool(new < e)))
        # Carry only an accepted, compressed iterate. Reset on a failed step.
        if new < e:
            previous = x, hx
            x, hx = trial, ht
            scale = 1.0
        else:
            previous = None
            if backtrack:
                scale *= 0.5
    return dict(rows=rows, final=x @ hx)


def run(name, out, depth, backtrack):
    start = time.process_time()
    inst = I.load(name)
    n = inst['n_sites']
    h, _ = matrix(inst)
    basis = np.arange(2**n) if h.shape[0] == 2**n else words(n, n//2)
    assert h.shape[0] == len(basis)
    trials = []
    target = I.target(inst)
    assert target['bound_type'] == 'exact'
    v0 = np.random.default_rng(7830).normal(size=h.shape[0])
    ev, vec = eigsh(h, k=1, which='SA', v0=v0, tol=1e-13)
    defect = np.linalg.norm(h @ vec[:, 0] - ev[0]*vec[:, 0])
    assert abs(ev[0] - target['energy']) < 1e-6 and defect < 1e-8
    for seed in ((7845, 7846, 7847) if name in HOLDOUT else (7831, 7832, 7833)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=len(basis))
        y, = parents(h, x/np.linalg.norm(x), [depth])
        for cap in ((4, 8) if n == 10 else (8, 32)):
            def project(v):
                return compress(v, n, basis, cap)
            p = project(y)
            assert np.linalg.norm(project(p) - p) < 1e-9
            a, b = [iterate(h, p, project, flag, backtrack=backtrack) for flag in (False, True)]
            assert abs(a['rows'][0]['measured'] - b['rows'][0]['measured']) < 1e-9
            first = a['rows'][0]
            retained = (first['energy'] - first['measured']) / (first['energy'] - first['ritz'])
            trials.append(dict(seed=seed, cap=cap, line=a, history=b, retained=retained,
                               use_history=bool(retained >= 0.5)))
            print(name, seed, cap, b['final'] - a['final'], flush=True)
    result = dict(instance=name, depth=depth, backtrack=backtrack, steps=12, trials=trials,
                  exact=ev[0], defect=defect, reference=target['energy'], cpu_s=time.process_time()-start)
    (out / (name.replace('/', '-') + '.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--depth', type=int, default=10)
    p.add_argument('--backtrack', action='store_true')
    p.add_argument('--holdout', action='store_true')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in (HOLDOUT if args.holdout else CELLS[:-1]):
        run(name, args.out, args.depth, args.backtrack)
