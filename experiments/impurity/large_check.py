"""One-particle checks of reordered large stars, not ground-state calculations."""
import csv
import sys
from pathlib import Path
import numpy as np
from qrec_verify import instance as I, impurity as IM, mps as M


def one_particle(v, local):
    # Bond index records whether we already inserted the only particle.
    out = []
    for k, val in enumerate(v):
        a = np.zeros((2, 4, 2), complex)
        a[:, 0, :] = np.eye(2)
        a[0, local, 1] = val
        if k == 0:
            a = a[:1]
        if k == len(v) - 1:
            a = a[:, :, 1:]
        out.append(a)
    return out


def check(name):
    inst = I.load('Impurity/' + name)
    path = IM.file_for(inst)
    par = IM.read(path)
    h = IM.one_body(par)
    nb = par['Nb']
    n = 3*(1+nb)
    e = np.diag(h[par['blocks'][0]]).real
    left, right = [], []
    for k in range(3, n):
        a = (k-3)//nb
        (left if a == 0 or (a == 1 and e[k] < -1e-8) else right).append(k)
    order = sorted(left,key=lambda k:-abs(e[k])) + [0,1,2] + sorted(right,key=lambda k:abs(e[k]))
    op = M.build_impurity_mpo(inst, order, par)
    assert max(op.bond_dims) <= 26
    rng = np.random.default_rng(1784)
    worst = 0.
    for b, key in enumerate(par['blocks']):
        for _ in range(3):
            v = rng.normal(size=n) + 1j*rng.normal(size=n)
            v[:3] *= np.sqrt(nb)
            v /= np.linalg.norm(v)
            expect = np.vdot(v, h[key] @ v)
            ts = one_particle(v[order], 2-b)
            r = M.contract(ts, op)
            err = abs(r['value'] + 1j*r['imag'] - expect)
            worst = max(worst, err)
            assert err < 1e-10, (name, b, err)
    return [name, M.file_sha256(str(path)), n, max(op.bond_dims), 6, worst]


if __name__ == '__main__':
    names = sys.argv[1:] or [f'TB-DMFT{s}_{n}' for n in (9,19,119,309) for s in ('','-SOC')]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['instance','params_sha256','orbitals','wings_width','tests','max_abs_error'])
    for name in names:
        writer.writerow(check(name))
