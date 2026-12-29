"""Test both TeNPy graphs against independent fermion algebra on 4096 states."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
import xcheck_impurity_tenpy as X
import test_impurity_oracle as O


def as_matrix(mpo):
    env = {mpo.get_IdL(0): sparse.csr_matrix([[1.]])}
    for k, site in enumerate(mpo.sites):
        ix = [site.state_labels[s] for s in ('empty', 'up', 'down', 'full')]
        w = mpo.get_W(k).transpose(['wL', 'wR', 'p', 'p*']).to_ndarray()
        w = w[:, :, ix, :][:, :, :, ix]
        nxt = {}
        for i, j in zip(*np.nonzero(np.any(w != 0, axis=(2, 3)))):
            if i in env:
                block = sparse.kron(w[i, j], env[i], format='csr')
                nxt[j] = nxt[j] + block if j in nxt else block
        env = nxt
    return env[mpo.get_IdR(mpo.L - 1)]


def direct(p, perm, real):
    rows, cols, vals = [], [], []
    for x in range(4096):
        for y, val in O.fock_column(p, perm, x).items():
            rows.append(y)
            cols.append(x)
            vals.append(val)
    if real:
        # Apply the diagonal phase on the second orbital and its one bath.
        mask = sum(3 << (2*k) for k, j in enumerate(perm) if j in (1, 4))
        d = np.array([1j**((mask & i).bit_count()) for i in range(4096)])
        vals = np.real(d[rows].conj() * vals * d[cols])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(4096, 4096))


def check():
    for soc, real in [(False, False), (True, False), (True, True)]:
        inst, p = O.small(soc)
        for layout in ('original', 'arms', 'wings'):
            args = dict(par=p, n_el=6, layout=layout, real_soc=real,
                        block_parity=soc, build_only=True)
            stock, perm = X.run(inst, **args)
            grouped, other = X.run(inst, grouped=True, **args)
            assert perm == other
            truth = direct(p, perm, real)
            for m in stock, grouped:
                delta = as_matrix(m.H_MPO) - truth
                err = np.max(abs(delta.data), initial=0.)
                print(soc, real, layout, max(m.H_MPO.chi), err)
                assert err < 1e-12
            if soc and layout == 'arms':
                bad, _ = X.run(inst, grouped=True, roles='blocks', **args)
                assert abs(as_matrix(bad.H_MPO) - truth).max() > 0.1


if __name__ == '__main__':
    check()
