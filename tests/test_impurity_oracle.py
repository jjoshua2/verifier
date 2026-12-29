"""Independent occupation-basis checks for the impurity MPS route.

Run from the verifier root with JAX_ENABLE_X64=true and PYTHONPATH=.
No DMRG, release assets or stochastic tolerances for the matrix comparisons.
"""
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.mps_numpy import write_mps
from qrec_verify import impurity as IM, instance as I, mps as M, mps_blocks as B


def fock_column(p, order, x, *, wrong_role=False, conjugate=False, flip_pair=False):
    """Apply creation/annihilation directly to an integer occupation word.

    Bit 2k is up, 2k+1 down at chain position k. Read hloc, eps, V
    directly. Do not use the verifier's term list, one_body, roles or JW code.
    """
    pos = {j: k for k, j in enumerate(order)}
    m = p['M']
    out = {}

    def op(v, *modes):
        # Positive indices create, negative annihilate. One based, rightmost first.
        y = x
        for mode in reversed(modes):
            bit = 1 << (abs(mode) - 1)
            if bool(y & bit) == (mode > 0):
                return
            if (y & (bit-1)).bit_count() % 2:
                v = -v
            y ^= bit
        out[y] = out.get(y, 0.) + v

    for b, label in enumerate(p['blocks']):
        def index(j):
            return 2*pos[j] + 2 - b
        for a in range(m):
            for j in range(m):
                op(p['hloc'][label][a,j], index(a), -index(j))
            for ell, (eps, v) in enumerate(p['bath'][label][a]):
                c = index(m + a*p['Nb'] + ell)
                op(eps, c, -c)
                for j, t in enumerate(v):
                    t = t.conjugate() if conjugate else t
                    op(t, index(j), -c)
                    op(t.conjugate(), c, -index(j))

    up, dn = [], []
    for a in range(m):
        u, d = 2*pos[a]+1, 2*pos[a]+2
        if p['soc'] and a == 0 and not wrong_role:
            u, d = d, u
        up.append(u)
        dn.append(d)
        op(p['U'], u, -u, d, -d)
    for a, b in combinations(range(m), 2):
        for l in (up, dn):
            for r in (up, dn):
                op(p['Up'] - (l is r)*p['J'], l[a], -l[a], r[b], -r[b])
    for a, b in permutations(range(m), 2):
        op(-p['J'], up[a], -dn[a], dn[b], -up[b])
        op((-1 if flip_pair else 1)*p['J'], up[a], dn[a], -dn[b], -up[b])
    return {k: v for k, v in out.items() if v != 0}


def sparse_mpo(mpo):
    env = {0: sparse.csr_matrix([[1.]])}
    for w in mpo.W:
        nxt = {}
        for i,j in zip(*np.nonzero(np.any(w != 0, axis=(2,3)))):
            if i in env:
                block = sparse.kron(w[i,j], env[i], format='csr')
                nxt[j] = nxt[j] + block if j in nxt else block
        env = nxt
    return env[1]


def small(soc):
    name = 'TB-DMFT-SOC_9' if soc else 'TB-DMFT_9'
    inst = I.load('Impurity/' + name)
    p = IM.read(IM.file_for(inst))
    # One bath per impurity orbital (6 spatial orbitals, 4096 Fock states).
    p.update(Nb=1, bath={s: [row[4:5] for row in rows] for s, rows in p['bath'].items()})
    return inst, p


def test_fock():
    for soc in (False, True):
        inst,p = small(soc)
        for order in (list(range(6)), [4, 1, 5, 2, 0, 3], [3, 4, 5, 0, 1, 2]):
            h = sparse_mpo(M.build_impurity_mpo(inst, order, p)).tocsc()
            old = sparse_mpo(M.build_impurity_mpo(inst, order, p, group_bath=False))
            assert sparse.linalg.norm(h - old) < 1e-10
            assert sparse.linalg.norm(h - h.getH()) < 1e-10
            worst = 0.
            for x in range(4096):
                col = fock_column(p, order, x)
                for i in range(h.indptr[x],h.indptr[x+1]):
                    y = h.indices[i]
                    col[y] = col.get(y, 0.) - h.data[i]
                worst = max(worst,max(map(abs,col.values()),default=0.))
            assert worst < 1e-10
            print('full Fock',soc,order,'max error',worst)
            if soc:
                for flag in ('wrong_role','conjugate','flip_pair'):
                    assert any(fock_column(p, order, x, **{flag: True}) != fock_column(p, order, x)
                               for x in range(4096))
                i,j = h.nonzero()
                # Parity is conserved even when the block population is not.
                counts = np.array([(x & 0x555).bit_count() for x in range(4096)])
                assert set(counts[i]-counts[j]) == {-2,0,2}
            rng = np.random.default_rng(901)
            # Random complex product of matrices, independent of the Fock ordering.
            dims = [1,4,6,7,6,4,1]
            ts = [rng.normal(size=(a,4,b))+1j*rng.normal(size=(a,4,b))
                  for a,b in zip(dims,dims[1:])]
            idx = (np.arange(4096)[:,None] >> (2*np.arange(6))) & 3
            v = M.amplitudes(ts,idx)
            v /= np.linalg.norm(v)
            hpsi = h @ v
            for power, expected in [(1,np.vdot(v,hpsi)), (2,np.vdot(hpsi,hpsi))]:
                mpo = M.build_impurity_mpo(inst,order,p)
                val = M.contract(ts,mpo,layers=power)
                plan = B.Plan(ts.__getitem__,6,mpo.W,'electron',layers=power)
                blk = B.contract(plan)
                for item in (val,blk):
                    assert abs(item['value']+1j*item['imag']-expected) < 1e-10


def test_complex_gate():
    """Show that a Hermitian model need not have real local energies."""
    p = dict(M=1,Nb=1,soc=False,U=0.,J=0.,Up=0.,blocks=['down','up'])
    p['hloc'] = {s:np.zeros((1,1)) for s in p['blocks']}
    p['bath'] = {s:[[(0.,np.array([1j]))]] for s in p['blocks']}
    inst = dict(model='Impurity',n_sites=1,lattice='test',instance_id='Impurity/test',
                rows=[{'dof':1,'energy':0.,'bound_type':'variational','method':'test'}])
    ts = [np.zeros((1,4,2)),np.zeros((2,4,1))]
    ts[0][0,1,0], ts[0][0,0,1] = .8,.6
    ts[1][0,0,0] = ts[1][1,1,0] = 1.
    with TemporaryDirectory() as d, patch.object(IM,'read',return_value=p):
        f = str(Path(d)/'test.h5')
        write_mps(f,ts,[0,1],'electron',energy=0.)
        card = M.evaluate(inst,f,seed=101,n_samples=512,variance='yes',log=lambda *a:None)
        s = card['sampling']
        assert abs(card['energy_total']) < 1e-12 and abs(card['variance_total']-1.) < 1e-12
        assert abs(s['z']) < 1e-10 and abs(s['imag_max']-4/3) < 1e-12
        assert abs(s['imag_mean']) < 4*s['imag_stderr']
        assert [g['name'] for g in card['gates'] if g['status']=='fail'] == ['sampling']
        print('expected rejection of Hermitian two-site control',s)


if __name__ == '__main__':
    test_fock()
    test_complex_gate()
