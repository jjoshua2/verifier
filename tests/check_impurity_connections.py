"""Check both NetKet row implementations against direct fermionic action on the full bath.

    python tests/check_impurity_connections.py TB-DMFT-SOC_9
Run separately per instance to bound the memory spent compiling the operators.
"""
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_impurity_oracle import fock_column
from qrec_verify import impurity as IM, instance as I, mps as M, hamiltonians as Hm


def check(name, seed=7296, count=32):
    inst = I.load("Impurity/" + name)
    par = IM.read(IM.file_for(inst))
    n = par["M"]*(par["Nb"]+1)
    nd,nu = IM.sector(inst)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()
    idx = np.zeros((count,n),dtype=int)
    for j in range(count):
        # Include physically allowed states outside the balanced pseudospin split.
        d = j % 5 - 2 if par['soc'] else 0
        idx[j,rng.choice(n,nu+d,replace=False)] += 1
        idx[j,rng.choice(n,nd-d,replace=False)] += 2
    def word(row):
        return sum(int(s) << (2*k) for k,s in enumerate(row))
    # Direct action gives a column. NetKet returns the conjugate row.
    expected = [fock_column(par,order,word(row)) for row in idx]
    widths = []
    for specialized in (False,True):
        hi, op, g, meta = IM.build(inst,jax_operator=specialized)
        sysop = Hm.System(inst['instance_id'],hi,op,g,n,n,1,meta)
        mapping = M.NetKetMap(sysop, np.asarray(order), 'electron')
        x = mapping.to_netket(idx,dtype=np.int8)
        idx0,s0 = mapping.to_chain(x)
        np.testing.assert_array_equal(idx,idx0)
        worst = 0.
        for start in range(0,count,8):
            xp,me = map(np.asarray,op.get_conn_padded(x[start:start+8]))
            for j in range(len(xp)):
                r = start+j
                nz = me[j] != 0
                idx1,s1 = mapping.to_chain(xp[j,nz])
                delta = defaultdict(complex, expected[r])
                for target, value in zip(idx1, me[j,nz].conj()*s0[r]*s1):
                    delta[word(target)] -= value
                worst = max(worst,max(map(abs,delta.values()),default=0.))
        widths.append(int(me.shape[1]))
        print(name, specialized, 'rows', count, 'columns', widths[-1], 'max error', worst, flush=True)
        assert worst < 1.e-10
    assert widths[0]<widths[1]


if __name__ == "__main__":
    check(sys.argv[1])
