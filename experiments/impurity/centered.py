"""Diagnostic only. Suppress cancellation in the squared residual by centering the star."""
from pathlib import Path
from unittest.mock import patch
import argparse, json, time
import numpy as np
from qrec_verify import instance as I, mps as M, mps_blocks as B


def center(op, e):
    # The untouched start and done channels propagate identity. Accumulate a scalar
    # shift in their direct transition. A filled negative level is a useful baseline.
    offsets = np.array([min(w[0,1].diagonal().real) for w in op.W])
    offsets += (e-sum(offsets))/len(offsets)
    offsets[-1] += e-sum(offsets)
    for off,w in zip(offsets,op.W):
        w[0,1] -= off*np.eye(4)


def measure(path, nb, out):
    t=time.process_time()
    inst=I.load(f'Impurity/TB-DMFT-SOC_{nb}')
    m=M.load(path,inst)
    op=M.build_impurity_mpo(inst,m.order)
    group=[('N',(0,1,1,2),0), ('up parity',(0,1,0,1),2)]
    with patch.dict(B.CANDIDATES,{'electron':[(False,group)]}):
        plan=B.Plan(m.tensor,m.n_sites,op.W,m.basis)
        assert len(plan.names)==2
        r=B.contract(plan)
        e=r['value']
        assert abs(r['imag'])<1.e-10
        del plan
        center(op,e)
        plan=B.Plan(m.tensor,m.n_sites,op.W,m.basis,layers=2)
        assert len(plan.names)==2
        print('energy',e,'cost',plan.cost(),flush=True)
        v=B.contract(plan,log=print)
        assert abs(v['imag']) < 1.e-10 and v['value']>=0
    row=dict(state_hash=m.sha256,instance_id=inst['instance_id'],chi_max=m.chi_max,
             energy_total=e,variance_total=v['value'],gap=e-I.target(inst)['energy'],
             seconds=time.process_time()-t,diagnostic=True,peak_gb=plan.cost()['gb'])
    print(json.dumps(row))
    Path(out).write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('out')
    p.add_argument('--nb',type=int,default=19)
    measure(**vars(p.parse_args()))
