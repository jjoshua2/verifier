"""Validate an SOC trial with TeNPy's complex Hamiltonian, independent of the scoring MPO."""
import argparse,json,time
from pathlib import Path
import numpy as np
from resume import X,M,I,load
from tenpy.linalg import np_conserved as npc


def check(path,out,nb):
    t=time.process_time()
    inst,real,order,psi=load(path,nb)
    er=float(real.H_MPO.expectation_value(psi).real)
    model,perm=X.run(inst,layout='arms',real_soc=False,block_parity=True,
                     grouped=True,build_only=True)
    assert perm==order
    for k,j in enumerate(perm):
        if j==1 or 3+nb<=j<3+2*nb:
            site=psi.sites[k]
            op=site.get_op('Ntot')
            u=np.diag(1j**op.to_ndarray().diagonal())
            rot=npc.Array.from_ndarray(u,op.legs,labels=['p','p*'])
            psi.apply_local_op(k,rot,unitary=True)
    value=complex(model.H_MPO.expectation_value(psi))
    m=M.load(path,inst)
    assert abs(value-er)<1.e-10 and abs(value-m.attrs['energy'])<1.e-10
    result=dict(sha256=m.sha256,chi=m.chi_max,real=er,complex_expectation=value.real,
                imaginary=value.imag,file_energy=float(m.attrs['energy']),
                difference=value.real-m.attrs['energy'],cpu_s=time.process_time()-t)
    Path(out).write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('out')
    p.add_argument('--nb',type=int,default=19)
    check(**vars(p.parse_args()))
