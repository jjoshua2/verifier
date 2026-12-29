"""Fit a bounded MPS to (H-E)psi. Include it only via a variational line search."""
from copy import deepcopy
from pathlib import Path
import argparse, json, time
import numpy as np
from scipy.linalg import eigh
from resume import load, export, M, I
from tenpy.networks.mpo import MPOEnvironment
from tenpy.algorithms.mps_common import VariationalApplyMPO


def shifted(op, e):
    # MPO.copy() shares the site list. Keep the physical Hamiltonian immutable.
    h = deepcopy(op)
    k = 0
    w = h.get_W(k).transpose(['wL','wR','p','p*']).copy()
    a, b = h.get_IdL(k), h.get_IdR(k)
    for j in range(w.shape[2]):
        w[a,b,j,j] -= e
    h.set_W(k,w)
    return h


def correction(path, card, out, cap, steps):
    dest=Path(out)
    dest.mkdir(parents=True,exist_ok=False)
    t=time.process_time()
    c=json.loads(Path(card).read_text())
    nb=int(c['instance_id'].split('_')[-1])
    inst,model,order,psi=load(path,nb)
    assert M.load(path,inst).sha256 == c['state_hash']
    var=c['variance_total']
    e=c['energy_total']
    assert var>0 and abs(model.H_MPO.expectation_value(psi)-e)<1.e-9
    h=shifted(model.H_MPO,e)
    assert abs(h.expectation_value(psi))<1.e-9
    assert abs(model.H_MPO.expectation_value(psi)-e)<1.e-9
    psi.norm=1.
    phi=psi.copy()
    options=dict(min_sweeps=steps,max_sweeps=steps,tol_theta_diff=None,
                 trunc_params=dict(chi_max=cap,svd_min=1.e-13),max_trunc_err=1.)
    algo=VariationalApplyMPO(phi,h,options)
    algo.run()
    phi.norm=1.
    s=float(psi.overlap(phi).real)
    g=float(MPOEnvironment(phi,h,psi).full_contraction(0).real)
    d=float(h.expectation_value(phi).real)
    vals,u=eigh([[0.,g],[g,d]],[[1.,s],[s,1.]])
    capture=g*g/((1.-s*s)*var)
    assert capture<=1.0001 and 1.-s*s>1e-12
    print('projection',s,g,d,vals,capture,flush=True)
    trial=psi.add(phi,*u[:,0],cutoff=1.e-14)
    trial.norm=1.
    name=dest/'state.h5'
    result=export(name,inst,order,trial,nb,f'SOC residual cap {cap}, {steps} sweeps')
    assert abs(result-(e+vals[0]))<1.e-10
    row=dict(parent=c['state_hash'],trial=M.load(str(name),inst).sha256,energy=e,
             exact_variance=var,cap=cap,sweeps=steps,overlap=s,coupling=g,diagonal=d,
             captured=capture,actual_fit_sweeps=algo.sweeps,coefficients=u[:,0].tolist(),expected_change=float(vals[0]),
             contracted=result,change=result-e,gap=result-I.target(inst)['energy'],
             chi=max(trial.chi),cpu=time.process_time()-t)
    print(json.dumps(row),flush=True)
    (dest/'result.json').write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('card')
    p.add_argument('out')
    p.add_argument('cap',type=int)
    p.add_argument('--steps',type=int,default=3)
    correction(**vars(p.parse_args()))
