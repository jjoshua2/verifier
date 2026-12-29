"""Use the preceding lower-cap solution in a small, nonorthogonal SOC Ritz space."""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from tenpy.networks.mpo import MPOEnvironment
from resume import I, M, load, stream_export
from residual_step import shifted


def run(parent, corrected, previous, output):
    t=time.process_time()
    out=Path(output)
    out.mkdir(exist_ok=False,parents=True)
    inst,model,order,psi=load(parent,19)
    states=[psi,load(corrected,19)[3],load(previous,19)[3]]
    for x in states:
        x.norm=1.
    s=np.eye(3)
    e=float(model.H_MPO.expectation_value(psi).real)
    op=shifted(model.H_MPO,e)
    h=np.zeros((3,3))
    for i,x in enumerate(states):
        for j,y in enumerate(states[:i+1]):
            s[i,j]=s[j,i]=float(x.overlap(y).real)
            h[i,j]=h[j,i]=float(MPOEnvironment(x,op,y).full_contraction(0).real)
    assert np.linalg.eigvalsh(s)[0]>1.e-10
    base=eigh(h[:2,:2],s[:2,:2],eigvals_only=True)[0]
    w,u=eigh(h,s)
    a,b,c=u[:,0]
    print('Ritz',s,h,base,w,[a,b,c],flush=True)
    # Add the previous vector last. Account for norms on both additions.
    trial=psi.add(states[1],a,b,cutoff=1.e-14)
    trial=trial.add(states[2],1.,c,cutoff=1.e-14)
    trial.norm=1.
    raw_unscaled=float(model.H_MPO.expectation_value(trial).real)
    # Cross-check the normalized full complex tensors in the original basis.
    raw=stream_export(out/'before.h5',inst,order,trial,19,'history before compression')
    print('normalized, TeNPy, predicted',raw,raw_unscaled,e+w[0],flush=True)
    assert abs(raw-e-w[0])<1.e-10 and abs(raw_unscaled-raw)<1.e-10
    cap=max(states[1].chi)
    chi=max(trial.chi)
    trial.compress_svd(dict(chi_max=cap,svd_min=1.e-14))
    trial.norm=1.
    path=out/'recycled.h5'
    after=stream_export(path,inst,order,trial,19,'history at fixed cap')
    result=dict(inputs=[M.load(x,inst).sha256 for x in (parent,corrected,previous)],
                energy=e,overlaps=s.tolist(),shifted=h.tolist(),weights=u[:,0].tolist(),
                line=e+base,history=raw,raw_tenpy=raw_unscaled,chi_before=chi,cap=cap,chi_after=max(trial.chi),
                compressed=after,hash=M.load(str(path),inst).sha256,cpu_s=time.process_time()-t)
    print(result,flush=True)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parent','corrected','previous','output'):
        p.add_argument(k)
    run(**vars(p.parse_args()))
