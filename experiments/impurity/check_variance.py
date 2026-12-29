"""Fast controls for SOC phase, scalar shifts, projected directions and exact history."""
import json
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from scipy.sparse import diags

from resume import M, I, X, load, stream_export
from residual_step import shifted
from centered import measure
from transfer import trial, min_variance
from history import path


def check():
    rng=np.random.default_rng(1984)
    for n in (3,9,40):
        d=np.sort(rng.normal(size=n))
        x=rng.normal(size=n)
        x/=np.linalg.norm(x)
        h=diags(d)
        r=trial(h,x,d[-1],d[0])
        assert r['line']['energy']<=r['var_min']['energy']+1.e-12
        assert r['line']['energy']>=d[0]-1.e-12
        for scheme,key in [('variance','var_min'),('history','line'),('line','line')]:
            t=path(h,x,scheme,steps=3)
            assert abs(t[1][0]-r[key]['energy'])<1.e-10
            if scheme=='history' and n==3:
                assert abs(t[2][0]-d[0])<1.e-12
    # A stationary excited state has zero variance yet is above the ground state.
    x=np.array([0.,1.,0.])
    assert np.linalg.norm(diags([0.,1.,2.])@x-x)==0
    # The bounded and unrestricted searches must handle a true nonzero residual.
    h=np.diag([0.,1.,3.])
    for _ in range(10):
        q=np.linalg.qr(rng.normal(size=(3,2)))[0]
        k=q.T@h@q
        h2=q.T@h@h@q
        v=min_variance(k,h2)
        f=lambda u: u@h2@u-(u@k@u)**2
        assert f(v) <= min(f(np.array([np.cos(a),np.sin(a)])) for a in np.arange(0,np.pi,.01))+1.e-10
    # Rephasing and H-E agree with an unmodified physically complex evaluation.
    inst=I.load('Impurity/TB-DMFT-SOC_9')
    with TemporaryDirectory() as tmp:
        name=str(Path(tmp,'test.h5'))
        X.run(inst,chi=8,sweeps=1,layout='arms',real_soc=True,block_parity=True,
              grouped=True,compute_variance=False,save_mps=name)
        _,model,order,psi=load(name,9)
        op=model.H_MPO
        e=op.expectation_value(psi)
        assert abs(shifted(op,e).expectation_value(psi))<1.e-10
        assert abs(op.expectation_value(psi)-e)<1.e-10
        new=str(Path(tmp,'stream.h5'))
        assert abs(stream_export(new,inst,order,psi,9,'test')-e)<1.e-10
        res=M.evaluate(inst,new,n_samples=0,variance='yes',log=lambda x:None)
        data=Path(tmp,'center.json')
        measure(new,9,data)
        centered=json.loads(data.read_text())
        assert abs(centered['energy_total']-res['energy_total'])<1.e-10
        assert abs(centered['variance_total']-res['variance_total'])<1.e-9
    print('passed variance controls')


if __name__=='__main__':
    check()
