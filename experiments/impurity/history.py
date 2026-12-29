"""Compare equal matvec budgets with and without the last search direction."""
import argparse, json, time
from pathlib import Path
import numpy as np
from transfer import CELLS, I, matrix, parents, min_variance


def path(h,x,mode,steps=12):
    hx=h@x
    prev=None
    trace=[]
    for i in range(steps+1):
        e=x@hx
        r=hx-e*x
        beta=np.linalg.norm(r)
        trace.append([float(e),float(beta**2)])
        if i==steps or beta<1.e-12:
            break
        r/=beta
        hr=h@r
        q=[x,r]
        hq=[hx,hr]
        if mode=='history' and prev is not None:
            v,hv=prev
            for a,b in zip(q,hq):
                z=a@v
                v=v-z*a
                hv=hv-z*b
            l=np.linalg.norm(v)
            if l>1.e-9:
                q.append(v/l)
                hq.append(hv/l)
        small=np.array([[v@w for w in hq] for v in q])
        assert np.max(abs(small-small.T))<1.e-7
        if mode=='variance':
            u=min_variance(small,np.array([[v@w for w in hq] for v in hq]))
        else:
            u=np.linalg.eigh((small+small.T)/2)[1][:,0]
        # Retain the normalized search direction in the span of this and the previous
        # residual. Reuse H applied to all old vectors. One new product per iteration.
        if mode=='history':
            scale=np.linalg.norm(u[1:])
            prev=tuple(sum(a*v for a,v in zip(u[1:],vectors[1:]))/scale for vectors in (q,hq)) if scale>1.e-12 else None
        x,hx=(sum(a*v for a,v in zip(u,vectors)) for vectors in (q,hq))
        l=np.linalg.norm(x)
        x/=l
        hx/=l
    assert abs(x@(h@x)-trace[-1][0])<1.e-8
    return trace


def run(name,dest):
    t=time.process_time()
    h,_=matrix(I.load(name))
    x=np.random.default_rng(7830).normal(size=h.shape[0])
    x/=np.linalg.norm(x)
    rows=[]
    for n,y in zip((4,10,18),parents(h,x,(4,10,18))):
        row={mode:path(h,y,mode) for mode in ('line','variance','history')}
        row['depth']=n
        rows.append(row)
        print(name,n,[p[-1][0] for p in list(row.values())[:3]],flush=True)
    result=dict(instance=name,seed=7830,steps=12,parents=rows,cpu_s=time.process_time()-t)
    Path(dest,name.replace('/','-')+'.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--hubbard',action='store_true')
    args=p.parse_args()
    Path(args.out).mkdir(exist_ok=True,parents=True)
    for name in (CELLS[-1:] if args.hubbard else CELLS[:-1]):
        run(name,args.out)
