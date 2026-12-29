"""Exact controls on pinned QMBL instances. Single step, original Hamiltonian units."""
import argparse
from itertools import combinations
import json
import time
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy import sparse as sp
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import eigsh, LinearOperator
from qrec_verify import instance as I, mps as M

CELLS=['TFIsing/chain_10_O_1','TFIsing/chain_10_P_1','Heisenberg/kagome-2x2_12_P',
       'Heisenberg/kagome-2x3_18_P','J1J2/square_16_P_0.2','J1J2/square_16_P_0.5',
       'Hubbard/square_16_P_4_8']


def words(n, k):
    return np.array(sorted(sum(1<<i for i in c) for c in combinations(range(n),k)),dtype=np.int32)


def matrix(inst):
    basis, on, pairs = M.hamiltonian_terms(inst)
    n = inst['n_sites']
    hub = basis=='electron'
    if hub:
        assert inst['instance_id']==CELLS[-1] and all(k=='nn' and u==8 for _,k,u in on)
        w=words(16,4)
    else:
        w=np.arange(1<<n) if on else words(n,n//2)
    x=np.arange(len(w))
    diag=np.zeros(len(w))
    items=[]
    for i,k,h in on:
        if not hub:
            assert k=='x'
            items.append((x,w^(1<<i),np.full(len(w),h)))
    for i,j,k,c in pairs:
        i,j=sorted((i,j))
        diff=((w>>i)^(w>>j))&1
        if k in ('zz','heis'):
            diag += c*(1-2*diff)
            if k=='zz':
                continue
            a=2*c
        else:
            assert k=='hop'
            a=c*(1-2*(np.bitwise_count(w & ((1<<j)-(2<<i))).astype(int)%2))
        b=x[diff==1]
        items.append((b,np.searchsorted(w,w[b]^(1<<i)^(1<<j)),np.broadcast_to(a,w.shape)[b]))
    items.append((x,x,diag))
    r,t,v=map(np.concatenate,zip(*items))
    h=sp.csr_matrix((v,(r,t)),shape=(len(w),len(w)))
    assert (h-h.T).nnz==0
    upper=float(np.max(np.asarray(abs(h).sum(axis=1)).ravel()))
    if not hub:
        return h,upper
    # Order all up modes before all down modes. The Hamiltonian conserves both numbers.
    d=8.*np.bitwise_count(w[:,None]&w[None,:])
    def mv(y):
        a=y.reshape(d.shape)
        return (h@a+(h@a.T).T+d*a).ravel()
    return LinearOperator((d.size,d.size),matvec=mv,dtype=np.float64),2*upper+32.


def parents(h,start,depths):
    # Fixed budgets, no data from exact ground states. Two passes limit Hubbard memory.
    a,b=[],[0.]
    for rep in range(2):
        x,prev=start,0.
        if rep:
            solutions=[np.zeros_like(x) for d in depths]
        for j in range(max(depths)):
            if rep:
                for vec,coef in zip(solutions,coefs):
                    if j<len(coef):
                        vec += coef[j]*x
            if rep and j==max(depths)-1:
                break
            y=h@x-b[j]*prev
            if not rep:
                a.append(float(x@y))
            y-=a[j]*x
            if not rep:
                b.append(float(np.linalg.norm(y)))
            prev,x=x,y/b[j+1]
        if not rep:
            coefs=[eigh_tridiagonal(a[:d],b[1:d])[1][:,0] for d in depths]
    return [v/np.linalg.norm(v) for v in solutions]


def min_variance(k,h2):
    # Minimize the quartic divided by (1+t^2)^2 over the complete projective line.
    quadratic=lambda a: Poly([a[0,0], 2*a[0,1], a[1,1]])
    q=Poly([1.,0.,1.])
    p=quadratic(h2)*q-quadratic(k)**2
    roots=(p.deriv()*q-2*p*q.deriv()).trim(1e-13).roots()
    choices=[np.array([0.,1.]), np.array([1.,0.])]
    for z in roots:
        if abs(z.imag)<1.e-7:
            choices.append(np.array([1.,z.real])/np.hypot(1,z.real))
    return min(choices,key=lambda u:(u@h2@u-(u@k@u)**2,u@k@u))


def trial(h,x,upper,exact):
    hx=h@x
    e=float(x@hx)
    r=hx-e*x
    var=float(r@r)
    if var<1.e-19:
        raise ValueError('already an eigenvector')
    beta=np.sqrt(var)
    r/=beta
    hr=h@r
    k=np.array([[e,beta],[beta,r@hr]])
    assert abs(float(x@hr)-beta)<1e-8
    h2=np.array([[hx@hx,hx@hr],[hr@hx,hr@hr]])
    # With only E, variance and an upper bound, replace the unknown excited diagonal
    # by the upper bound on the spectrum. The exact line uses one further application.
    small=np.array([[e,beta],[beta,upper]])
    vbound=np.linalg.eigh(small)[1][:,0]
    venergy=np.linalg.eigh(k)[1][:,0]
    vvar=min_variance(k,h2)
    row=dict(energy=e,variance=var,initial_gap=e-exact,upper=upper)
    for name,u in [('bound',vbound),('line',venergy),('var_min',vvar)]:
        y=u[0]*x+u[1]*r
        hy=h@y
        val=float((y@hy)/(y@y))
        assert abs(val-u@k@u)<1e-8
        resid=hy-val*y
        row[name]=dict(energy=val,change=val-e,variance=float(resid@resid/(y@y)),
                       fraction=(e-val)/(e-exact))
    assert row['line']['energy']<=row['bound']['energy']+1.e-10<=e+2.e-10
    assert row['var_min']['variance']<=var+1.e-8
    return row


def run(name,out):
    start=time.process_time()
    inst=I.load(name)
    assert I.target(inst)['bound_type']=='exact'
    h,upper=matrix(inst)
    rng=np.random.default_rng(7830)
    x=rng.normal(size=h.shape[0])
    x/=np.linalg.norm(x)
    if name==CELLS[-1]:
        # Memory-bounded Lanczos check on the 3,312,400-state periodic cell.
        reference,=parents(h,x,[110])
        eref=float(reference@(h@reference))
        defect=float(np.linalg.norm(h@reference-eref*reference))
    else:
        ev,z=eigsh(h,k=1,which='SA',v0=x,tol=1.e-13)
        eref=float(ev[0])
        defect=float(np.linalg.norm(h@z[:,0]-eref*z[:,0]))
    print(name,eref,defect,I.target(inst)['energy'],flush=True)
    assert abs(eref-I.target(inst)['energy'])<1.e-6 and defect<1.e-5
    depths=[4,10,18]
    rows=[dict(depth=d,**trial(h,y,upper,eref)) for d,y in zip(depths,parents(h,x,depths))]
    obj=dict(instance=name,dimension=h.shape[0],exact=eref,reference=I.target(inst)['energy'],
             defect=defect,seed=7830,parents=rows,cpu_s=time.process_time()-start)
    print([(q['depth'],*(round(q[j]['fraction'],4) for j in ('bound','line','var_min'))) for q in rows])
    Path(out,name.replace('/','-')+'.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--hubbard',action='store_true')
    args=p.parse_args()
    Path(args.out).mkdir(exist_ok=True,parents=True)
    for name in (CELLS[-1:] if args.hubbard else CELLS[:-1]):
        run(name,args.out)
