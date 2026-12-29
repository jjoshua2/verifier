"""Warm start the finite three-orbital SOC arms search from an exported state."""
from pathlib import Path
import argparse, json, sys, time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests'))
import xcheck_impurity_tenpy as X
from qrec_verify import instance as I, mps as M, mps_blocks as B
from adapters.mps_tenpy import tenpy_tensors
from adapters.mps_numpy import write_mps, FORMAT, FORMAT_VERSION
from tenpy.networks.mps import MPS
from tenpy.algorithms import dmrg


def rotate(order, nb, tensors, inverse=False):
    for j, x in zip(order, tensors, strict=True):
        phase = 1j if j == 1 or nb+3 <= j < 2*nb+3 else 1.
        if inverse:
            phase = np.conj(phase)
        y = x*np.array([1,phase,phase,phase**2])[None,:,None]
        if inverse:
            assert np.max(abs(y.imag)) < 1.e-13
            y = y.real
        yield y


def load(path, nb):
    inst = I.load(f'Impurity/TB-DMFT-SOC_{nb}')
    m = M.load(path, inst)
    model, order = X.run(inst, layout='arms', real_soc=True, block_parity=True,
                         grouped=True, build_only=True)
    assert order == list(m.order)
    sites = model.lat.mps_sites()
    flat = [np.ascontiguousarray(x.transpose(1,0,2)) for x in
            rotate(order,nb,(m.tensor(j) for j in range(m.n_sites)),True)]
    psi = MPS.from_Bflat(sites,flat,form=None,unit_cell_width=len(order))
    return inst, model, order, psi


def export(path, inst, order, psi, nb, tag):
    tensors, basis = tenpy_tensors(psi)
    tensors = list(rotate(order,nb,tensors))
    op = M.build_mpo(inst, order)
    r = B.contract(B.Plan(tensors.__getitem__,len(order),op.W,basis))
    e = r['value']
    assert abs(r['imag']) < 1e-10
    write_mps(str(path),tensors,order,basis,energy=e,instance_id=inst['instance_id'], producer=tag)
    return e


def stream_export(path, inst, order, psi, nb, tag):
    """Write just one dense site at a time, restoring the full physical phase."""
    import h5py
    with h5py.File(path, "x") as f:
        f.attrs.update(format=FORMAT, format_version=FORMAT_VERSION, producer=tag,
                       instance_id=inst['instance_id'],local_basis='electron',n_sites=len(order))
        f['site_order']=order
        g=f.create_group('tensors')
        for k,j in enumerate(order):
            labels=psi.sites[k].state_labels
            ix=[labels[s] for s in ('empty','up','down','full')]
            a=psi.get_B(k,form='Th' if k==0 else 'B').transpose(['vL','p','vR']).to_ndarray()
            if k==0:
                a*=psi.norm
            y=next(rotate([j],nb,[a[:,ix,:]]))
            g.create_dataset(str(k),data=np.ascontiguousarray(y,dtype=np.complex128),compression='gzip',compression_opts=1)
    m=M.load(str(path),inst)
    op=M.build_mpo(inst, order)
    r=B.contract(B.Plan(m.tensor,m.n_sites,op.W,m.basis))
    assert abs(r['imag']) < 1.e-10
    with h5py.File(path,'r+') as f:
        f.attrs['energy']=r['value']
    return r['value']


def resume(path, out, schedule, nb, iters, stream=False):
    np.random.seed(7290)
    dest = Path(out)
    dest.mkdir(parents=True,exist_ok=False)
    inst, model, order, psi = load(path,nb)
    m = M.load(path,inst)
    prev = B.contract(B.Plan(m.tensor,m.n_sites,M.build_mpo(inst,order).W,m.basis))['value']
    e0 = float(model.H_MPO.expectation_value(psi).real)
    print('round trip', prev, e0, 'chi', max(psi.chi),flush=True)
    assert abs(e0-prev)<1.e-9
    params = dict(mixer=False, trunc_params=dict(chi_max=schedule[0],svd_min=1.e-13),
                  lanczos_params=dict(N_max=iters, P_tol=1.e-14, E_tol=1.e-14),
                  max_trunc_err=1.)
    engine = dmrg.TwoSiteDMRGEngine(psi,model,params)
    best = prev
    for i,chi in enumerate(schedule,1):
        engine.trunc_params['chi_max']=chi
        t=time.process_time()
        err=engine.sweep(optimize=True)
        cpu=time.process_time()-t
        name=dest/f'step{i}-chi{chi}.h5'
        e=(stream_export if stream else export)(name,inst,order,psi,nb,f'TeNPy grouped warm start step {i} chi {chi}')
        row=dict(parent=m.sha256,step=i,cap=chi,actual=max(psi.chi),max_lanczos=iters,
                 start=prev,energy=e,gap=e-I.target(inst)['energy'],solver_cpu=cpu,
                 max_truncation=float(err),best=e<best,sha256=M.load(str(name),inst).sha256)
        print(json.dumps(row),flush=True)
        name.with_suffix('.json').write_text(json.dumps(row,indent=2)+'\n')
        best=min(best,e)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('out')
    p.add_argument('schedule',nargs='+',type=int)
    p.add_argument('--nb',type=int,default=19)
    p.add_argument('--iters',type=int,default=7)
    p.add_argument('--stream',action='store_true')
    resume(**vars(p.parse_args()))
