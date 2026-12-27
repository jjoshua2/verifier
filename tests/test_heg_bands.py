"""Independent checks of the optional full-trajectory HEG probes."""
from itertools import product

import numpy as np
import pytest

from qrec_verify import continuum as C
from qrec_verify.heg_bands import BandProbe


def fixture(dim, n_up, n_dn, count=64):
    cell = C.make_cell(dim, "square" if dim==2 else "sc", n_up, n_dn, 40)
    x = np.random.default_rng(175).uniform(size=(count,cell.n,dim)) @ cell.A
    return cell, x, BandProbe(cell)


@pytest.mark.parametrize("dim,nu,nd", [(2,21,0),(2,3,4),(3,7,7),(3,0,4)])
def test_all_reflections_and_spin_channels(dim,nu,nd):
    cell,x,p = fixture(dim,nu,nd,8)
    q = np.asarray(list(product(range(1-p.size,p.size), repeat=dim)))
    m = (q*q).sum(1)
    r = x @ (q@cell.B).T
    z = np.exp(1j*r)
    up,down = z[:,:nu].sum(1),z[:,nu:].sum(1)
    cols = p.features(x)
    for i,j in enumerate(p.centers):
        w = np.maximum(0.,1-abs(2*np.sqrt(m)-j))*(m>(36 if dim==2 else 13))
        avg = lambda power: np.average(power,axis=1,weights=w)/cell.n
        np.testing.assert_allclose(cols[:,i],avg(abs(up)**2+abs(down)**2),atol=1e-12)
        if nu and nd:
            np.testing.assert_allclose(cols[:,i+len(p.centers)],avg(2*(up*down.conj()).real),atol=1e-12)
    for y in [x[:,:,::-1], x+[3.5]*dim, -x, x+cell.A[0]]:
        np.testing.assert_allclose(p.features(y),cols,rtol=0,atol=1e-12)
    if dim==2 and nu==21:
        assert 'triad_19_17_25_26' in p.names
    if dim==3:
        for key in ("cubic_charge_466","cubic_charge_888"):
            tri = p.triads[key]
            np.testing.assert_allclose(tri.sum(1),0,atol=1e-12)
            phi = np.exp(1j*(x[0] @ tri.reshape(-1,3).T)).reshape(cell.n,-1,3)
            direct = sum((phi[i,:,0]*phi[j,:,1]*phi[k,:,2]).real
                         for i,j,k in product(range(cell.n),repeat=3) if len({i,j,k})==3)
            np.testing.assert_allclose(cols[0,p.names.index(key)],direct.mean()/cell.n**1.5,atol=1e-12)


def test_chain_split_and_unequal_blocks():
    cell,r,p = fixture(3,7,7,9*17)
    x = r.reshape(9,17,-1)
    f = p.features(r).reshape(9,17,-1)
    idx = p.names.index("opposite_h5")
    e = np.where(np.arange(9)[:,None]<4,1.,-1.)*f[:,:,idx]
    for part in (slice(0,2),slice(2,11),slice(11,None)):
        p.add(x[:,part],e[:,part]*14e-6-0.3)
    report = p.report()
    assert (report['train_chains'],report['test_chains'],report['draws_per_chain'])==(4,5,17)
    scale = f[:4].std(axis=(0,1))
    for key,part in [('train',slice(0,4)), ('test',slice(4,None))]:
        a,y = f[part],e[part]
        stat = 2*((a-a.mean((0,1)))*(y-y.mean())[:,:,None]).mean(1)/scale
        for i,name in enumerate(p.names):
            row = report["gradients"][name]
            np.testing.assert_allclose(row[key],stat[:,i].mean(),rtol=0,atol=1e-10)
            np.testing.assert_allclose(row[key+'_chain_se'],stat[:,i].std(ddof=1)/np.sqrt(len(y)),atol=1e-10)
    got = report["gradients"]["opposite_h5"]
    assert got["train"]>0>got["test"]


def test_unavailable_never_partial():
    assert 'unavailable' in BandProbe(C.make_cell(3,"bcc",7,7,20)).report()
    _,x,p = fixture(2,5,5)
    x = x.reshape(8,8,-1)
    assert 'unavailable' in p.report()
    p.add(x,x[:,:,0])
    assert "gradients" in p.report()
    p.add(x,np.full((8,8),np.nan))
    assert 'unavailable' in p.report()
    assert 'gradients' not in p.report()


def test_no_hidden_subsampling_and_large_shell_fallback():
    cell, x, p = fixture(2,129,0,64)
    from qrec_verify.heg_diagnostics import _distinct_three
    z = p.features(x)
    assert p.triads
    for k,v in p.triads.items():
        np.testing.assert_allclose(z[:,p.names.index(k)],_distinct_three(x,v),atol=2e-11)
    # A change outside the compression positions remains visible to a full profile.
    cell,x,p = fixture(2,21,0,8*32)
    x = x.reshape(8,32,-1)
    col = p.features(x).reshape(8,32,-1)[:,:,p.names.index('charge_h7')]
    y = col.copy()
    y[:,::8] = 0.
    p.add(x,y)
    report = p.report()
    for key in ['train','test']:
        assert report['gradients']['charge_h7'][key] > 0


def test_default_and_opt_in_match():
    import jax
    jax.config.update("jax_enable_x64", True)
    cell = C.make_cell(2,'square',5,0,10)
    mod = C.slater_model(cell)
    opts = dict(seed=973, n_chains=8, n_burn=50, thin=5, block=8,
                min_samples=64, chunk=16, max_seconds=600, log=lambda *_: None)
    lhs = C.collect(mod,{},cell,**opts)
    probe = BandProbe(cell)
    rhs = C.collect(mod,{},cell,**opts,band_probe=probe)
    assert probe.report()['draws_per_chain']==8
    for k,v in lhs.items():
        if isinstance(v,np.ndarray):
            np.testing.assert_array_equal(v,rhs[k])
    assert rhs['repeat_check']==lhs['repeat_check']
