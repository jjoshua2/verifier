"""Fixed-input measurement on frozen JAX spin states. No chains are advanced."""
from pathlib import Path
import sys, json, time, hashlib
import numpy as np
import jax
from qrec_verify import score as S, hamiltonians as H, instance as I

jax.config.update("jax_enable_x64",True)
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
import transferred
from entry import state

cases = [(64,'c-pyrochlore-2x2x4_64-70219'),(96,'c-shuriken_96-70219'),
         (196,'valid-395041'), (216,'hold-shuriken_216-116891'), (384,'resid-shuriken_384-902071')]
def compare(n, tag):
    if n==196:
        p=root/'entry/state.npz'
        inst=json.loads((root/'entry/instance.json').read_text())
    else:
        p=root/f'checks/{tag}-weights.npz'
        name='pyrochlore-2x2x4_64' if n==64 else f'shuriken_{n}'
        inst=json.loads((root/f'instances/Heisenberg/{name}_P.json').read_text())
    variables=dict(np.load(p))
    op=H.build(inst)
    class LogPsi:
        apply=staticmethod((state if n==196 else transferred).build(inst))
    z=np.load(root/f'out/{tag}.npz')
    e=z['o'][...,4].ravel()/n
    ids=[int(e.argmin()),int(e.argmax())]+list(range({64:30,96:30,196:6,216:6,384:1}[n]))
    xs=z['xs'].reshape(-1,n)[ids]
    # Count rows including each partial final chunk. Use the original grouping.
    chunk=256
    size=int(op.hamiltonian.max_conn_size)
    per=max(1,4*chunk//size)
    padded=lambda k: chunk*((k+chunk-1)//chunk)
    baseline=sum(padded(len(xs[i:i+per]))+padded(len(xs[i:i+per])*size) for i in range(0,len(xs),per))
    old=S.own_local_energy_fn(op,LogPsi,chunk)
    new=S.own_local_energy_fn(op,LogPsi,chunk,compact=True)
    results=[]
    for fn in (old,new,new,old,old,new):
        start=time.perf_counter()
        y=fn(variables,xs)
        z0=fn.zero_mean.pop()
        dt=time.perf_counter()-start
        if not results:
            ref,ctrl=y,z0
        np.testing.assert_allclose(y,ref,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(z0,ctrl,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(y/I.per_site_divisor(inst),e[ids],rtol=0,atol=1e-7)
        results.append(dict(seconds=dt,energy_error=float(abs(y-ref).max()),
                       control_error=float(abs(z0-ctrl).max()),
                       native_error_per_site=float(abs(y/I.per_site_divisor(inst)-e[ids]).max())))
    assert new.compact_work["samples"]==len(xs)*3
    return dict(instance=inst['instance_id'],params_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                indices=ids,rows_standard=baseline,rows_compact=new.compact_work['model_rows']//3,
                padding_skipped=new.compact_work['padding_skipped']//3,chunk=chunk,
                sequence=['dense warmup','compact warmup','compact','dense','dense','compact'],
                results=results,speedup=(results[3]['seconds']+results[4]['seconds'])/
                                       (results[2]['seconds']+results[5]['seconds']))
for n,tag in cases:
    if len(sys.argv)==2 or str(n) in sys.argv[2:]:
        print(json.dumps(compare(n,tag),allow_nan=False),flush=True)
        jax.clear_caches()
