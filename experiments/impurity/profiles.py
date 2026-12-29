"""Audit normalized singular values of the actual exported tensor trains."""
from pathlib import Path
import json
import numpy as np
from qrec_verify import mps as M


def spectrum(mps):
    # Right-canonical tensors make the entire right basis orthonormal at each cut.
    ts,_=M.right_canonical(mps.tensors())
    carry=np.ones((1,1))
    bonds=[]
    for a in ts[:-1]:
        mat=(carry@a.reshape(a.shape[0],-1)).reshape(-1,a.shape[-1])
        _,s,v=np.linalg.svd(mat,full_matrices=False)
        carry=s[:,None]*v
        p=s**2
        assert abs(p.sum()-1)<1e-9
        live=p[p>0]
        bonds.append(dict(entropy=float(-live@np.log(live)),
                          tail32=float(p[32:].sum()),tail64=float(p[64:].sum())))
    return bonds


if __name__=='__main__':
    records=[]
    for f in sorted(Path('pilot').glob('*.json')):
        d=json.loads(f.read_text())
        m=M.load(str(f.with_suffix('.h5')))
        assert d['exported']==m.sha256 and abs(d['charge_deviation'])<1.e-8
        bonds=spectrum(m)
        record=dict(instance=d['instance'], kind=d['kind'], chi=d['chi'], sweeps=d['sweeps'],
                    seed=d['seed'], energy=d['contracted'], target=d['target'], gap=d['contracted']-d['target'],
                    max_chi=m.chi_max, sector=d['charge_deviation'], imag=d['imag'],
                    entropy_sum=sum(b['entropy'] for b in bonds),
                    tail32_max=max(b['tail32'] for b in bonds),
                    tail64_max=max(b['tail64'] for b in bonds),
                    sha256=m.sha256, site_order=m.order.tolist(), cuts=bonds)
        print(f.stem,record['gap'],record['entropy_sum'],record['tail32_max'],record['tail64_max'])
        records.append(record)
    Path('profiles.json').write_text(json.dumps(records,indent=2)+'\n')
