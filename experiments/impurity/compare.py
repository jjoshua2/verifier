"""Rebuild one ordering trial. Run from the repository root, with PYTHONPATH=."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
import xcheck_impurity_tenpy as X
from qrec_verify import instance as I, mps as M, mps_blocks as B


def run(nb, chi, sweeps, kind, soc):
    if soc:
        layout = kind if kind in ('arms','energy','wings','strong','alternate') else 'original'
        if layout == 'original' and kind not in ('real','complex','odd','plain'):
            raise ValueError('unknown SOC case')
        kwargs = dict(layout=layout, real_soc=kind not in ('complex','plain'),
                      block_parity=kind!='plain', opposite=kind=='odd')
    else:
        kwargs = dict(layout=kind)
    inst = I.load('Impurity/TB-DMFT' + ('-SOC' if soc else '') + '_' + str(nb))
    Path('pilot').mkdir(exist_ok=True)
    name = 'pilot/' + ('' if soc else 'tb-') + f'{nb}-{chi}-{sweeps}-{kind}'
    if any(Path(name + ext).exists() for ext in ('.json','.h5')):
        raise FileExistsError(name)
    np.random.seed(7290)
    X.run(inst,chi,sweeps,save_mps=name+'.h5',compute_variance=False,**kwargs)
    m = M.load(name+'.h5',inst)
    h = M.build_mpo(inst,m.order)
    c = B.contract(B.Plan(m.tensor,m.n_sites,h.W,m.basis))
    q = M.charge_mpo(m.basis,m.n_sites,M.sector_targets(inst))
    charge = B.contract(B.Plan(m.tensor,m.n_sites,q.W,m.basis))
    if not (abs(charge['value']) < 1e-8 and abs(c['imag']) < 1e-10):
        raise ValueError('invalid charge or complex expectation')
    row = dict(instance=inst['instance_id'],chi=chi,kind=kind,seed=7290,sweeps=sweeps,
               contracted=c['value'],imag=c['imag'],charge_deviation=charge['value'],
               exported=m.sha256,target=I.target(inst)['energy'],stored=m.attrs['energy'])
    print(row)
    Path(name+'.json').write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('nb',type=int,choices=[9,19])
    parser.add_argument('chi',type=int)
    parser.add_argument('sweeps',type=int)
    parser.add_argument('kind')
    parser.add_argument('--no-soc',action='store_true')
    args = parser.parse_args()
    run(args.nb,args.chi,args.sweeps,args.kind,not args.no_soc)
