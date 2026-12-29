"""Compare TeNPy graph choices with the same start and external energy calculation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests'))
import xcheck_impurity_tenpy as X
from qrec_verify import instance as I, mps as M, mps_blocks as B


def run(nb, chi, sweeps, layout, graph, output, sector='even', seed=7290):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.random.seed(seed)
    inst = I.load(f'Impurity/TB-DMFT-SOC_{nb}')
    path = str(output/'state.h5')
    args = dict(real_soc=sector != 'complex', block_parity=True, opposite=sector == 'odd',
                layout=layout, grouped=graph == 'grouped', compute_variance=False)
    info = X.run(inst, chi, sweeps, save_mps=path, **args)
    m = M.load(path, inst)
    energies = []
    for group in (False, True):
        op = M.build_impurity_mpo(inst, m.order, group_bath=group)
        res = B.contract(B.Plan(m.tensor, m.n_sites, op.W, m.basis))
        assert abs(res['imag']) < 1e-10
        energies.append(res['value'])
    q = M.charge_mpo(m.basis, m.n_sites, M.sector_targets(inst))
    dev = B.contract(B.Plan(m.tensor, m.n_sites, q.W, m.basis))['value']
    assert abs(dev) < 1e-8 and abs(energies[0]-energies[1]) < 1e-10
    target = I.target(inst)['energy']
    row = dict(instance=inst['instance_id'], chi=chi, sweeps=sweeps, layout=layout, graph=graph,
               seed=seed, sector=sector, contracted=energies[0], second=energies[1], target=target,
               gap=energies[0]-target, charge_deviation=dev, exported=m.sha256,
               stored=m.attrs['energy'], **{k:info[k] for k in
               ('build_s','solve_s','cpu_s','sweeps_done','width')})
    print(row)
    (output/'state.json').write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('nb', type=int, choices=[9,19])
    parser.add_argument('chi', type=int)
    parser.add_argument('sweeps', type=int)
    parser.add_argument('layout', choices=['arms','wings','original'])
    parser.add_argument('graph', choices=['grouped','stock'])
    parser.add_argument('output')
    parser.add_argument('--sector', choices=['even','odd','complex'], default='even')
    parser.add_argument('--seed', type=int, default=7290)
    run(**vars(parser.parse_args()))
