"""Compare exact star regrouping on both sides of each impurity to the original MPO."""
import csv
import json
from pathlib import Path
from time import perf_counter
from qrec_verify import instance as I, mps as M, mps_blocks as B


def measure(path):
    trial = json.loads(path.read_text())
    inst = I.load(trial['instance'])
    state = M.load(str(path.with_suffix('.h5')), inst)
    assert state.sha256 == trial['exported']
    row = dict(trial=path.stem, sha256=state.sha256)
    for key, flag in [('original', False), ('grouped', True)]:
        mpo = M.build_impurity_mpo(inst, state.order, group_bath=flag)
        plan = B.Plan(state.tensor, state.n_sites, mpo.W, state.basis)
        cost = plan.cost()
        start = perf_counter()
        out = B.contract(plan)
        elapsed = perf_counter() - start
        row.update({key + '_' + k: v for k, v in dict(width=max(mpo.bond_dims),
                   tflop=cost['tflop'], gb=cost['gb'], seconds=elapsed,
                   energy=out['value'], imag=out['imag']).items()})
        assert abs(out['value'] - trial['contracted']) < 1e-10 and abs(out['imag']) < 1e-10
        del plan
    assert row['grouped_width'] <= 2 + 4*3 + 6*2
    return row


if __name__ == '__main__':
    with open('operator_cost.csv','w') as f:
        writer = None
        for p in sorted(Path('pilot').glob('*.json')):
            row = measure(p)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            print(p.stem, row['original_width'], row['grouped_width'],
                  row['original_tflop']/row['grouped_tflop'])
