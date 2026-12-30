"""Recompute the timing diagnostics from the accompanying JSON files."""
import json
import pathlib

import numpy as np

here = pathlib.Path(__file__).resolve().parent


def read(name):
    return json.loads((here / (name + '.json')).read_bytes())


def paired(metric):
    x, y = [np.array(metric[k]) for k in ('base','optimized')]
    idx = np.random.default_rng(97634021).integers(len(x), size=(10000,len(x)))
    savings = 1 - np.median(y[idx], axis=1) / np.median(x[idx], axis=1)
    return dict(base_s=float(np.median(x)), candidate_s=float(np.median(y)),
                median_saving=float(1 - np.median(y) / np.median(x)),
                pooled_saving=float(1 - y.sum() / x.sum()),
                faster=int((y < x).sum()), batches=len(x),
                paired_bootstrap_95=np.quantile(savings,[.025,.975]).tolist())


def scheduling(log):
    out = {}
    for priority in (0,6):
        rows = [r for batch in log['rows'] for r in batch if r['nice']==priority]
        assert len(rows)==4
        cpu,wall,wait = [sum(r[k] for r in rows) for k in ('cpu_s','seconds','queue_s')]
        out[str(priority)] = dict(cpu_s=cpu, wall_s=wall, queue_s=wait, queue_fraction=wait/wall)
    return out


if __name__ == '__main__':
    d = read('compare')
    a = read('decisions')
    assert a['identical'] and a['events']==196*(a['paths']+a['replays'])
    assert all(d[k]==a[k] for k in ('seed','base','optimized'))
    assert a['seed']==97634021 and a['paths']==d['paths']['mixed']['rows']==4096
    assert d['paths']['mixed']['replays']==a['replays']
    sched = read('scheduling')
    assert sched['source']==d['base'] and sched['hot']==d['hot']
    assert all(b[0]['sha256']==b[1]['sha256'] for b in sched['rows'])
    result = {k:{m:paired(v[m]) for m in ('cpu','wall')} for k,v in d['paths'].items()}
    result['scheduling'] = scheduling(sched)
    w = read('warm')
    assert w['rng_streams_matched'] and (w['chains'], w['replicas'])==(256, 16)
    assert w['seed']==97634029 and w['hashes']['state.npz']==d['guide']
    assert w['matched']['sweeps']==w['matched']['reference_paths']==4
    assert w['matched']['inner_attempts']==196*4096*4
    assert w['matched']['direct_attempts']==4096*4
    assert w['matched']['repeat_max']<=1.e-8 and w['matched']['max_final_error']<=1.e-8
    assert all(w[k]==a[k] for k in ('base','optimized'))
    totals = {k:sum(s) for k,s in w['seconds'].items()}
    assert all(len(rows)==len(w['seconds'][k])==4 for k, rows in w['components'].items())
    # Four successive steps include a boundary recheck. They are not independent batches.
    result['full_width_wall'] = dict(total_s=totals, pooled_saving=1-totals['optimized']/totals['base'])
    result['full_width_components'] = {k:{m:sum(r[m] for r in rows) for m in rows[0]}
                                      for k,rows in w['components'].items()}
    print(json.dumps(result,indent=2,allow_nan=False))
