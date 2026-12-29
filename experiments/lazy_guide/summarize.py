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
    assert d['paths']['mixed']['replays']==a['replays']
    assert all(b[0]['sha256']==b[1]['sha256'] for b in read('scheduling')['rows'])
    result = {k:{m:paired(v[m]) for m in ('cpu','wall')} for k,v in d['paths'].items()}
    result['scheduling'] = scheduling(read('scheduling'))
    w = read('warm')
    assert w['rng_streams_matched'] and w['chains']*w['replicas']==4096
    assert all(w[k]==a[k] for k in ('base','optimized'))
    result['full_width_wall'] = paired(w['seconds'])
    result['full_width_components'] = {k:{m:sum(r[m] for r in rows) for m in rows[0]}
                                      for k,rows in w['components'].items()}
    print(json.dumps(result,indent=2,allow_nan=False))
