"""Resample the 16 matched timings as pairs, including any full replays."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
report = json.loads((here / 'compare.json').read_bytes())
assert report['seed'] == 1963037
assert report['paths']['mixed']['rows'] == 4096


def summary(metric):
    x, y = (np.array(metric[k]) for k in ('base', 'optimized'))
    assert len(x) == len(y)
    savings = 1 - np.median(y)/np.median(x)
    indices = np.random.default_rng(report['seed']).integers(len(x), size=(10000, len(x)))
    samples = 1 - np.median(y[indices], axis=1) / np.median(x[indices], axis=1)
    return dict(batches=len(x), faster=int((y < x).sum()), base_median_s=float(np.median(x)),
                candidate_median_s=float(np.median(y)), median_saving=float(savings),
                pooled_saving=float(1-y.sum()/x.sum()), paired_95=np.quantile(samples, [.025, .975]).tolist())


results = {k: {unit: summary(r[unit]) for unit in ('cpu', 'wall')} for k, r in report['paths'].items()}
cpu = results['mixed']['cpu']
results['speed_gate'] = cpu['median_saving'] >= .05 and cpu['paired_95'][0] > 0
print(json.dumps(results, indent=2))
