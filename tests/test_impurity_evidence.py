"""A short or skipped impurity sampling check cannot support a research pair."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from qrec_verify import impurity as IM, instance as I, research as R, mps as M
from op_verify import combine


def pair(tmp_path):
    inst = I.load('Impurity/TB-DMFT-SOC_9')
    f = tmp_path / 'fixture'
    f.write_bytes(b'research audit fixture')
    meta = R.provenance(inst, SimpleNamespace(cmd='mps-score', mps=f))
    assert meta['hamiltonian_sha256'] == R.file_digest(IM.file_for(inst))
    cards = []
    for seed in [14, 17]:
        s = dict(n_samples=512, seed=seed, z=0., mean_total=-112., stderr_total=0.1,
                 imag_mean=0., imag_stderr=0.1, imag_max=2.)
        card = dict(kind='mps', instance_id=inst['instance_id'], seed=seed,
                    state_hash=meta['checkpoint_sha256'], method='exact MPS contraction',
                    deterministic=True, status='pass', qualified=True, sigma_per_site=0.,
                    sigma_total=0., energy_total=-112., energy_per_site=-112., sampling=s,
                    n_samples=512, gates=[dict(name=k, status='pass') for k in
                    ('format', 'size', 'real', 'sector', 'stated energy', 'sampling')])
        R.stamp(inst, card, deepcopy(meta))
        cards.append(card)
    return inst, *cards


def test_bound_input(tmp_path):
    inst, a, b = pair(tmp_path)
    assert combine(inst, a, b)['verified']
    for card in (a, b):
        card['research']['hamiltonian_sha256'] = '0'*64
    assert not combine(inst, a, b)['verified']


@pytest.mark.parametrize('fault', ['missing', 'warning', 'short', 'seed', 'imag', 'nan',
                                   'stale_z', 'stderr', 'truncated', 'count', 'bool'])
def test_cross_check(tmp_path, fault):
    inst, a, b = pair(tmp_path)
    s = a['sampling']
    if fault == 'missing':
        del a['sampling']
    elif fault == 'warning':
        a['gates'][-1]['status'] = 'warn'
    elif fault == 'short':
        a['n_samples'] = s['n_samples'] = 511
    elif fault == 'seed':
        s['seed'] = b['seed']
    elif fault == 'imag':
        s['imag_mean'] = 0.5
    elif fault == 'nan':
        s['imag_max'] = float('nan')
    elif fault == 'stale_z':
        s['mean_total'] += 1.
    elif fault == 'stderr':
        s['stderr_total'] = -1.
    elif fault == 'truncated':
        del s['imag_stderr']
    elif fault == 'count':
        a['n_samples'] += 1
    elif fault == 'bool':
        s['seed'] = True
    assert not R.full_budget(inst, a)
    assert not combine(inst, a, b)['verified']


def test_sector():
    assert M.sector_targets(I.load('Impurity/TB-DMFT-SOC_9')) == {'n_total':36}
    assert M.sector_targets(I.load('Impurity/TB-DMFT_9')) == {'n_up':19,'n_dn':19}


def test_constant_cross_check(tmp_path):
    import numpy as np
    e = -63.62972443004869
    values = np.full(512, e)
    assert M._sample_moments(values) == (e, 0.)
    values[-1] = np.nextafter(e, 0.)
    assert M._sample_moments(values)[1] > 0
    inst, a, b = pair(tmp_path)
    a['sampling'].update(stderr_total=0., mean_total=-112., z=0.)
    assert combine(inst, a, b)['verified']
    a['sampling']['mean_total'] += 1.e-5
    assert not combine(inst, a, b)['verified']
