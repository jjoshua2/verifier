"""Recheck a complete ordering trial, including Born sampling, on a fresh seed."""
import argparse
import json
from pathlib import Path

from qrec_verify import instance as I, mps as M


def score(path, seed, samples, out):
    row = json.loads(path.with_suffix('.json').read_text())
    inst = I.load(row['instance'])
    if M.file_sha256(str(path)) != row['exported']:
        raise ValueError('trial HDF5 and JSON do not match')
    card = M.evaluate(inst, str(path), n_samples=samples, seed=seed, variance='no')
    with out.open('x') as f:
        json.dump(card, f, indent=2, allow_nan=False)
        f.write('\n')
    if (card['status'] != 'pass' or card['state_hash'] != row['exported']
            or card['n_samples'] != samples
            or not abs(row['contracted'] - card['energy_total']) < 1e-10):
        raise SystemExit('check the saved card against the pilot row')
    print(card['status'], card['sampling'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, default=7345)
    parser.add_argument('--samples', type=int, default=512)
    args = parser.parse_args()
    score(args.path, args.seed, args.samples, args.out)
