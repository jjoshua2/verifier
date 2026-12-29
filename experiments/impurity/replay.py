"""One independent research measurement per process. Hash the supplied file before loading."""
import argparse
import json
from pathlib import Path

from qrec_verify import instance as I, mps as M

ENTRIES = {
    82: ('TB-DMFT_9','8e9906aac282bb7fd4780d12e7574bdec85c21204f7594e83f8ab16862e857fc'),
    84: ('TB-DMFT-SOC_9','65d8558ad0e61b5812266c7a5fa881b4ab20f62655a30610ec7586fb16553460'),
    119: ('TB-DMFT_19','42f02bfe8ec6189320531b2ff906db520effd1c35f2198a4ec39b1f0c1bd280a'),
}


def run(pr, path, seed, out):
    name, digest = ENTRIES[pr]
    if M.file_sha256(path) != digest:
        raise ValueError(f'not the archived #{pr} checkpoint')
    inst = I.load('Impurity/' + name)
    card = M.evaluate(inst,path,n_samples=512,seed=seed,variance='no')
    if card['state_hash'] != digest:
        raise ValueError('checkpoint changed')
    with out.open('x') as f:
        json.dump(card,f,indent=2,allow_nan=False)
        f.write('\n')
    if card['status']!='pass' or card.get('n_samples')!=512:
        raise SystemExit('inspect the saved card, one or more checks did not pass')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pr',type=int,choices=ENTRIES)
    parser.add_argument('checkpoint')
    parser.add_argument('seed',type=int)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.pr,args.checkpoint,args.seed,args.out)
