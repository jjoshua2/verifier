"""Evaluate log amplitudes of the held-out archive with the same isolated host."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import external


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    inst = json.loads((args.entry/"instance.json").read_text())
    x = np.load(args.heldout)["xs"]
    state = external.load_state("c:" + str(args.entry/"square.so"),
                                str(args.entry/"square.dat"), inst, chunk=8192)
    try:
        y = state.host(x)
        assert np.isfinite(y).all()
        np.savez_compressed(args.out, logabs=y.real, sha256=hashlib.sha256(x.tobytes()).hexdigest())
    finally:
        state.close()
