"""Rebuild the shuriken 216 holdout weights from the frozen transfer experiment."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from qrec_verify.hamiltonians import spin_lattice

root = Path(sys.argv[1]).resolve()
tag = "hold-shuriken_216-116891"
inst = json.loads((root / "instances/Heisenberg/shuriken_216_P.json").read_text())
with np.load(root / "out" / (tag + ".npz")) as trial:
    info = json.loads(str(trial["info"]))
source = root / "extend/shuriken_216.npz"
assert hashlib.sha256(source.read_bytes()).hexdigest() == info["sha256"]
lattice = spin_lattice(inst)
K = np.zeros((216, 216))
for group, coupling in (("nn", "J1"), ("nnn", "J2")):
    for i, j, _ in lattice[group]:
        K[i, j] += lattice[coupling]
        K[j, i] += lattice[coupling]
with np.load(source) as state:
    t, m, _, s, w = state["tw"][:5]
    weights = dict(f=state["f"], K=K, t=t * info["scale"], m=m, s=s * info["quadratic"], w=w)
dest = root / "checks" / (tag + "-weights.npz")
if dest.exists():
    with np.load(dest) as saved:
        for k, v in weights.items():
            np.testing.assert_array_equal(v, saved[k])
else:
    np.savez_compressed(dest, **weights)
print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())
