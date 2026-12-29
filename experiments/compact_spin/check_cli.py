"""Run both complete CLI screens on identical inputs, then compare the cards."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

root = Path(__file__).resolve().parents[2]
with TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "spin.py").write_text("""import jax.numpy as jnp

def build(instance):
    def apply(p, x):
        return p['b'] * jnp.sum(x * jnp.roll(x, 1, axis=1), axis=1, dtype=jnp.float64)
    return apply
""")
    np.savez(path / "state.npz", b=np.array(0.12))
    cards = []
    for name, extra in (("dense", []), ("compact", ["--spin-compact"])):
        output = path / (name + ".json")
        cmd = [sys.executable, "op_verify.py", "score", "--instance-file",
               "instances/J1J2/square_16_P_0.5.json", "--state", f"jax:{path}/spin.py:build",
               "--params", str(path / "state.npz"), "--chunk-size", "256", "--seed", "38191",
               "--second", "--spin-chains", "64", "--spin-burn", "128", "--min-samples", "4096",
               "--out", str(output)] + extra
        run = subprocess.run(cmd, cwd=root)
        if run.returncode not in (0, 3):
            run.check_returncode()
        cards.append(json.loads(output.read_text()))
    dense, compact = cards
    for key in ("state_hash", "energy_per_site", "sigma_per_site", "n_burn", "n_samples",
                "status", "qualified", "gates", "repeat_check", "values"):
        assert dense[key] == compact[key], key
    assert compact["n_samples"] == 4096 and compact["n_burn"] == 128
    assert compact["kernel_checks"] and all(c["pass"] and c["control_check"]["pass"]
                                            for c in compact["kernel_checks"])
    assert compact["compact_work"]["samples"] == compact["n_samples"]
    print("Matching screen cards.", compact["compact_work"])
