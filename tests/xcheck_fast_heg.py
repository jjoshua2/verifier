"""Repeat the capped SJB regression against open-problems PR 39 on Linux AVX-512.

python tests/xcheck_fast_heg.py /path/to/open-problems
The local repo must contain the two pinned commits below. No network calls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

KERNEL = "ea71ce1ace96bb6ca8702ebbed02cd8bf25f66d9"
ENTRY = "054dba7cad4332cb6e9668a8f1366adbdc4c3e68"
CHECKPOINT = "c66b5f4bf509cf570346433c9820421f4e29cfb898f08f67ae1f9022968e3a94"
ROOT = Path(__file__).resolve().parents[1]


def check(read):
    inst = dict(instance_id="HEG2D/square_21_P_21_0_40", model="HEG2D", lattice="square", n_sites=21,
                boundary="P", params={"N_up": 21, "N_dn": 0, "rs": 40, "twist": "Gamma"}, rows=[])
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for file in ("par.py", "sjb2d.cpp", "hv.hpp", "drive.hpp"):
            (d / file).write_bytes(read(KERNEL, "research/fast-heg/kernels/" + file))
        for file in ("state.py", "params.npz"):
            (d / file).write_bytes(read(ENTRY, "research/heg2d-refit-21p40-muse/" + file))
        if hashlib.sha256((d / "params.npz").read_bytes()).hexdigest() != CHECKPOINT:
            raise ValueError("PR 39 checkpoint changed")
        (d / "instance.json").write_text(json.dumps(inst))
        sys.path.insert(0, tmp)
        try:
            import par
            params = dict(np.load(d / "params.npz", allow_pickle=False))
            P = par.Par()
            kernel = par.Kern(par.sjb(P, inst, params), P, 42)
            x = np.random.default_rng(913).random((8, 42)) * P.L
            sign, logabs = kernel.logpsi(x)
            logabs2, lap, g2 = kernel.lap(x)
            np.testing.assert_allclose(logabs, logabs2, atol=1e-10, rtol=0)
            np.savez(d / "fast.npz", x=x, logpsi=logabs + 1j*np.angle(sign+0j), kinetic=-0.5*(lap+g2))
        finally:
            sys.path.pop(0)
        subprocess.run([sys.executable, str(ROOT / "op_verify.py"), "compare-evaluators",
                        "--instance-file", "instance.json", "--state", "jax:state.py:build",
                        "--params", "params.npz", "--configs", "fast.npz", "--atol", "1e-8", "--rtol", "1e-8"],
                       cwd=tmp, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repository", type=Path)
    repo = ap.parse_args().repository
    check(lambda ref, path: subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{path}"]))
