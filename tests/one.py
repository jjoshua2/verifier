"""Part K of M of the NetKet checks of tests/test_physics.py, or one check of tests/test_mps.py, each in a process of its own:
together they need more memory than a GitHub machine has."""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
if sys.argv[1] == "run":
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    import jax
    jax.config.update("jax_enable_x64", True)
    mod = __import__(sys.argv[2])
    if sys.argv[3] == "nk_chem_large":             # an hour on a CPU and 4 to 7 s a sweep: a shorter burn-in and budget
        from qrec_verify import score as SC
        SC.FERMION, full = dict(SC.FERMION, n_burn=32), SC.evaluate

        def pieces(f):                             # 2048 configurations at once take more than 16 GB
            import numpy as np
            return lambda v, x: np.concatenate([np.asarray(f(v, x[i:i + 128])) for i in range(0, len(x), 128)])
        SC.evaluate = lambda *a, **k: full(*a, **dict(k, min_samples=8192, kernel=pieces(k["kernel"])))
    r = getattr(mod, sys.argv[3])()
    if sys.argv[3] == "tp_j1j2_snake":
        mod.tp_cli_combine(r)
    sys.exit()
k, m = map(int, sys.argv[2].split("/"))
sys.path[:0] = [str(HERE), str(HERE.parent)]
names = ["nk_chem_large"] if k == 0 else [f.__name__ for f in __import__("test_physics").NETKET_TESTS
                                                 if f.__name__ != "nk_chem_large"]
bad = 0
for name in names[max(k - 1, 0)::m]:
    code = subprocess.run([sys.executable, "-u", __file__, "run", "test_physics", name]).returncode
    bad += code != 0
    print("PASS" if code == 0 else f"FAIL ({code})", name, flush=True)
sys.exit(bad)
