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
    r = getattr(mod, sys.argv[3])()
    if sys.argv[3] == "tp_j1j2_snake":
        mod.tp_cli_combine(r)
    sys.exit()
k, m = map(int, sys.argv[2].split("/"))
sys.path[:0] = [str(HERE), str(HERE.parent)]
names = [f.__name__ for f in __import__("test_physics").NETKET_TESTS]
bad = 0
for name in names[k - 1::m]:
    code = subprocess.run([sys.executable, "-u", __file__, "run", "test_physics", name]).returncode
    bad += code != 0
    print("PASS" if code == 0 else f"FAIL ({code})", name, flush=True)
sys.exit(bad)
