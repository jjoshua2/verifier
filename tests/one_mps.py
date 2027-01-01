"""One TeNPy check of tests/test_mps.py in a process of its own: a GitHub machine has too little memory for all of them."""
import sys
import jax
jax.config.update("jax_enable_x64", True)
import test_mps as T
r = getattr(T, sys.argv[1])()
if sys.argv[1] == "tp_j1j2_snake":
    T.tp_cli_combine(r)
print("PASS", sys.argv[1])
