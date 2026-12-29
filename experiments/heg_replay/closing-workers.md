# CPU replay of both packaged kinetic calculations

To exercise the worker change on the trusted archive from this checkout, use the
[extracted folder d](README.md) and run from the verifier root.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH="$PWD" python experiments/heg_replay/check_workers.py "$d" > gate.json
python -m pytest -q tests/test_heg_closing_workers.py
```

This exercises the actual kinetic check on four ordinary archived positions, with
one row per call and four workers. Compare the captured vectors with the matching
rows in the ordered worker experiment at research-stable f5db30b3. The timing
includes compilation. The test has no production uncertainty, burn or score.
The synthetic tests use all 256 rows with an uneven chunk size, inject errors into
the recorded and independently calculated values and compare serial and threaded
diagnostics in both orders.
