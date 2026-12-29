# FP64 guide timing on square 196

This proposal targets the most expensive part of warm-up for
[the frozen signed state](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer/entry).
The [reservation](https://github.com/jjoshua2/open-problems/blob/a7a430ec4be1dc705dac9d069be79cbbd7df0e4d/claims/X-spin-634-burn-kernel.md)
requires identical decisions, endpoints, counters and errors and at least 5%
lower median guide time on held-out work. Keep the current pair on 2.9.1.

## What changes

The 98-column matrices use 104 columns of scratch storage. The block updates
have stride 200 for 196 live entries. Six rows of each FP64 matrix product
share loads, following the public square host. The independent LU check
keeps partial pivoting and divides by the actual pivot. It computes the
multipliers as a vector and only consumes the live trailing matrix.
The spin array still has 196 sites and each temperature still uses all 196
proposals. The full-state callback and the acceptance code are unchanged.

The verifier still runs 4,096 corrected warm-up sweeps plus 16 ordinary
sweeps. No shortened warm-up, modified target, reduced precision, looser
tolerance, dropped paths or new seeds on failure. This kernel also runs
in hybrid production. The benchmark concerns warm-up only.

## Held-out checks

Development used a separate stream (6820391) to time several versions.
A profile attributed roughly one third each to rebuilding, updating and
checking determinants. Padding just the dense LU matrix was inconsistent.
The timed candidate combines all three changes. Results below are from
a shared Xeon Platinum 8573C, GCC 14.2, native vectorization.

[Fixed paths](paths.json) used seed 96341849 and one thread with alternating
order. The calls include hot configurations and fresh random balanced
starts. Endpoints and all six per-path values matched byte for byte,
including 68 dense replays. All 16 mixed batches got faster.

| Calls | Rows | Median CPU seconds per batch, 2.9.1 | Candidate | Batch size |
| --- | ---: | ---: | ---: | ---: |
| Corrected guide proposals before outer acceptance | 4,096 | 1.800 | 1.488 | 256 |
| Forced independent LU path | 128 | 0.986 | 0.827 | 32 |
| Direct exchange only | 1,024 | 0.00221 | 0.00268 | 256 |

The median guide time fell 17.3%. The tiny direct-only calls slowed in all
four batches, adding 1.36 ms in total. Timings exclude compilation.
The [decision audit](events.json) separately instruments temporary copies
to check every selected ordered pair, reference replay flag and acceptance
bit. No instrumentation runs in the verifier or in timed calls.

[Full-width check](warm.json) used fresh seed 96341863 with 256 chains,
16 temperatures, six OpenMP threads and the isolated C state. It compared
the first four actual corrected steps with independent full-state corrections,
temperature swaps and a boundary sync. The base and candidate alternated
order each step. The states, full probabilities, temperatures, movement
arrays and counters matched after each sweep. This includes 3,211,264
inner proposals, 231 dense replays and 16,384 direct attempts. The largest
post-replay error was 9.87e−9 with the same 1e−8 tolerance. The full-state
boundary check had zero difference.

| Wall seconds | Sweep 1 | 2 | 3 | 4 including sync | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.9.1 | 19.35 | 18.90 | 13.63 | 14.26 | 66.15 |
| Candidate | 15.02 | 17.42 | 11.00 | 12.97 | 56.41 |

This saves 14.7% of the observed guided time. At those rates, 4,096 guided
steps would take 18.8 and 16.0 hours, excluding the 16 ordinary sweeps and
startup. This is only a four-step projection. The earlier 27.37-hour
[estimate](https://github.com/jjoshua2/open-problems/blob/research-index/log/2026-12-29-X-sq196-06-634-guided-burn-timing-Hubbard.md)
used another host, one thread and an older verifier. Applying the percentage
only to its guided portion would give about 23.6 hours including the
ordinary sweeps. Neither projection is a measured long run. These comparisons
test numerical equivalence on this compiler and CPU. Other toolchains may
contract floating-point operations differently. Recheck before adoption.

## Reproduce

Use the [square build](../spin_production/README.md#reproduce) and the same
checkpoint. The baseline C++ file must be the reviewed version. Run from
the repository root with the pinned Python dependencies.

```sh
git show 0cc96966e85493fce7f28d19c43e365bd15eec0d:qrec_verify/guide.cpp > /tmp/guide291.cpp
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE JAX_ENABLE_X64=true
exp=experiments/spin_guide_cpu
hot=experiments/spin_production/hot.npz
OMP_NUM_THREADS=1 python "$exp/compare.py" /tmp/guide291.cpp "$ENTRY" "$hot"
OMP_NUM_THREADS=1 python "$exp/decisions.py" /tmp/guide291.cpp "$ENTRY" "$hot"
OMP_NUM_THREADS=6 python "$exp/warm.py" /tmp/guide291.cpp "$ENTRY"
OMP_NUM_THREADS=1 python -m pytest -q tests/test_guided.py tests/test_spin_hybrid.py tests/test_spin_host.py::test_compatible_with_hybrid_and_independent_second
```
