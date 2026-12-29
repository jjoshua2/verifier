# Repeated C inputs in the first NetKet spin estimator

**Research 2.9.1.** Add `--spin-host-dedup` to a new C spin pair to test
this option. It can be combined with `--spin-guide FILE --spin-hybrid` and
the independent `--spin-compact` option on the second score. Keep existing
pairs frozen. The ordinary estimator remains the default.

NetKet pads a batch of spin connections to a common length. Many consecutive
rows can be the exact same configuration. A deterministic C log-amplitude
routine must return the same complex result for each copy, independently of
row position and batch size. The dedicated energy callback evaluates one
row per consecutive run and immediately restores every copy to its original
position. It compares all spin entries, with no hash, tolerance or assumption
about which matrix elements vanish. It retains no cache across calls.
NetKet still constructs the connections and performs the reduction in the
original order. Repeated observations retain their full multiplicity.

The original model still handles every transition, sampled log amplitude,
repeat test and independent dense energy check. The second estimator receives
no deduplicated inputs. The pair records its opt-in on both cards. The first
card also records the number of energy callbacks and requested and evaluated
rows. The audit checks the framework, variant and work counts. Use only with
a deterministic, row-independent C host. A batch-dependent implementation
violates that contract and spot checks cannot detect every possible violation.

## Initial square 196 test on v1 inputs

[Raw results](benchmark.json) · [Code](bench.py)

The [frozen square-196 host](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer/entry)
ran with process isolation, three OpenMP threads, 8,192-row host chunks and
4,096-row NetKet chunks. A cold batch included three near-node inputs and
29 archived rows. Four warm batches used predetermined positions in the
first half of the [original 256-chain screen](../spin_production/FULL_WIDTH.md).
These fixed-input timings predate the v2 guide refresh. The NetKet energy
code is the same. The combined sampler test uses the revised protocol.
The order of the two modes alternated. Both modes evaluated the identical
complex local energies on all 160 configurations. The 128 fresh values also
agreed with the offline solver within 3.75e−13 in S·S units per site.

| Warm observations | C rows | Seconds by batch | Total seconds |
| --- | ---: | --- | ---: |
| Ordinary NetKet | 100,608 | 35.34, 26.79, 15.01, 15.73 | 92.86 |
| Same kernel with run compression | 57,196 | 17.20, 15.11, 27.27, 17.24 | 76.82 |

This saves 43.1% of C inputs. The aggregate wall-time ratio was 1.21×.
Other work shared the CPU. Two of four batches were slower with the change.
The row saving depends on the operator, chunk size and state. No timing here
covers a complete score or the sampling step.

Use the [square build](../spin_production/README.md#reproduce) and the
archived full.npz or reproduce the screen. From this branch run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE JAX_ENABLE_X64=true
OMP_NUM_THREADS=3 python experiments/spin_host/bench.py "$ENTRY" experiments/spin_production/full.npz
OMP_NUM_THREADS=1 python -m pytest -q tests/test_spin_host.py
```

## Square 196 on hybrid v2

The [fixed replay](benchmark_v2.json) covers one predetermined draw from
each of the 256 chains of the [v2 screen](../spin_production/refreshed).
A separate stress batch includes all eight extreme energies, three near-node
inputs and 21 archived controls. All 288 complex energies matched ordinary
NetKet exactly. The maximum discrepancy from the independent JAX replay of
the eight extremes was 3.49e−12 per site. An initial indexing error in the
diagnostic stopped before evaluation. The archive numbers draws starting at
one and chains starting at zero.

| Warm draws, four OpenMP threads | C rows | Total seconds |
| --- | ---: | ---: |
| Ordinary | 201,216 | 121.19 |
| Reusing identical inputs | 114,800 | 72.39 |

All eight warm batches were faster. The stable comparison is the 42.95%
reduction in inputs. The 1.67× ratio of aggregate times includes shared CPU
load, and applies only to these local energy calculations.

A [live test](live.json) also used two corrected guide steps followed by one
fresh v2 draw from each of 32 chains, seed 96341803. Both energy callbacks
received the same NetKet sample cache. All complex energies matched exactly
and the full-state probability check was exact. Independent dense checks
passed on all 32 with maximum absolute difference 1.71e−13 in total Pauli
energy. This is an integration check with abbreviated warm-up. It gives no
evidence of convergence or score.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE JAX_ENABLE_X64=true
OMP_NUM_THREADS=4 python experiments/spin_host/bench.py "$ENTRY" experiments/spin_production/refreshed/full.npz --v2
OMP_NUM_THREADS=2 python experiments/spin_host/live.py "$ENTRY"
```
