# Compact spin estimator

Use `--spin-compact` on this fork for expensive spin wavefunctions. Add
`--spin-diagnostics` to observe chain and tail behavior throughout a pair.
A score with `--early-abort` remains a screen even if it finishes. See
[thresholds and checkpoint behavior](../../SPIN_DIAGNOSTICS.md).

## What is removed

The verifier's second estimator receives a rectangular array of connected
configurations. To fill short rows, NetKet may repeat the original row with
a zero Hamiltonian matrix element. Its contribution to both sums is exactly
zero. The compact path omits a model evaluation only if **both** conditions
hold. It preserves all physical draws, repeated samples, diagonal interactions,
tiny nonzero terms and zeros attached to different configurations. It evaluates
all original samples, fills in the omitted zeros and reduces the terms in the
same operator order as before. There is no energy cutoff or statistical weight
change.

The first sampler retains its own estimator. Both sides of a pair record the
requested mode in the research metadata. The second records sample count,
connection slots, skipped padding and actual model rows including final chunk
padding. At the existing randomly selected positions in **every** production
block, the independent dense expression checks the measured energy and the
Hermitian control used to detect sampling problems. Either mismatch fails
the block. The research audit also rejects missing control checks or inconsistent
work counts. These checks complement the repeat and chain diagnostics.

## Reproduce

Use the verifier's `requirements.txt` and a checkout containing the
[frozen transfer experiment](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer)
at commit `f6b0b5d874c2d1c7f3eb075d57172647de68944b`. From the verifier root,
set `TRANSFER` to that absolute directory. The 216 helper regenerates the one
weight archive omitted from the original commit. It checks the raw checkpoint
hash and uses the saved holdout scales and the verifier's bond list.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/compact_spin/make216.py "$TRANSFER"
python experiments/compact_spin/bench.py "$TRANSFER" > fresh.jsonl
python experiments/compact_spin/check_cli.py
python -m pytest -q tests/test_spin_compact.py
```

To measure just one cell, append its size to the benchmark command. For a
new research pair on pyrochlore 64, with the usual budget and freshly
generated seeds recorded in the plan, use the following command. Check
the burn cost with a separate pilot before committing to an expensive run.

```bash
python run_pair.py --spin-compact --spin-diagnostics --chunk-size 256 \
  --instance-file "$TRANSFER/instances/Heisenberg/pyrochlore-2x2x4_64_P.json" \
  --state "jax:$TRANSFER/transferred.py:build" \
  --params "$TRANSFER/checks/c-pyrochlore-2x2x4_64-70219-weights.npz" \
  --configs "$TRANSFER/checks/c-pyrochlore-2x2x4_64-70219.npz" \
  --dir fresh-pyrochlore64
```

## Fixed-input CPU measurements

The timing unit is one call to the second local-energy estimator, including
the connected configurations, model, control and summation. Each panel contains
the minimum and maximum native local energy for its archived seed plus a fixed
prefix. The benchmark warms each path once, then times compact, dense, dense,
compact. Speedup is the sum of the two dense times divided by the sum of the
two compact times. Raw times include both warm-ups. Python 3.13.5, NetKet
3.23.0, JAX 0.8.3 in FP64, NumPy 2.5.3 and an AMD EPYC 9V74 CPU. Concurrent
work varied. Treat the timings as indicative, especially for small panels.

[Initial run](initial.jsonl) · [Repeat on the final estimator](repeat.jsonl)

| State | Inputs | Dense rows | Compact rows | Initial | Repeat |
|---|---:|---:|---:|---:|---:|
| Pyrochlore 64 | 32 | 8,448 | 4,864 | 1.58× | 2.09× |
| Shuriken 96 | 32 | 8,448 | 4,864 | 1.80× | 2.03× |
| Square 196, J₂ = 0.6 | 8 | 10,240 | 4,096 | 2.53× | 2.78× |
| Shuriken 216 | 8 | 5,120 | 3,072 | 1.61× | 1.55× |
| Shuriken 384 | 3 | 3,840 | 1,536 | 2.52× | 2.45× |

The two paths agreed exactly in these energy and control comparisons. The
largest energy discrepancy against the native code was 3.045 × 10⁻¹² per site
rounded up. The standalone CLI test compared two 4,096-draw square-16 screens.
Every reported energy, SE, gate, repeat check, diagnostic value, sample count,
burn count, status and qualification flag matched. It skipped 126,746 of 266,240
connection slots and processed 198,400 model rows after chunk padding. Both
cards had warnings and a 128-sweep burn. Neither was a full measurement.

The table excludes sampling, compilation, warm-up sweeps and independent block
checks. These speedups do not predict the runtime of a pair. Cheap models can
lose time on packing. A fixed wall cap can still change how many blocks fit.
Large states can still spend most of the time in burn. Nothing here clears a
tail or mixing warning, replaces a corrected full pair or establishes a record.

## Full-budget pair and matched C host screens

[Results, hashes, counters and warnings](integrated.json) · [Assertions](check_runs.py) · [Host commands](screen_hosts.sh)

These are technical comparisons on the [tested runtime](https://github.com/jjoshua2/verifier/commit/4f196182516a0a5ae00fb03dc3b0c3c6aefbf568).
Keep the numbers separate from submission evidence.

**TFIsing 10.** The complete pair used the previously recorded seeds 134
and 135. Both samplers ran all 4,096 sweeps and took 65,536 draws each.
The combined summary, both energies and SEs, and both sets of advisories
matched the [archived control](../spin_watch/parity.json) exactly. The
first sampler kept its unresolved 1% advisory. There were no zero-weight
self copies to remove in this model. This tests the full pair and audit
path even when there is no padding benefit.

**Frozen C states.** Each cell used the same seed in both modes. The mode
order was reversed for the second cell. These four second-sampler screens
each used 16 chains, 64 actual warm-up sweeps and 1,024 production draws.
The requested minimum was 512, and the scorer checks its budget every
four blocks. The comparison checks all statistical fields, chain and pooled
diagnostics, block controls, non-timing gate results and stopping decisions.

| State | Dense host rows | Compact host rows | Dense score time | Compact score time | First block Hill √n |
|---|---:|---:|---:|---:|---:|
| Pyrochlore 64 | 404,952 | 298,456 | 14.91 s | 12.14 s | 1.46 |
| Shuriken 96 | 470,488 | 363,992 | 32.21 s | 27.42 s | 1.81 |

Both modes returned the same statistics and warned about spikes and tails
on both states. All compact control and energy reference errors were zero.
The 26.3% and 22.6% reductions in total host rows include sampling and dense
checks. Score times use the scorer's internal wall clock, excluding process
startup. The respective 18.6% and 14.9% reductions are single observations
on a shared CPU. Full pairs spend much longer in warm-up. These small
screens cannot establish the asymptotic tail law or a record.

Reproduce from the verifier root in the same environment as above. Build
the host only in a disposable copy of the frozen transfer directory with
the adjacent code directory present. Keep paths fresh.

```bash
V=$PWD
D="$V/experiments/compact_spin"
python experiments/spin_watch/parity.py --fixture tf-control
(
  cd tf-control
  python "$V/run_pair.py" --instance-file "$V/instances/TFIsing/chain_10_P_1.json" \
    --state jax:spin.py:build --params state.npz --configs ref.npz --dir compact \
    --spin-diagnostics --spin-compact --seeds 134 135 --max-hours .25
)
(cd "$TRANSFER/full" && bash build.sh)
TRANSFER="$TRANSFER" bash "$D/screen_hosts.sh" host-screen
python "$D/check_runs.py" tf-control/compact host-screen
```
