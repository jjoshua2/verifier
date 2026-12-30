# Deferred determinant updates on square 196

[Predeclared comparison](https://github.com/jjoshua2/open-problems/blob/77516dd88c4526cc387bb0dc3f03e3db607a9258/claims/X-spin-634-lazy-guide.md) against
[research-stable c33ce403](https://github.com/jjoshua2/verifier/commit/c33ce403b20e71c6776f03eab727efa4cd9f1f0a) on
[the signed square state](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer/entry).
These are CPU diagnostics. No production draws or scores. Keep any active pair on its own frozen code.

## What work can be avoided?

For a fixed accepted swap, each pair of nonpivot rows of the inverse representation
is updated independently using its own two coefficients and the two normalized pivot rows.
The next ratio reads only one pair. Many rows never get queried again before an independent
dense calculation or a rebuild discards the representation.

For 196 sites keep the pivot vectors, two-by-two inverse and column address for each accepted
swap. Before reading a row pair, replay its outstanding updates in the same chronological order.
When the pivot is exchanged, advance its cursor immediately because its special update is applied
in place. The cursor belongs to the storage slot even when a new site takes that slot.
A rebuild clears all cursors. Endpoints, full replays and intermediate dense checks use the
spin configuration directly, so no flush is required. Only the 196-site fast path allocates
history, bounded by 196 records per worker (about 625 KiB with GCC on x86-64).
The additional test exercises a path where all 196 swaps are accepted and then reuses the storage.

FP64, the random draws, all proposal counts, thresholds, the dense path per sweep, fallback
replays and full-state corrections are unchanged. A compiler or architecture change can affect
roundoff. Rerun the numerical comparison on the deployment CPU.

## Held-out results

One CPU, GCC 14.2, Linux x86-64, seed 97634021. The [comparison](compare.json) alternates
the order of execution and requires byte equality of the endpoint spins and all six metadata
fields. A separate [instrumented run](decisions.json) matched all 814,380 ordered site pairs,
accept decisions and replay bits, including 59 complete dense replays in 4,096 paths.
See [summary.json](summary.json) for CPU and elapsed times. The interval resamples matched
batches 10,000 times with replacement. It describes variation on this host, with the two
implementations measured serially on the same logical core.

| Batch type | Batches × rows | Median baseline CPU | Median candidate CPU | Faster |
|---|---:|---:|---:|---:|
| Mixed guide | 16 × 256 | 2.4253 s | 2.0055 s | 16/16 |
| Forced dense | 4 × 32 | 1.4268 s | 1.2719 s | 3/4 |
| Direct | 4 × 256 | 1.90 ms | 2.24 ms | 2/4 |

The mixed median CPU cost fell 17.3% (paired 95% interval 10.3–22.0%). The pooled savings
were 17.2%. Median elapsed time fell 15.7%. Forced dense and direct calls bypass the
new arithmetic and their four-batch results are noisy. The direct median rose by 0.34 ms.

## Full-width signed-state check

[Four complete corrected steps](warm.json) on seed 97634029 used all 256 chains and
16 replicas, including the target repeat check at the end. Each implementation started
with the same independently initialized sampler state. Alternating which ran first gave
the following wall times in seconds.

| Guide | Step 1 | Step 2 | Step 3 | Step 4 including sync | Total |
|---|---:|---:|---:|---:|---:|
| c33ce403 | 56.26 | 85.74 | 87.26 | 55.33 | 284.60 |
| Candidate | 46.87 | 63.26 | 67.51 | 58.08 | 235.72 |

The four steps took 17.2% less time overall. The final step was slower. In total the
proposal calls took 206.07 vs 155.34 wall seconds and 169.10 vs 136.38 CPU seconds.
The unchanged full-state corrections took 78.40 vs 80.01 wall seconds. The C state runs
in an isolated child, so parent CPU time excludes most of that work. The short run
cannot predict long-run wall time, mixing or production performance.

Spin configurations, log probabilities, temperatures, movement counts, guide report
and both random streams matched at initialization and after every step. This covers
3,211,264 inner attempts, 16,384 direct attempts, 257 dense replays and 8,192 swap
attempts. All four independently recomputed reference paths passed. The maximum checked
error was 9.87e−9 and the boundary target repeat error was zero. Keeping all burn and
mixing checks matters. Some physical chains have no guide acceptance after four sweeps.

Two earlier attempts restricted the whole process to one logical CPU. The first
reported no step. A second with stack sampling matched two steps and stalled during
the third at the JAX host callback. Both were interrupted and excluded. The complete
comparison set synchronous JAX CPU dispatch before importing NetKet, allowed CPUs
1–3 and kept one OpenMP and BLAS thread. It included lightweight call tracing and
periodic stack sampling. The reproduction command below uses the same timing hooks
without the diagnostic stack prints. This changes only the benchmark process.
The individual effects of affinity and dispatch are unknown.

## Regression results

All [44 distinct test cases](checks.json) passed, including fast versus dense paths,
the exact 16-site sector, initial and warm forecasts, tail reports, and interrupted versus
uninterrupted scores and trace hashes for both sampler variants. Two forecast checks appeared
in both suites. The second suite reported two Equinox warnings about deprecated JAX APIs.
Two 196-site cases also passed with six OpenMP threads sharing one logical CPU. That repeat
checks thread-local scratch and is excluded from the timing comparison.

## Interpreting cold burn time

On [the live pair’s first saved interval](https://github.com/jjoshua2/open-problems/blob/ee5dbbf54899eb75e7cd0ffe0aac8cd541e25216/audit/spin-634-fast-resume/burn-progress.json),
511.294 s had elapsed and 449.086 s were inside the four timed sweeps. The old projection
multiplied all 511.294 s by 1,024, turning the 62.209 s before the interval into 17.7 extra hours.
Use elapsed time plus time per timed sweep times the remaining sweep count. That gives 127.76 h
for the guide phase alone instead of 145.43 h. Neither projection is a measured completion time.
The first interval can still include compilation and a boundary check. Warm estimates still exclude
it and all stopping gates are unchanged.

The [next live checkpoint](https://github.com/jjoshua2/open-problems/blob/5a23488f6d829c16bb553e2a53f48ae61d7478ce/audit/spin-634-fast-resume/warm-68.json)
arrived on the original verifier. The next 64 sweeps averaged 55.08 s. At that rate
the guide phase would finish at 62.75 hours of scorer time. This is one warm interval.
Its improvement over the warning is independent of the candidate.

[Priority probes](scheduling.json) repeated four 256-row batches of the archived 96341849 stream
with the baseline source, one CPU and alternating process priorities. Each child warmed the same
batch once. At nice 6 the measured thread spent 16.78 of 28.14 seconds on the Linux run queue.
At normal priority it spent 2.54 of 15.71 seconds there. These observations explain why a busy
host can be slow. They cannot isolate the exact delay of an earlier six-thread score.
In a separate [60-second snapshot](cpu_time.json) the VM reported 52.7% steal time across
its CPUs. A guest can lose time to the host as well as to other processes in the same guest.
Do not add these percentages together or assume they were constant. The earlier short preflight
used nice 19 on a different schedule. Do not change the runtime of a live pair.

## Reproduction

Set `ENTRY` to the frozen entry directory containing the signed C state, parameters, guide and
instance. Use the original compiled state hash in [warm.json](warm.json). Pick an available Linux
CPU for the C++ probes and a small CPU set for JAX. Run from this checkout with the test dependencies. The scheduling probe requires Linux
thread scheduling statistics. Keep the generated files outside the source tree for comparison.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export JAX_ENABLE_X64=true PYTHONPATH="$PWD:$PYTHONPATH"
CPU=2
JAX_CPUS=1-3
out=$(mktemp -d)
git show c33ce403b20e71c6776f03eab727efa4cd9f1f0a:qrec_verify/guide.cpp > "$out/base.cpp"
exp=experiments/spin_guide_cpu
hot=experiments/spin_production/hot.npz
for test in compare decisions
do
  taskset -c "$CPU" python "$exp/$test.py" "$out/base.cpp" "$ENTRY" "$hot" --seed 97634021 > "$out/$test.json"
done
taskset -c "$CPU" python "$exp/scheduling.py" "$out/base.cpp" "$ENTRY" "$hot" > "$out/scheduling.json"
taskset -c "$JAX_CPUS" python "$exp/warm.py" "$out/base.cpp" "$ENTRY" --sync-cpu --seed 97634029 > "$out/warm.json"
python experiments/lazy_guide/cpu_time.py > "$out/cpu_time.json"
cp experiments/lazy_guide/summarize.py "$out"
python "$out/summarize.py"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 taskset -c "$JAX_CPUS" python -m pytest -v tests/test_guided.py tests/test_spin_hybrid.py tests/test_spin_watch.py tests/test_spin_resume.py::test_guided_spin_series_and_trace
```
