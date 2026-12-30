# Eight-column LU panels for the 196-site spin guide

[Protocol and gate](https://github.com/jjoshua2/open-problems/blob/60c6fa2af4184d19546e1f302acd7bfa4323841d/claims/X-spin-634-pivot-scan.md) · [Baseline](https://github.com/jjoshua2/verifier/commit/248067cfa4da20afa2d92c50c1670c1254aa2b9b) · [Frozen entry](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer/entry)

These native results use commit 1269ce37. A [follow-up for AVX2](../vector_width/README.md)
leaves the AVX-512 build byte-identical. Reproduce the original measurements on that commit.

## What changed

Independent LU checks start from the full spin configuration and its 98 by 98 submatrix.
The new path works on eight columns at a time. It keeps these columns contiguous for pivot
scans and division. A pivot exchange also swaps multipliers from earlier steps of that panel.
Each pivot row receives its earlier updates before it is used. The trailing submatrix receives
the same eight operations per element in pivot order before the next panel begins. The final
two columns use only two pivots. Padding supplies no pivot candidates. Each scan still takes
the first maximum and divides by the actual pivot.

The inverse builder caches the largest magnitude during a scan. The deferred update uses
both rows of a slot together so they can share loads. Independent LU reads neither of them.
This preserves the full reference path per sweep, interior and endpoint checks, the 1e-8
replay rule, target corrections, ordinary warm-up, precision and sample budgets.

## Independent comparisons

One logical CPU on AMD EPYC 9V74, GCC 14.2, Linux x86-64. The CPU was shared with other
work. Development used seed 1963031. We compared pivot caching, a fused row update,
row unrolling, transpose and panel layouts before choosing the eight-column implementation.
The comparisons below used new seeds. Recheck numerical agreement on the deployment CPU.

| Test | Baseline | Candidate | Result |
|---|---:|---:|---|
| Mixed guide paths, median CPU per 256 | 584.34 ms | 524.20 ms | 10.29% lower, 12 of 16 batches faster |
| Forced dense, median CPU per 32 | 367.17 ms | 238.76 ms | 34.97% lower, 4 of 4 faster |
| Direct exchanges, median CPU per 256 | 1.031 ms | 1.138 ms | 0.107 ms higher, 1 of 4 faster |
| Four corrected full-width steps, proposal CPU | 35.24 s | 30.88 s | 12.38% lower |
| Same four steps, wall time including the signed target | 63.26 s | 51.59 s | 18.45% lower in this run |

[Timings and hashes](compare.json) · [Paired resampling](summary.json) · [Decision replay](decisions.json) · [Full-width steps](warm.json)

The 95% paired bootstrap interval for median mixed CPU savings was 1.46% to 20.64%
over 10,000 resamples of the 16 matched batches. Pooled savings were 9.52%. Each batch
used the same archived or random starts, temperatures and seeds, alternating which build ran
first. Endpoints and all six metadata fields matched byte for byte. In a separate instrumented
run, all 814,772 site pairs, decisions and replay bits matched across 4,096 paths and 61
full replays. The direct exchange bypasses the changed math. Its four small timings are noisy.

A second seed tested 256 chains at 16 temperatures with the isolated signed state. After each
step the configurations, temperatures, log probabilities, both random streams, changes, moves
and reports were identical. The four steps included 3,211,264 inner and 16,384 direct proposals,
8,192 swap attempts, 226 replays and four reference paths. The maximum checked error was
9.96e-9 or smaller. Target repeat error was zero. One baseline step accounts for 8.21 s of the
11.67 s wall difference. These four dependent steps measure neither sustained throughput nor
mixing. No score or energy estimate. Keep live jobs on their original pins.

## Reproduction

Build the frozen entry in a separate directory using its native build instructions.
Set ENTRY to that directory. Run from the root of this verifier checkout with the research
requirements, GCC and one available CPU. Replace 7 with a local logical CPU as needed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE JAX_ENABLE_X64=true
git show 248067cfa4da20afa2d92c50c1670c1254aa2b9b:qrec_verify/guide.cpp > /tmp/guide-before.cpp
p=experiments/spin_guide_cpu
for check in compare decisions
do
  taskset -c 7 python "$p/$check.py" /tmp/guide-before.cpp "$ENTRY" experiments/spin_production/hot.npz --seed 1963037 > "/tmp/$check.json"
done
taskset -c 7 python "$p/warm.py" /tmp/guide-before.cpp "$ENTRY" --seed 1963039 --sync-cpu > /tmp/warm.json
python experiments/panel_guide/summarize.py
python -m pytest tests/test_guide_panels.py tests/test_guided.py tests/test_spin_hybrid.py
```

The summary script reads the checked-in timing file. Timing results vary with host load.
