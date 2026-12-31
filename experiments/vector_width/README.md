# Avoid 512-bit vector operations on AVX2-only targets

[Protocol](https://github.com/jjoshua2/open-problems/blob/ad95fb02b5f7d73ab67e18ac3fcf53c69e708bb7/claims/X-spin-634-vector-width.md)
· [Comparison script](compare_width.py) · [Paired timings and decisions](results.json)

The 196-site kernel uses short vectors for three inverse products and the trailing update in the independent LU check.
GCC 14.2 warned about the 64-byte vector return ABI when compiling for x86-64-v3.
On the same host, the original panel version then took about as long as the release on mixed paths,
and the forced-dense path became slower. See the [portability control](https://github.com/jjoshua2/open-problems/blob/532623c180536883a110d250ceaa39a4ea909c9b/audit/spin-634-pivot-scan/compare-v3.json).

The change uses four FP64 lanes when AVX2 is available without AVX-512F. Eight columns are still
factored together. All dimensions, pivot and update order, checks, sampling budgets, signed target
corrections and other architectures are unchanged. It does not add a compiler flag to the scorer.

## Fixed-path result

On a single logical CPU of the same AMD EPYC 9V74 with GCC targeting x86-64-v3, 16 batches of 128 paths took
2.8279 s median CPU before and 0.2613 s after (10.82×, 90.76% saved). All 16 batches were faster.
The paired 95% bootstrap interval over 10,000 resamples is 89.37% to 91.12% CPU saved. The baseline
is the first panel commit 1269ce37. All 2,048 endpoints and metadata matched exactly. Separate
instrumentation also matched all 408,856 attempted exchange decisions including 38 complete replays.

With the original native flags on this AVX-512 system the two compiled shared libraries were
byte-identical (SHA-256 `6027dc97441628d0365a9a1d9f11deba1b4028309980cb48a04b2c7f1d165359`).
These are compiler-target measurements. Test on each deployment CPU and compiler. They cannot
predict the speed of a full pair. In particular, a C state can have its own vector-width constraints.

## Reproduce on an x86-64-v3 compatible CPU

Use the [frozen input directory](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer/entry)
and the research requirements. From the repository root, set ENTRY to that directory and choose
an available logical CPU. The script substitutes the target only in its temporary comparison builds.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
git show 1269ce378b34cf7d86f2079988247e9066d0df5d:qrec_verify/guide.cpp >/tmp/panel-before.cpp
taskset -c 3 python experiments/vector_width/compare_width.py /tmp/panel-before.cpp "$ENTRY"
```

## Full width

A separate [four-step control](warm.json) used seed 3039196, the same native host library in both arms,
256 chains, 16 temperatures, synchronous JAX dispatch and one numerical thread. Only the guide
was compiled for x86-64-v3. After each step, sampler configurations, log probabilities, temperatures,
moves, counters and both random streams matched. 234 complete replays.
Proposal CPU fell from 338.53 to 31.17 s. Wall time including full target calls fell from
376.61 to 49.13 s (7.67× for this probe). These are four warm-up sweeps with no production draws.

Two earlier one-CPU-affinity attempts stalled, one after a step and one during initialization.
A stack sample of the latter showed a JAX host callback waiting to convert an array. We stopped
and excluded both partial attempts. Allow JAX multiple logical CPUs, even with one OpenMP thread.
To reproduce the successful comparison, build the frozen C host normally. Use the compiler
[wrapper](https://github.com/jjoshua2/open-problems/blob/532623c180536883a110d250ceaa39a4ea909c9b/audit/spin-634-pivot-scan/compiler-wrapper.sh)
as executable g++ first on PATH for the benchmark command only.

```sh
taskset -c 5,6,7 python experiments/spin_guide_cpu/warm.py /tmp/panel-before.cpp "$ENTRY" --seed 3039196 --sync-cpu
```
