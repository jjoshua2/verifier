# Hybrid production for costly spin states

**Opt-in research protocol.** The first sampler can now retain one ordinary physical
exchange sweep per draw while using a cheap guide for the temperature ladder.
This targets signed determinant states such as
[square 196](https://github.com/quantum-many-body-leaderboard/open-problems/pull/634).
Use a fresh pair with a frozen verifier, state and guide. Leave existing pairs
on their original revisions. The upstream scorer is unchanged.
See the [two 256-chain screens](refreshed/README.md) for the mixing
checks. The initial protocol failed the log-amplitude R-hat gate on a short
history. The current protocol is `pt-full-physical-v2`. Keep v1 measurements
pinned to their original revision.

## Where the saving comes from

The first sampler already evaluates proposals across chains and replicas in
one batch. Its default sweep has N sequential decisions on each of R replicas.
For zero magnetization the moves exchange opposite spins. Flipping a single
spin would leave the sector. Even a cheap determinant ratio generally misses
the signed polynomial multiplying the determinant.

For the first measurement, `--spin-guide FILE --spin-hybrid` runs the existing
guided burn and all 16 extra ordinary sweeps. It then reads the actual
post-burn configurations, temperatures and physical indices. The guide
matrix stays in memory. Its two random streams continue without rewinding.

Each production draw consists of these steps.

1. Run one [corrected guide sweep](../lanczos_burn/README.md) on **all**
   replicas. Each path uses N cheap guide exchanges with the active-edge
   Hastings factor. With ℓ = 2 log |ψ| and g = 2 log |det|, the whole path
   accepts with probability min(1, exp(β(Δℓ − Δg))). Follow with one direct
   full-state exchange on each replica and one temperature-swap round.
2. Locate the β = 1 slot **after** swaps for each chain. Run four
   additional corrected paths, each with its direct exchange, on that
   physical slot only. Hold temperatures fixed. Recheck each resulting
   log probability against the full target before handing it to NetKet.
   The number four is fixed for every draw and chain. No acceptance or
   energy statistics select the amount of work.
3. Use NetKet's Metropolis sampler with the first sampler's original distance-two exchange
   rule, the full submitted wavefunction and N attempts per physical chain.
   A separate key is derived from the post-burn JAX key. This sampler's RNG
   and acceptance counters persist between draws and across block boundaries.
4. Write the physical endpoints back to those slots for the next step. Retain
   all endpoints in chain order, including repeats. The first estimator and
   all generic checks see exactly this block. Production on the independent
   second measurement remains ordinary distance-one exchange.

At fixed temperatures the corrected path and direct exchange each preserve
the corresponding tempered target. Pair swaps preserve the joint target on
configurations and temperature labels. Conditional on the resulting labels,
each additional guide path with its correction, direct exchange and the
ordinary physical kernel preserves |ψ|² on the physical coordinate. All other
coordinates stay fixed during these moves.
Their composition therefore preserves the same joint distribution. This
argument assumes a valid guide and correct numerical transitions. It says
nothing about the time needed to reach equilibrium.

The swap frequency changes from N rounds to **one** per draw. A poor guide
or rare temperature exchanges can slow mixing. Keep both independent scores,
inspect physical swaps, movement, effective sample size, split R-hat, tails
and cross-sampler agreement. Compare uncertainty per unit time before
adopting this for a new family. A short timing probe cannot establish
precision. Inexpensive wavefunctions can run faster on ordinary NetKet.

## Work and checks

For 256 chains, 16 replicas and 256 draws per chain with N = 196, the
sampler-only workload is as follows. This excludes local energies, warm-up
and common block log-amplitude checks.

| Full-state evaluations, counted by row | Ordinary PT | Hybrid PT |
| --- | ---: | ---: |
| Proposals on all 16 replicas | 205,520,896 | 2,097,152 |
| Four physical guide paths with direct exchanges | 0 | 524,288 |
| Recheck before the ordinary exchange sweep | 0 | 65,536 |
| Additional physical exchanges | 0 | 12,845,056 |
| Block resets or replica rechecks | 65,536 | 65,536 |
| Re-evaluate the post-burn handoff | 0 | 4,096 |
| Total | 205,586,432 | 15,601,664 |

The 13.2× reduction in rows excludes the determinant work. The number of
local energies stays at 65,536. No estimator is shared between the two scores.

* Keep the guide's existing LU endpoint, interior, dense path and replay
  checks. Check the temperature permutation and re-evaluate all replicas at
  each block boundary. Check each retained physical log probability against
  the independently evaluated block log amplitude to absolute tolerance 1e−8.
* `guided_production` separates guide movement from the N ordinary physical
  attempts per draw. `physical_swaps` counts changes to the physical slot.
  `physical_exchanges` counts accepted ordinary physical exchanges.
  `min_physical_exchanges` is the smallest such total among the chains.
  `physical_changed` counts guide endpoint changes before the direct step.
  The `physical_refresh` section records all four extra sweeps per draw.
  Both sets of paths undergo dense reference, drift and movement checks.
  The audit rejects missing or inconsistent refresh work.
* The pair plan and both cards record the hybrid protocol and guide digest.
  The audit checks work counts, all retained probabilities, movement, drift
  and the ordinary second protocol. Missing evidence, mixed protocols and
  shortened burns cannot establish a full pair. Existing screen restrictions
  still apply.
* Supported guides use a real symmetric finite matrix `f` on a balanced
  Heisenberg or J1-J2 instance with 8, 16, 64, 96 or 196 sites. A singular or
  numerically invalid guide can abort. CPU, g++, OpenMP and the pinned
  NetKet version are required. The sample handoff checks NetKet's cache at
  runtime. Revalidate it when upgrading NetKet.

## Initial CPU check on square 196

These are the original **v1** timings. They exclude the four extra
physical paths. See [v2 results](refreshed/README.md) for current work.

[Ordinary timings](ordinary.json) · [Hybrid timings and counters](hybrid.json) ·
[Reference check](logpsi.json)

The frozen C host ran in the verifier's isolated child with eight OpenMP
threads on a shared Xeon Platinum 8573C. Each mode used 32 chains, all 16
temperatures and one draw per chain per call. Both began with the same spin
array and seed. The physical slots used archived configurations and the hot
slots used random starts. There was no equilibration or energy estimate.
We ran the two modes separately and omitted the first call of each from
the median.

| Sampler | Warm seconds per sweep | Median | Full-state rows per sweep |
| --- | --- | ---: | ---: |
| Ordinary PT | 49.99, 53.38, 54.29 | 53.38 s | 100,864 |
| Hybrid PT | 8.20, 14.02, 9.64 | 9.64 s | 7,808 |

**5.54× by median sampler time** on these probes. Each single-sweep call
includes a reset or a full-replica recheck. The table above for the full
budget amortizes that cost over blocks of 16. These 32-chain timings exclude local energies. The baseline used the ordinary 2.7.2 sampler. Its code is identical
on the 2.8.0 base of this change.

All 132 reference amplitudes passed. All 128 hybrid physical log
probabilities matched the independent evaluation. Both final blocks
passed the generic energy check on all 32 rows with maximum absolute
difference 1.71e−13 in total Pauli units. The guide replayed 25 of 2,048
paths using dense determinants and the original random inputs. Peak raw
drift was 2.07e−7 and the maximum final discrepancy was 9.60e−9 or less.

There was only **one** accepted swap involving β = 1 across 128 physical
draws. Every measured chain changed on every sweep, with at least 79
accepted physical exchanges per chain across four sweeps. Some guide
paths never moved in this short probe. It cannot pass a full-pair audit.
During development, a previous snapshot could alias the mutable NumPy
buffer on CPU. This distorted a benchmark movement counter. The handoff
now copies its arrays, and the benchmark checks the previous snapshot
against a copy taken before each sweep.

## Initial signed-state calibration

This table is for **v1**. The revised protocol has a [separate signed
control](refreshed/README.md).

[Four seed pairs](signed.json) · [Reproduction script](signed.py)

For a separate 4×4 J1-J2 test with J₂ = 0.6, the guide is a projected
determinant and the target is (1 − 0.12 H + 0.005 H²) times that state in
S·S units. This flips the sign on 1,314 of 12,870 configurations. Summing the
entire zero-magnetization sector gives **−0.33734545 per site** for this
wavefunction. This is a check of sampling, independent of the ground-state
energy.

Each method used four distinct seeds, 64 chains, 16 temperatures, 64
guided warm-up sweeps, 16 ordinary warm-up sweeps and 16,384 measured
draws per seed. Both ran every local-energy and repeat check. The table
reports the simple mean across seeds and the quadrature sum of the four
reported standard errors divided by four. ESS columns give median energy
effective sample sizes per seed. The last column is the largest split
R-hat over energy and log amplitude across runs.

| Production | Energy per site ± SE | Error in SE | Bulk ESS | Tail ESS | Max R-hat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | -0.3381846 ± 0.0004575 | -1.83 | 16,082 | 16,334 | 1.0014 |
| Hybrid | -0.3372747 ± 0.0004438 | +0.16 | 16,149 | 15,938 | 1.0025 |

Autocorrelation estimates can put ESS above the draw count. The calibration
uses a cheap amplitude table and short warm-up. Treat it as a check of this
kernel on a known signed target. Neither method's 16-site ESS estimates
establish mixing or uncertainty on the 196-site state.

## Reproduce

Use the [fixed source tree](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust)
with both `code` and `transfer` present. Set ENTRY to its absolute
`transfer/entry` path. From this verifier checkout run the following.

```bash
V=$PWD
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
export JAX_ENABLE_X64=true
(cd "$ENTRY" && PYTHONPATH="$V" python native.py --build)
python op_verify.py logpsi-check --instance-file "$ENTRY/instance.json" \
  --state "c:$ENTRY/square.so" --params "$ENTRY/square.dat" --configs "$ENTRY/ref-57013.npz"
# These commands exercise the checked-out protocol. For v1, check out
# 0eda27c64799433b63dcb93e4df2633d42c17e5e in a separate worktree.
python experiments/spin_production/bench.py ordinary "$ENTRY" > ordinary.json
python experiments/spin_production/bench.py hybrid "$ENTRY" > hybrid.json
OMP_NUM_THREADS=2 python experiments/spin_production/signed.py > signed.json
OMP_NUM_THREADS=2 python -m pytest -q tests/test_guided.py tests/test_spin_hybrid.py
```

For a separately planned research measurement, use a fresh
directory and a sufficient **per-score** cap. The example generates two
new seeds before scoring. Keep the entire directory and all warnings.

```bash
python run_pair.py --instance-file "$ENTRY/instance.json" \
  --state "c:$ENTRY/square.so" --params "$ENTRY/square.dat" --configs "$ENTRY/ref-57013.npz" \
  --spin-guide "$ENTRY/state.npz" --spin-hybrid --spin-compact --spin-trace \
  --host-chunk 8192 --chunk-size 4096 --max-hours "$HOURS" --dir "$NEW_DIR"
```
