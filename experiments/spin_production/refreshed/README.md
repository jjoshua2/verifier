# Additional physical moves on square 196

The [first diagnostic](../FULL_WIDTH.md) failed the short-history log-amplitude
R-hat threshold even though the energy mixed well. Nearest-neighbor
correlations, diagonal correlations and Néel order also showed longer memory.
The first 256-chain run remains available with its original inputs and warnings.

## Protocol and decision

The [second protocol](../README.md) runs four additional corrected guide
paths, each followed by a direct exchange, at β = 1 in every chain. It keeps
the PT step and the 196 full physical exchange attempts. The additional paths
increase the first production amplitude budget by 3.9%. They are fixed before
sampling and keep the existing target, checks, warm-up and energy estimators.

The [predeclared test](https://github.com/jjoshua2/open-problems/blob/52d956c25d11443bd165353f546f02b631d87081/claims/X-spin-634-physical-refresh.md)
uses precisely the same 256 starting configurations and translated hot
ladders, fresh seed 9634022, 16 temperatures and two blocks of 16 draws.
No scoring warm-up. Require no failed diagnostic gate, energy and log-amplitude
split R-hat at most 1.05, no frozen chain, probability and energy checks
within 1e−8, energy agreement within three combined SE of the separate
hold-81233 archive and improved log-amplitude ESS per second. Preserve all
warnings. This screen does not establish the precision of a full pair.

## Full-width results

**The revised protocol met the predeclared diagnostic criteria.** Retain the
warnings on R-hat, effective sample size, tails and high-amplitude modes.
R-hat above 1.01 still warns. None of the diagnostic gates failed. This
supports an opt-in research measurement with both independent samplers.
It does not resolve precision or tails for a full run.

[Timings and counters](full.json) · [Diagnostics](diagnostics.json) ·
[Replayed comparison](comparison.json) · [Independent checks](netket.json) ·
[Trajectory](full.npz) · [Control block 1](control0.npz) · [Control block 2](control1.npz)

Each row compares all 8,192 retained draws in each version. The last
column compares the revised sampler with the held-out archive using the
larger of the verifier and start-group SEs for the revised sampler.
Use ESS and R-hat as short-history estimates. An ESS estimate may exceed
the number of observations.

| Observable | Split R-hat v1 → v2 | Bulk ESS v1 → v2 | v2 tail ESS | Bulk ESS/s ratio v2 ÷ v1 | Difference from archive in SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Energy per site | 1.0065 → 1.0037 | 7,749 → 8,564 | 9,022 | 1.29× | -0.10 |
| Log amplitude | 1.0573 → 1.0152 | 3,465 → 6,693 | 7,745 | 2.26× | +0.13 |
| Nearest-neighbor correlation | 1.0668 → 1.0174 | 2,710 → 6,212 | 7,628 | 2.68× | -0.62 |
| Diagonal correlation | 1.0668 → 1.0190 | 2,661 → 6,192 | 7,636 | 2.72× | +0.79 |
| Néel power | 1.0993 → 1.0271 | 1,940 → 5,159 | 6,395 | 3.11× | +0.78 |
| Stripe power | 1.0119 → 0.9989 | 7,231 → 8,447 | 8,220 | 1.37× | -0.68 |
| Stripe power difference | 1.0157 → 1.0052 | 7,238 → 8,512 | 8,262 | 1.38× | -0.99 |

* Energy -0.4770278 per site, SE 0.0000438
  (by starting group 0.0000454). Difference from the
  independent archive -0.0000057 ± 0.0000552.
  All 33 direct energy checks agreed within 2.22e−12 per site.
* 8,192 of 8,192 draws changed. The minimum among the chains was
  32 changes and 766 accepted ordinary exchanges. There
  were 528 changes of physical temperature slot. 74 chains retained
  the same slot throughout. Mean spin overlap with the initial configuration
  was 0.2724 after one sweep and -0.0005 after 32.
* Maximum error on retained log probabilities 0.
  The guide needed 1,739 dense replays. Every final check was within
  1e−8. The extra sweeps accepted 17,276 of 32,768 corrected paths.
* Hill estimate 2.20, 1 of 32 half-pools below 2.
  The largest single observation contributed 20.2% of the centered sum
  of squares. Both draw and chain concentration triggered warnings.
  The result includes that observation. The [eight most extreme draws](outliers.json)
  were independently rebuilt with the archived JAX state and explicit
  spin exchanges, including chain 228, draw 9 (−0.31226239 per site).
  The maximum error was 5.71e−12 per site or less over 3,524 input rows.
  This checks the arithmetic. It cannot guarantee that rare events
  have been adequately sampled.
* Elapsed 1785.13 s for v1 and 1526.63 s for v2, averaging 55.79
  and 47.71 s per sweep. Other work shared the CPU. Changes in load
  and the faster LU replay both affect this comparison. The extra physical
  paths add work. Compare the ESS counts as well as the timing ratios.
  The revised sampler would take about 3.39 h for 256 sweeps at this
  rate, excluding warm-up, local energies and other checks.

## Independent signed calibration

[Four seed pairs](signed.json) used the [16-site protocol](../README.md#initial-signed-state-calibration)
with the revised production code. Exact summation gives −0.33734545 per site.
The hybrid mean was −0.3370090 ± 0.0004463, 0.75 SE above exact. Median
bulk and tail ESS were 16,576 and 16,638. The largest energy or log-amplitude
R-hat was 1.0013 or less. The four ordinary controls reproduced the previous
mean −0.3381846 ± 0.0004575. This checks stationarity on a small signed
state and cannot establish precision for the 196-site wavefunction.

## Reproduce

Follow the [square build](../README.md#reproduce), use the same environment
and start from an empty directory. V is the absolute path of the revised
verifier checkout. ENTRY is the frozen transfer/entry directory.

```sh
D="$V/experiments/spin_production"
A="$ENTRY/../../acceptance/out"
export PYTHONPATH="$V" OMP_NUM_THREADS=8
python "$D/mixing.py" "$ENTRY" "$A/hold-57013.npz" full --seed 9634022 --hot "$D/hot.npz"
for i in 0 1; do
  python "$D/diagnose.py" "$ENTRY" full.npz "control$i.npz" --block "$i"
done
OMP_NUM_THREADS=1 python "$D/logabs.py" "$ENTRY" "$A/hold-81233.npz" held-log.npz
python "$D/diagnose.py" "$ENTRY" full.npz diagnostics.json \
  --controls control0.npz control1.npz --heldout "$A/hold-81233.npz" --held-log held-log.npz
python "$D/netket_check.py" "$ENTRY" full.npz control0.npz control1.npz > netket.json
OMP_NUM_THREADS=1 python "$D/signed.py" > signed.json
# Replay the two committed trajectories and check their workloads.
python "$D/result_check.py" "$A/hold-81233.npz" held-log.npz
# Ensure the isolated JAX child can import packages installed in the user site.
export PYTHONPATH="$V:$(python -m site --user-site)"
python "$D/outliers.py" "$ENTRY" "$D/refreshed" > outliers.json
```

The controls run outside the scorer. The diagnostics reuse the first
protocol's [comparisons and group uncertainty calculation](../FULL_WIDTH.md#frozen-setup).
The event timer named `guide` measures the ladder step. The block timer
includes all physical refreshes and exchanges. Sampling timings exclude
the offline energy checks. Use the total time of both blocks for ESS/s.
