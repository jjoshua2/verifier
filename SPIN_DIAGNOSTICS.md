# Spin diagnostics for research-stable 2.7.0rc3

Use a pilot to find an impractical budget, an extreme local energy or a persistent dependence on the initial configurations. For a measurement, choose fresh seeds before sampling and keep both complete runs. Selecting successful pilots, discarding warnings or retrying seeds until the results agree can bias an energy.

## Modes

| Option on this branch | Behavior | Eligible for a research pair |
| --- | --- | --- |
| No diagnostic flags | Existing sampler and checks | Under the usual rules |
| [`--spin-guide FILE`](experiments/lanczos_burn/README.md) | Correct determinant proposals with the full state in burn only | As a distinct research protocol |
| [`--spin-compact`](experiments/compact_spin/README.md) | Accelerate the second local-energy calculation and check its control | Under the usual rules |
| `score --abort-report PATH` | Observe existing burn chunks and production blocks | Under the usual rules |
| `run_pair.py --spin-diagnostics` | Observe both runs, keeping one JSON file per sampler | Under the usual rules |
| `score --early-abort` | Probe the burn rate and stop on severe problems | Never, including survivors |
| `score --spin-starts FILE` or `--spin-warm-start FILE` | Change initial spins, optionally with early stops | Never |

Use the fork's CLI and fresh paths. The index launcher stays pinned. Submission checks remain on QMBL v1.14.3.

```sh
python op_verify.py score --instance-file "$INSTANCE" --state "$STATE" --params "$PARAMS" \
  --seed 41 --max-hours 8 --early-abort --abort-report pilot.json --out screen.json

python run_pair.py --instance-file "$INSTANCE" --state "$STATE" --params "$PARAMS" \
  --seeds 51 52 --spin-diagnostics --dir fresh-pair
```

Scores with these pilot flags exit 3. An abort has `aborted=true`, a failed gate, null energy, uncertainty and metric, and `evidence=screen`. A surviving screen can report its ordinary unmodified estimate with `qualified=false` and a null metric. The combiner refuses either case. Every existing consistency and finiteness check takes precedence. No samples are clipped, removed, substituted or reweighted. Passive reports consume real wall time, which matters close to the time cap.

## Decisions

- **Burn-in.** Only early-stop pilots split off four single synchronized sweeps. Ignore the first timing for decisions. Project elapsed time plus the remaining burn using the fastest of the last three warm intervals. Warn above the cap. Stop above twice the cap with burn remaining. The production projection covers the requested draws at that sweep rate, excluding local-energy costs, minimum-block rounding and additional precision targets. Only burn can trip this forecast. The suggested shorter burn reserves half the cap for production. A smaller `--second --spin-chains` pilot must be timed separately. Compilation, batching and contention can change the rate.
- **Tails.** Recompute exact summaries over each chain and the pool through each block. Use the real local energy per site. For descending absolute deviations from the median, Hill alpha is the reciprocal mean log ratio of the largest k deviations to the next one. Use floor(sqrt(n)) and floor(n/100). Fewer than two extremes, a zero reference or a flat top gives null. Pool warnings start at k = 16, with a caution below 3 and a stronger warning below 2. Ties and autocorrelation make these fits uncertain. A low Hill estimate alone never stops a run.
- **Spikes.** Record maximum absolute energy, maximum centered deviation, robust z and counts above 12 scaled MADs (scale = 1.4826 times the median absolute deviation). With zero MAD, z is null and any deviation counts. Also compare each chain to the pool so a trapped chain cannot hide inside its own constant history. Warn when any centered deviation exceeds **all three** of 0.5 per site, 1,000 pooled scales and 20 times the pooled 90th percentile of deviations. Stop only after at least 256 pooled samples and **four consecutive** such draws on one chain on the same side of the median. The window can cross a block boundary. An isolated extreme only warns. Rare correlated draws can cross this empirical threshold. Discrete second modes can mask anomalies.
- **Start groups.** Compare each pair with at least eight chains per group on each new, nonoverlapping block. Use the difference of group means or variances, with SE from independent chain means or chain mean squared deviations around the group mean. Require over six combined SEs with the same direction, group pair and statistic for three consecutive blocks. Require a variance ratio above four as well for the variance test. Multiple looks, correlated starts and estimated SEs preclude a calibrated significance level. One trapped chain can inflate its own SE.

## Reports and recovery

The report defaults to the score path plus `.abort.json`, or `abort-report.json` without a score path. It records provenance, settings, burn history, block summaries, first extreme location (chain index from zero, draw from one), latest per-chain summaries and stop reason. A repetition counts identical energies. Establishing identical configurations requires checking the spins separately. The report is replaced atomically after each interval. Tail work grows with the cumulative history, so benchmark long custom budgets.

For mixed starts, supply a numeric NPZ with `x` (stored) and optional `crowded` matrices of ±1 spins in instance order, one configuration per row. The sampler uses at most half the chains for stored starts, or at most a third per supplied group for three groups. Remaining chains use the default initialization. Only the physical replica is changed in tempering. Preserve the required sector.

Before a diagnostic or time-cap abort, the pilot saves physical spins in the report path plus `.npz`. Pass that file to `score --spin-warm-start` with a new report path, a new seed and a revised cap. Omit `--early-abort` to observe through the original alert. This starts a new screen and repeats burn-in. It does not resume the old RNG, other replicas, statistics or budget. Instance, model and parameter identity and spin shape must match. Existing invalid-kernel and state failures remain failures.

[Replay results, timing, false alarms and reproducible commands](experiments/spin_watch/README.md)
