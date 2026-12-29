# Does the 256-chain sampler mix on square 196?

This is a **production diagnostic** on
[QMBL #634](https://github.com/quantum-many-body-leaderboard/open-problems/pull/634).
No data came from the live score. No change was made to its verifier or files.
The archived starts and the short history make this ineligible for a score.

## First protocol (pt-full-physical-v1)

**Fails the short-run mixing check.** The [diagnostic report](diagnostics.json)
has energy split R-hat 1.0065 but log-amplitude split R-hat **1.0573**,
above the unchanged 1.05 failure threshold. At the same length the held-out
archive gives 1.065–1.077 for log amplitude, versus 1.0048 on its whole
history. The absolute gate still fails. The short series cannot resolve
long-time behavior. It neither clears nor invalidates an independent full pair.

* Energy −0.4769849 per site, SE 0.0000435 (0.0000445 by start group).
  The independent estimate −0.4770221 ± 0.0000313 is 0.68 combined SE away.
  Bulk and tail energy ESS were 7,749 and 8,451. Log-amplitude ESS was
  3,465. Néel order was slower still, with R-hat 1.099 and ESS 1,940.
  Every observable mean was within 1.76 combined SE of the held-out archive.
* All 8,192 physical draws changed and passed the probability checks with
  zero discrepancy. The least active chain accepted 736 full exchanges.
  There were 523 physical slot changes, with 91 chains never changing
  slot. Mean signed spin overlap with the starting row went from 0.489
  after one sweep to 0.003 after 32. A moving chain can still be correlated.
* There were 1,780 dense replays, peak drift 1.91e−6 or less and final
  error below 1e−8. All 33 [independent energy checks](netket.json)
  matched within 3.44e−13 per site, including the largest departure.
  The Hill estimate was 2.34, one of 32 half-pools below 2. The largest
  draw supplied 4.6% of the sum of squares. Preserve warnings on tail
  behavior, mode separation and bulk ESS. The usual 10,000 ESS target is
  larger than this entire screen.
* The blocks took 778.33 and 1,006.80 s on a shared Xeon with eight
  OpenMP threads, 55.79 s per sweep overall. Other validation work
  overlapped. Scaling to 256 sweeps gives 3.97 h for moves alone.
  The [other worker's projection](https://github.com/jjoshua2/open-problems/blob/ce1633317b58e21715161ef831c7d5734a3913f8/log/2026-12-29-X-sq196-06-634-guided-burn-timing-Hubbard.md)
  was 28.02 h for ordinary moves and 5.93 h for first energies using one
  thread on its host. Treat the two timings as different environments.
  The earlier 32-chain matched comparison is in the [protocol](README.md).

## Frozen setup

* [Square state and solver](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust),
  14 × 14 periodic, J₂/J₁ = 0.6, zero magnetization. The signed polynomial uses
  the archived 0.80 and 0.64 coefficients. See [input hashes and timings](full.json).
* The trajectory used [this revision](https://github.com/jjoshua2/verifier/commit/0eda27c64799433b63dcb93e4df2633d42c17e5e)
  of the first hybrid sampler. It ran 256 parallel chains with 16 temperatures
  each for two 16-draw blocks, seed 9634021. Every draw includes all 196
  physical exchange attempts. No thinning, exclusions or burn data.
* Each physical start is a different archived configuration. Take draws 48,
  144, 240 and 336 from each of the 64 chains of hold-57013. The other 15
  slots per chain use translations of [16 pilot ladders](hot.npz) sorted by
  temperature, after 64 guided sweeps. This deliberately skips the scoring
  warm-up. A long warm-up can scatter the temperature labels differently.
  Do not extrapolate these swap rates to a whole run.
* [Independent archive](https://github.com/jjoshua2/open-problems/blob/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/acceptance/out/hold-81233.npz)
  supplies a comparison on the same signed state with different starting
  data and randomness. Its 64 chains have 384 saved draws each, spaced two
  sweeps apart under a different transition rule. It is a sampling check,
  not an exact result or an ordinary NetKet timing control.
* Compare per-site S·S energies, nearest and diagonal σᶻ products, squared
  Néel order and the sum and difference of the two stripe powers. For each
  difference use the quadrature sum of the two verifier SEs, raising the
  hybrid SE if necessary to the SE of the 16 pilot-group means. Each group
  includes all four starts from each of its source chains. This sensitivity
  check accounts for shared starts only approximately. The 32-draw reference
  windows are reshaped slices of existing chains, with dependence between
  nearby slices. They illustrate length effects on split R-hat.
* For every retained row, [the offline solver](controls.py) evaluates the
  local energy via the archived block update and the signed wavefunction.
  Both the offline solver and the regular C amplitude host run in isolated
  children. The solver shares algebra with that host. It never produces
  inputs to the sampler or to a score. Check it on the first 4 draws from
  each of the first 8 chains in hold-57013 (max error 1.37e−13 per site)
  and against [the verifier's dense sum](netket_check.py) on a random 32
  production draws plus the largest absolute departure from the median.
  The [full history](full.npz), offline [block one](control0.npz) and
  [block two](control1.npz) preserve chain order. Energies in this diagnostic
  are already divided by 4N relative to the verifier's Pauli totals.

## Cost of numerical checks

A full dense replay used to rebuild the whole inverse at every accepted
exchange, then use only the independently calculated LU log determinant.
The replay now works directly from spins. All LU evaluations, proposal
checks, acceptance tests, refresh counts, thresholds and seeds are preserved.
The normal fast path still rebuilds its inverse when needed.

[One-thread measurements](replay.json) used process CPU time on the same
machine, alternating order between the two implementations. All endpoints
and six metadata columns agreed byte for byte. The 128 forced replays ran
4.28× faster. Over 4,096 normal paths with 67 automatic replays the aggregate
CPU-time ratio was 1.21×. The direct proposal control was unchanged in code
and took about 2 ms total per version. These numbers exclude C host calls,
temperature swaps and the physical exchange sweep. The trajectory timings
above predate this optimization.

## Reproduce

Follow the [build instructions](README.md#reproduce) and use the same environment.
Set V to this checkout and ENTRY to the absolute path of the frozen transfer/entry.
The input archive and solver live in the linked open-problems source tree.
Use the supplied hot.npz for the exact starting ladders or omit the --hot
argument to regenerate them. Use the original revision of the sampler for
the original timings. The scripts live in this checkout.

```sh
D="$V/experiments/spin_production"
A="$ENTRY/../../acceptance/out"
export PYTHONPATH="$V" OMP_NUM_THREADS=8
git -C "$V" worktree add --detach "$PWD/v1" 0eda27c64799433b63dcb93e4df2633d42c17e5e
cp "$D/mixing.py" v1/experiments/spin_production/
python v1/experiments/spin_production/mixing.py "$ENTRY" "$A/hold-57013.npz" full --hot "$D/hot.npz"
for i in 0 1; do
  python "$D/diagnose.py" "$ENTRY" full.npz "control$i.npz" --block "$i"
done
python "$D/logabs.py" "$ENTRY" "$A/hold-81233.npz" held-log.npz
python "$D/diagnose.py" "$ENTRY" full.npz diagnostics.json \
  --controls control0.npz control1.npz --heldout "$A/hold-81233.npz" --held-log held-log.npz
python "$D/netket_check.py" "$ENTRY" full.npz control0.npz control1.npz > netket.json
git -C "$V" show 0eda27c64799433b63dcb93e4df2633d42c17e5e:qrec_verify/guide.cpp > baseline.cpp
OMP_NUM_THREADS=1 python "$D/replay.py" "$ENTRY" "$D/hot.npz" baseline.cpp > replay.json
```
