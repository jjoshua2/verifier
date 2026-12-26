# Research verifier

Use this branch to decide which states merit a full submission check. The
[research index](https://github.com/jjoshua2/open-problems/blob/research-index/VERIFICATION.md)
ships a pinned copy of the runtime and the agent launcher. A single pull of that branch is enough.
Only QMBL can report an official measurement. Never mix these scorecards with upstream cards.

## Research-stable 2.2

For sampled states both `run_pair.py` and a manual `combine` require one first and one
second score. Two runs using the same sampler can still be compared as diagnostics.
A sampled combination with only one variant fails verification even when its seeds differ.
The research checks also reject the historical accelerated HEG markers. A scorecard alone
cannot authenticate an evaluator or prove independence. Keep the source hashes and run logs.
The separate, unchanged upstream rehearsal uses the upstream decision rules.

The first lattice measurement now splits large connected arrays before NetKet applies the
wavefunction on supported JAX operators. A small `--chunk-size` alone can leave the full
set of connected configurations in memory. The outer batches use NetKet's local-energy
kernel, the same sampled configurations and the same per-block checks. The allocation
target for connected rows is 32 MiB. Model intermediates, compilation, other operators
and other devices can still require more memory.

## Run a pair

Use Linux with the child process isolation required by QMBL, Python 3.13 and a fresh environment.
Keep state files and results outside the verifier. Use the current instance JSON, including its rows.

```bash
python -m pip install -r requirements.txt
python op_verify.py --version
python run_pair.py --instance-file "$INSTANCE" --state jax:state.py:build \
  --params params.npz --configs reference.npz --dir measurements/run-001
```

Use the state specification from the entry. Supply `--configs` for the independent log-amplitude
reference when available. Omit it to skip that comparison and disclose the omission. For an MPS
install `requirements-mps.txt` as well and use `--mps state.h5` in place of the state, parameters
and reference. The two MPS energies are deterministic contractions with separate sampling checks.

The runner selects two distinct seeds before it measures anything. Explicit `--seeds A B`
are for predeclared experiments or reproduction. The directory must be new. Keep the plan,
both logs, scorecards, entry, warnings and summary, including failed runs. It runs the first
measurement, the alternate measurement (`--second` for sampled states), then `combine`.
The default time cap is four hours per sampled measurement, adjustable with `--max-hours`.
If a scorer exits before producing a score, the runner records its exit code, stage and
last available progress in a failed summary. An interruption of the runner itself can leave
only the plan and logs. A successful pair exits zero with
`summary.json` reporting `passed: true`. Inspect warnings. This evaluates one state, without
establishing that it beats any particular reference or that both samplers mixed across phases.
The record rule compares against the supplied rows, so check their freshness independently.

Check `unreliable_sigma_seeds` in the entry and pair summary. A Hill tail estimate below
two warns that the reported error may be unreliable. Replicate with fresh seeds and inspect
chain and block estimates before interpreting a small gap. The warning alone does not change
the QMBL agreement rule. Version 2.1 writes missing numerical diagnostics as JSON `null`,
with their original values indexed by JSON Pointer in `nonfinite_fields`. The summary
lists these by sampler. For example, the 0.1% tail estimate needs at least 50,000 samples.
A missing or non-finite energy per site or uncertainty always disqualifies a measurement.

For an inexpensive screen, use `op_verify.py score` with a small `--min-samples` and one
`--seed`. A spin screen may also use `--spin-burn 256`. A card can qualify for its requested
budget and still be labelled `screen`. The research combiner refuses short cards even in pairs.
Use the full runner on a frozen checkpoint with fresh seeds after choosing a winner.

## Interpreting a repeat measurement (research-stable 2)

For an expensive spin state, `score --second --spin-chains 16` keeps the default 4,096
warm-up sweeps on each of 16 chains unless you also override `--spin-burn`. It can expose
drift after a short historical warm-up. Fewer starts can miss sectors, so the verifier
marks this as a screen even with 65,536 draws. Pair requires the standard chain counts.
The lattice scorer checks the number of sweeps it actually receives before counting them.
The separate upstream rehearsal records a warning on the affected NetKet pin.

An exact reference and two zero-error estimates may differ by a few floating-point steps.
In this case the lower-energy sanity check allows 16 units in the last place of the
reference total. It preserves the estimates and reports the gap and allowance in
`exact_check`. With any nonzero combined uncertainty the original three-sigma test applies.
An exact ground state cannot be a new record, even on a single scorecard. Significance
is undefined at zero combined uncertainty and is reported as JSON `null`.

For the 288-site periodic Hubbard entries, the sampled scorer includes
[the tilted cluster patch](https://github.com/jjoshua2/open-problems/blob/11b6957fb0d763915cf98353b22322cf51a18628/research/hubbard-tilted/verifier-tilted-hubbard.patch).
Site order follows `tj.tilted_square(12, 12)`. It is a periodic square torus with
edges (12, 12) and (−12, 12). Do not reshape it into a rectangular lattice.
Run `nk_hubbard_tilted` in `tests/test_physics.py` to check the bond counts, free
levels and small-cell interacting spectrum. The MPS route is unchanged.

## Compare a fast evaluator with the packaged state

```bash
python op_verify.py compare-evaluators --instance-file "$INSTANCE" \
  --state jax:state.py:build --params params.npz --configs candidate.npz --out replay.json
```

Save the candidate evaluator's actual outputs on fixed, valid configurations. The NPZ contains
`x` of shape (batch, degrees of freedom), `logpsi` of shape (batch,) with phase in its imaginary
part, and optionally a vector `eloc` (lattice total local energy) or `kinetic` (continuum total
kinetic energy). Use the same parameter file, coordinate units, site order and conventions.
Include representative held-out draws and sensitive cases such as small separations and near nodes.
The scorer enables JAX x64 and reports the actual dtypes. A model that hardcodes float32 still
needs a double-precision implementation for the reference. Inspect the log magnitude, wrapped phase
and energy errors separately. The default absolute and relative tolerances are 1e-7, with absolute
tolerance only for log magnitude and phase. Declare different tolerances in advance and keep them
small compared with the effect being studied. `--allow-global-phase` removes one constant phase.
Passing this diagnostic says nothing about the distribution of sampled configurations.

## What changed from the pinned base

Base [QMBL v1.14.3](https://github.com/quantum-many-body-leaderboard/verifier/commit/83528b6fd8fe40032b6ff8f5d33c30b8a3db42be).
Adapted from the following pull requests to that repository.

- [#4](https://github.com/quantum-many-body-leaderboard/verifier/pull/4) draws and discards the actual burn-in sweeps. Research pins NetKet 3.23.0 and keeps the full 4,096 spin sweeps.
- [#10](https://github.com/quantum-many-body-leaderboard/verifier/pull/10) lengthens HEG burn-in when steps are small, up to ten times the baseline. Inspect `burn_cap_reached` and mixing diagnostics. [#6](https://github.com/quantum-many-body-leaderboard/verifier/pull/6) adds opt-in `--heg-burnin-refresh` for a separate, predeclared run. Redraws occur only during burn-in. Check distinct starts for crystals and avoid selecting whichever protocol produces lower energy.
- [#15](https://github.com/quantum-many-body-leaderboard/verifier/pull/15) adds a zero-mean diagnostic to supported second lattice evaluations. It warns without changing the energy. Investigate outliers before interpreting a small gain.
- [#14](https://github.com/quantum-many-body-leaderboard/verifier/pull/14) exploits MPS charge blocks with a dense fallback. The sampling check tests the mean imaginary local energy against its uncertainty for complex states. See [MPS_FORMAT.md](MPS_FORMAT.md).
- [#11](https://github.com/quantum-many-body-leaderboard/verifier/pull/11) checks supported lower-bound certificates using exact arithmetic. See [LOWER_BOUNDS.md](LOWER_BOUNDS.md). These are a separate proof path.

Research cards record the instance including reference rows, evaluator source, parameters, state
hash, dependency versions and verifier source. Combining also checks the budgets, burn-in,
seeds, flags, energies, uncertainties and compatibility of both cards. The usual agreement limit
is 2.5 combined standard errors. The record margin is strictly greater than two combined standard
errors. These are consistency checks on local evidence. They cannot authenticate someone else's
files, validate transitive imports or eliminate selection bias.

## Reproduce the checks in a full checkout

```bash
python -m pip install -r requirements-test.txt -r requirements-mps.txt
python -m pytest -q tests/test_research.py tests/test_zero_mean.py tests/test_pair.py
QMBL_FULL_PAIR=1 python -m pytest -q tests/test_pair.py
python -m pytest -q tests/test_continuum.py -k 'not molecule'
python -m pytest -q tests/test_score.py::test_burn_in_runs tests/test_second.py
python tests/test_mps_blocks.py
QMBL_LOWER_FULL=1 python -m pytest -q tests/test_lower.py
```

The full pair checks two 131,072-sample measurements against an analytically enumerated
nine-site Hubbard trial state. On AVX-512 Linux with a C++ compiler, run
`python tests/xcheck_fast_heg.py /path/to/open-problems` with the two commits in that script
available locally. This checks log amplitude, phase and total kinetic energy for eight fixed
configurations of the capped 21-electron PR #39 checkpoint. Repeat for any changed kernel or state.
