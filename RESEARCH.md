# Research verifier

Use this branch to decide which states merit a full submission check. The
[research index](https://github.com/jjoshua2/open-problems/blob/research-index/VERIFICATION.md)
ships a pinned copy of the runtime and the agent launcher. A single pull of that branch is enough.
Only QMBL can report an official measurement. Never mix these scorecards with upstream cards.

## Research-stable 2.13.0

Use this revision for new runs. Resume existing jobs with the exact runtime, inputs and command that started them.
**The reported standard error can change.** `stats.blocking` compared its test statistic with the chi-squared limits in
reverse order of degrees of freedom. It now follows Jonsson (2018), Eq. 20 (#73). On uncorrelated data it stops at the
first level, where the old order almost always went on. `sigma` is the largest of three estimates, so it changes only
where the blocking estimate is that largest one. In 540 simulated runs it moved by at most 4.4%. Energies and samples
do not change. A result close to a limit that uses `sigma` can pass or fail differently, so both runs of a pair need
this version. Never combine or compare error bars across the change without saying so. QMBL v1.14.3 has the old order.
The second measurement calls host states (`c:`, `python:`, `torch:`, `julia:`) directly, without a compiled wrapper or
padded rows (#75). `--chunk-size` and `--spin-batch` still limit the rows of one call. Energies are the same to the last
bit, except for libraries whose own rounding depends on the batch (up to 1e-6 on one single-precision library).

## Research-stable 2.12.1

Use this revision for new runs. Resume existing jobs with the exact runtime, inputs and command that started them.
Since 2.12.0, the isolated state process drops all capabilities and sets `no_new_privs` before running the state (#74).
This requires `setpriv` from util-linux. Frames returned by the state process are limited to 256 MiB by default,
adjustable with `QMBL_MAX_FRAME_BYTES`. A non-accelerated pair in which either sampler skipped the crowded-start
check cannot be verified or claim-ready (#72). `continuum.potential_energies` reuses its JIT-compiled Ewald map,
giving the same energies (#76).

## Research-stable 2.12.0

Use this revision for new runs. Resume existing jobs with the exact runtime, inputs and command that started them.
Since 2.11.0, `--plain` spin scores and pairs save progress about every 30 minutes, during warm-up and production,
and the same command continues from the save. A save from another state, settings or verifier version is refused.
An unbroken `--plain` run samples as before. Spin-half MPS sampling checks size their batches from the largest
charge sector and the QR workspace under the existing memory ceiling, keep every draw, and report a check that
cannot fit as skipped. `--plain` keeps the original sampling batches. The other changes since 2.11.0 are test
fixtures and the GitHub test groups.

## Research-stable 2.11.0

Use this revision for new runs. Resume existing jobs with the exact runtime, inputs and command that started them.
This release includes delayed determinant updates during guided spin burn-in and corrects the startup
charge in its time projection. It keeps every sweep, replica and production check.

The gas kernel, crowded-start gate, packed energy checks, hydrogen orbital support and MPS variance changes
below work together. An accelerated gas pair has its own verdict. Use `--plain` on a **new** gas pair for
standard research evidence. A failed comparison on crowded chains triggers a second diagnostic with the
packaged state. It does not change the sampler or remove the accelerated label.

### December 31 integration controls

Use fresh output directories for the new source digest. Never re-stamp an older
result to make a pair. State hashes now bind the variable tree, source file, selected
factory, checkpoint, orbital file and physical instance. Store the original source
tree too. A top-level file hash cannot attest arbitrary imported Python dependencies.
Pairing also checks the chosen instance and units before comparing energies.

* Probe both occupied spin sectors in every cell direction. The ordinary CPU 3D
  Ewald sum drops only images with an explicit error bound. The full stencil remains
  available for checks. Never multiply isolated kernel timings to predict pair time.
* Read thermalisation, tail influence and imaginary mean warnings on both cards.
  A constant real local energy is insufficient to identify an eigenstate.
  Total variance includes the imaginary second moment. Uncertainty in the energy
  mean still uses the real observable. A deadline can stop production before an
  estimate exists. Keep that receipt and the checkpoint.
* For a lattice MPO, research pairs require 512 independent samples per seed,
  the NetKet cross-check and agreement of the two log squared norms to 1e-8.
  This catches a cancellation example even when the two sampled energies agree
  statistically. It cannot exclude all gauge errors. Canonicalize before export.
  A skipped check is a screen. The upstream rehearsal uses the upstream format.
  A dense Ising check can reuse single-spin environments. The Hamiltonian still
  supplies the connected rows. Each sampled row has a directly recomputed flip
  and the whole chunk falls back on disagreement. See sampling.single_flip_rows.
  Unrotated spin-half blocks size the sampling work from the largest charge sector
  and the QR workspace, under the existing 8 GB ceiling. See cost.spin_sampling.
  A complex QR carry can promote real tensors. For mixed storage the budget
  includes a complex128 canonical copy in addition to the original blocks.
  The sampler keeps every draw, tiles NetKet connections and evaluates all
  nonzero matrix elements. A sector or connection list that cannot fit is
  reported as a skipped check. The independent total-spin-z check reuses
  stored Sz blocks while contracting its own operator. Use --plain for the
  original sampling batches and a separately loaded Sz plan.
* Use an explicit, well-conditioned active orbital frame if the full basis is
  refused. Conditioning and direct Coulomb and exchange probes are diagnostics
  and cannot certify total energy error. A submitted Gaussian kernel must
  be checkable, even if the orbital count would otherwise permit factorisation.
  The second sampler uses a verifier-owned estimator.

## Running a lattice pair

```bash
python run_pair.py --instance-file instance.json --state jax:state.py:build --params params.npz \
  --max-hours 8 --dir runs/candidate
```

What leaves every number as it is happens by itself, for `pair` and `score` alike:

| By itself | Where | What it does | When it steps back |
|---|---|---|---|
| Saved progress | Hubbard, t-J, spins, phonons and bosons, and electrons in open space (atoms, molecules, hydrogen, quantum dots) | the same command continues a killed run | see the next section |
| Compact second estimator (`--spin-compact`) | spins, second sampler | skips connected rows with zero weight. Every block is checked against the dense estimator | if the first check differs, the block and the rest of the run use the dense estimator. The log and `compact_fallback` on the card say why |
| Reuse of repeated inputs (`--spin-host-dedup`) | spins with a `c:` state, first sampler | evaluates runs of identical configurations once per energy call | if the first call with repeats differs in any bit, all calls are ordinary from then on. `spin_host_fallback` on the card says why |
| Spin report (`--spin-diagnostics`) | spins, both samplers | writes `*.diagnostics.json` and prints warnings | it never stops a run, because its signs can be wrong |
| Stop of a run that can't finish | Hubbard, t-J, spins | ends burn-in or sampling once the rest would miss `--max-hours` even at twice the best speed measured so far | time alone decides, never an energy. While other work keeps the machine busy it only warns. The card is unqualified with `stop: cannot_finish_in_time`, and the log suggests a longer limit |
| Energy check without padding | Hubbard, t-J, spins, impurities, hydrogen in a basis, both samplers | leaves out rows that only fill up a sample, and evaluates more rows per call | if log psi of the same rows depends on the batch, the check starts again with 64 rows per call. `speedups` on the card says how many rows it used and why not more |
| Laplacian with shared work | JAX and flax states of a gas, dot, atom, molecule or hydrogen solid with 150 coordinates or more | evaluates what all directions share once and takes up to 32 directions together. The same numbers to rounding, about 1.8 times as fast | if the state can't be exported this way, that takes over ten minutes or too much memory, or it differs from the first export along random directions by 1e-9 |

One more thing happens by itself and does draw other samples. The second spin sampler keeps a sample every
4 sweeps instead of every sweep. Its 1,024 chains hold only 64 samples each, and one sweep apart, chains that have
settled fail the R-hat test on near-critical states. The warm-up, the 65,536 samples and every limit are
the same, and the run needs about 5% more sweeps. The card says `sweeps_per_sample`, and the audit
refuses a second spin card without it. The acceptance gate still counts movement from sweep to sweep, so its lower
limit means the same. Its test for frozen chains looks at the last quarter of the run, which is now 64 sweeps
instead of 16, so a chain that rests for a short while no longer counts as frozen. See the
[test on states with known energies](experiments/spin_second_spacing/README.md).

`--plain` turns all of them off. An option given by hand still counts next to it.

These change the sampling, the starts, the budget or the kind of evidence, so they stay a choice:

- `--spin-guide` and `--spin-hybrid`: other proposals. Worth trying on costly projected states.
- `--spin-burn`, `--spin-starts`, `--spin-warm-start`, `--spin-chains`: other budgets or starts, for
  screens and tests. Such a run may not count as a full measurement.
- `--early-abort`: stops on alarms that can be wrong, so its result is never evidence, also when the
  run survives. Use it for a cheap look at a new state.
- `--spin-batch`: for a machine short of memory. It isn't faster, and rounding in other batch
  sizes can send a chain another way.
- `--spin-trace`: keeps sampled configurations on disk. A restart verifies and preserves the earlier witnesses.

## Continue a stopped lattice or electron-gas run

On Hubbard, t-J and spin states, `pair` and `score --out FILE` save their progress after every
burn-in chunk and each block followed by another one. If the job was killed, **give the same command again**.
It continues with the same seeds in the same directory. There is no option to remember.

```bash
python run_pair.py --instance-file instance.json --state jax:state.py:build --params params.npz \
  --max-hours 8 --dir runs/candidate        # and the same line again after a stop
```

The checkpoint holds the sampler and check generators, chain histories, checks and elapsed time.
For a deterministic state at a fixed sample budget, the same random keys reproduce the chains and
check positions. Timings and forecasts can differ. Near a time limit, the stopping block can also
differ. The scorecard lists each restart in `resumed_at`.

- **Refused, with the difference named and nothing overwritten:** progress of another seed,
  sampler, budget, time limit, chunk size, instance, state file, parameter file, kernel, verifier
  source, dependency version, CPU model, core count, device or thread setting, a damaged file, and
  a directory that a running process still uses. A helper file that the provenance doesn't hash,
  such as C++ source next to a Python state, is caught by evaluating every saved chain again
  before the first new sample. A score that refuses ends with exit code 4.
- **Never extended or repeated:** the time before the stop counts towards the limit, up to the
  last save. A finished first scorecard is kept. A pair with a result in `summary.json`, passed
  or failed, never reopens. Only a scorer ended by a signal can continue.
- **State with memory:** a state that updates its numbers along a chain can differ in the last
  digits after a restart, and its chains can then part from those of the unbroken run. That is a
  valid run, but not the same one. A state that computes log psi from the configuration alone
  has no such difference.
- **Guided and hybrid spin runs** save after the first four guided sweeps, each further
  chunk of up to 64, the 16 ordinary sweeps and each continuing production block. The
  checkpoint includes the hybrid physical sampler, movement counts and both guide random streams.
  A restart checks the guide file and compiled engine, every replica and the physical slots.
  Keep the compiler, flags and guide fixed.
- **Passive spin diagnostics and traces** continue from the same progress file, including prior
  warnings, history and trace witnesses. The first report appears with the first checkpoint.
  An existing trace must match the report and the replay. The diagnostics alone cannot restore
  a run. Earlier revisions and warm-start screens cannot supply a checkpoint for this code.
- **Electrons in open space** save after every 100 moves of the burn-in and every block, but never spend more than about 5 % of the time on it.
  Hydrogen uses the same storage as other molecules. Only the selected columns of completed blocks are kept for the
  closing checks. A timeout during burn-in, sampling or local-energy batches produces an unqualified receipt with
  the actual counts and no energy estimate.
- **Without progress** are solids, hydrogen in a basis set, impurity models and MPS runs, spin
  screens (early abort or custom starts), `--upstream`, and scores without `--out`. If a save
  fails, the log says so and the measurement proceeds from memory. Keep progress files private.
  Their checksum catches accidental damage. It cannot authenticate someone else's measurement.
- **`--plain`** on `pair` or `score` turns this off for lattice runs.
- **Electron-gas runs** (HEG2D, HEG3D) keep the same file, `<out>.progress.npz`, and the same command continues them.
  They are saved at most once an hour of wall time, and also at the end of burn-in and after the last block, so a
  stop in the closing checks does not repeat the sampling. The file holds the random key, the walker positions and
  their log|psi|, the step and burn-in count, the uniform-redraw counts, every completed block, the compression
  positions, the repeat check and its generator, the accumulated compiled-kernel comparisons including each
  share of its limit, and the band probe. A run with spin exchanges also saves their independent random generator
  and the counts for warm-up and for the whole run. Replay of the last energy adds no comparisons to the next
  block. Both samplers, the ordinary code, the compiled kernels and the worker pool continue exactly.
  After a kernel fails its checks the
  ordinary run retains the reason and the time already spent. Continuing it does not try the rejected kernel
  again. If a saved kernel cannot be used, the verifier refuses to overwrite its progress. An electron-gas
  run with `--plain` also saves and continues. `--upstream` pairs keep no progress.
  Production mobility uses the final burn-in positions as its starting point. Before recording a restart,
  the verifier checks the saved counters, stop history and active diagnostics. The kinetic methods
  must also match, including the number of shared derivative directions. After at least one block,
  it recomputes the final local energy and both kinetic estimates for up to 16 chains, limited to one
  energy chunk. This can catch a changed phase with unchanged amplitude. It adds no samples.
  Rejected files stay intact. Keep interrupted jobs on their original verifier revision.
  The completed gas card records moves per sample in `thin` and the repeated amplitude comparisons
  in `repeat_check`. Before combining scores, the audit checks the number of whole blocks needed
  for the requested budget, burn-in boundaries and step limit, planned refresh counts, sampler
  description and repeat evidence. Reaching the adaptive burn cap is still reported separately.
  These checks establish internal consistency only. They cannot authenticate a card or establish mixing.

A host state (`python:`, `c:`, `julia:`) also receives integer configurations without a detour
through floating point. The numbers are the same. On 400,000 rows of 512 occupations the
conversion took 0.07 s in place of 6.1 s.

```bash
python -m pytest -q tests/test_resume.py                   # small runs for both samplers
QMBL_FULL_PAIR=1 python -m pytest -q tests/test_resume.py  # and a full pair killed twice
```

## Running an electron gas pair

`op_verify.py score` and `run_pair.py` use every gas speed-up that fits the run. There is
nothing to ask for. Where one does not fit, the ordinary code runs, the log says why, and
the card records it in `speedups` (a pair's summary lists both runs):

```json
"speedups": {"heg_kernel": {"used": false, "why_not": "no compiled kernel covers this state (...)"}, "heg_workers": 4}
```

`--plain`, on both commands, turns these off as well: only the packaged state is evaluated,
by one worker. Use it for a standard measurement of a state that a compiled kernel covers.
The plan and the card then say `speedups: off`.

Compiled kernels and local-energy workers use the same proposals as the packaged state for
a fixed sampling protocol. The default run also exchanges spins where both are present.
`--plain` disables these exchanges. See the spin protocol below before comparing runs.

### Periodic cells

The boundary check translates an electron of each occupied spin by each primitive vector
and checks the prescribed twist. The compression check probes the closest pairs in each
spin combination down to tiny separations, even in the absence of nuclei.
For both periodic cells and open space, compression constructs only one chunk of transformed coordinates
at a time. It counts threshold crossings for each chain in the original map and sample order.

The Gaussian step is tuned during warm-up up to the length of the longest cell vector.
In a nearly uniform state the acceptance can remain high at every step size. Larger steps
then discard significant digits when the coordinates wrap into the cell.

For the default 3D Ewald sum the JAX pair calculation takes 27 real-space images.
`Ewald.build(A, full_images=True)` retains the original 125 for comparison.
The reciprocal sum, splitting, background and Madelung constant are unchanged.
Let d be the smallest spacing of the primitive lattice planes. After fractional
reduction, each of the 98 omitted images has one fractional coordinate of magnitude
at least 1.5. Its distance is therefore at least 1.5 d, even for a skew cell.
The splitting parameter times that distance is at least 6. The omitted contribution
is bounded by 98 erfc(6) / (1.5 d) hartree per pair before floating-point rounding.

### Compiled HEG kernels (accelerated evidence)

A kernel evaluates the sampler's log|psi| and the recorded local energies of a covered
state in C++.

| Kernel | State form | Tested |
|---|---|---|
| `capped3d` | HEG3D, fcc cell: Slater-Jastrow-backflow with a capped three-electron term | both spins, one down spin, polarized |
| `pair2d` | HEG2D, square cell, closed shells: iterated backflow, with or without spin waves, pair motion, lifts and their law. No crystals | one to three stages, each optional part, polarized |
| `rounds3d` | HEG3D, fcc cell: electrons that move in rounds (`state.py` of qmbl-gas-rounds-spin), plane waves, with or without waves of the spin density and the law of lifts. No crystals | two and three rounds, both spins, one down spin, polarized |

A state is recognised by its instance and by the names and shapes of its numbers. No
submitted code is loaded in the scorer for this. The ordinary code runs if no kernel
covers the state, off the Gamma point, on a GPU, with `--heg-burnin-refresh`, or on a
machine without g++ or AVX-512. It also runs below 16 electrons: there it needs less than
an hour a run (0.1 h for 10 electrons in 2D, 0.4 h for 14 in 3D, 1.8 h for 26 in 2D, 110 h
for 184 in 3D), and its pair can be `verified`.

**The protocol stays.** Both samplers, the step tuning, the warm-up, thinning, budget and
gates are those of `continuum.py`. JAX draws the same proposals and uniform numbers from
the same keys. The tests compare whole chains.

**The packaged state stays the reference.** Every gate still asks it, and a run compares
the kernel with it:

- before the first move: log|psi| and the phase of all chains, and the total energy
  and both kinetic energies of two configurations. If they differ the ordinary code
  runs instead;
- in every block: log|psi| and the phase of the samples of the repeat check, and in the
  first block the energies of eight samples. Also log|psi| of every scored sample from the code of the energies, against
  the code of the moves. If they differ, the samples are dropped and
  the run starts again with the ordinary code and the same seed, in the time that is left;
- at the end: the recorded kinetic energies of the 256 `kinetic_paths` samples against
  automatic differentiation of the state, and their potential energies against the verifier's own Ewald sum. A
  difference here fails the gate `heg_kernel`.

Limits are 1e-7 on log|psi| and phase, and 1e-7 + r |E| hartree on energies.
The relative tolerance r is 1e-6 on crowded starts and 1e-7 thereafter. Near determinant
zeros the two calculations can lose digits. If one of the two start energies fails and
a hundred starts are available, a hundred rows decide instead. The first block checks
the eight new rows of the repeat check. Comparisons of a hundred rows or
more, the closing one among them, allow one finite
outlier per complete hundred rows up to 1e-3 × max(1, |reference|) hartree, counted
in `spared`. `share_of_limit` holds the largest difference over its limit, at most 1. The audit of a pair checks these
numbers and the limits, not only the verdict. All independent `kinetic_paths` limits still apply.

**The evidence is separate.** Cards say `evidence: accelerated` and hold the kernel's
name, form, source hash, origin and verifier commit, and the comparison (`heg_kernel`).
A pair with a kernel in one or both runs gets `accelerated_pair`. It is never `verified`
or `claim_ready`. The two runs share the energy code, so they check the
sampling and not that code. The comparison above does that. A pair in which no kernel
ran is an ordinary research pair.

The second measurement ordinarily takes finite differences of psi. With a kernel both
runs record its forward Laplacian. Finite differences of the packaged state are still taken
on the 256 samples of `kinetic_paths`.

`capped3d` links the OpenBLAS in numpy's wheel. The kernels are compiled in a private
temporary directory at every start (4 to 8 seconds).

`rounds3d` holds two programs. One evaluates log|psi| and the moves. The other, the engine the states were trained
with, takes the energies. Neither uses `-ffast-math`, which made an earlier build of that engine wrong on GCC 14.

What that means for a full pair, from Open Problems #583 (3D, 130 electrons, rs 50) on 4 cores with AVX-512:

| | first run | second run |
|---|---|---|
| warm-up | 15 min | 3.2 h (338,000 moves of one electron) |
| 65,536 samples and their energies | 1.4 h | 1.6 h |
| closing checks, mostly on the packaged state | 2.1 h | 3.2 h |

That is 12 hours for the pair, with other work on the same machine. The ordinary code needs 34 seconds for one energy of this
state, so 25 days for the energies of one run (14 days with the shared Laplacian). Closing checks are now most of the time.

The pair passed: -14478.10 +- 0.12 and -14478.22 +- 0.12 microhartree per electron, together -14478.16 +- 0.09. It ran on
commit 8c6095d. Later commits changed the audit and the spin check. The sampler and the energies are the same bit for bit in
a small test.

### Local-energy workers

On the CPU several chunks of local energies are worked out at a time: one per core, no
more than the rows need, and no more than fit in 60 % of the free memory by XLA's own
count for one chunk. `--heg-workers N` fixes the number. The rows, their order and the
energies are the same for every number. Keep the chunk size fixed when you compare.

Free memory means what this process can still take. Limits of its own memory cgroup and
of every one above it count, in cgroup version 1 and 2, and file cache that the kernel
drops on demand counts as free.

The checks after a measurement ask for up to 4,096 values of log psi at once. That takes
15.5 GB of scratch space for a flow-type state of 229 electrons in 3D and used to end a
finished run for lack of memory. On the CPU a batch that needs over half of the free
memory by XLA's own count now goes in halves (`FittingRows` in `qrec_verify/rowbatch.py`).
A batch that fits is one call. If a CPU allocation still fails during compilation,
execution or synchronization, the verifier tries the same rows in smaller batches in
their original order. One failed row ends the check. An operating system kill still
ends the process. A rerun can recover sampling from the last progress file.

When splitting occurs, `closing_logpsi` on the scorecard records the largest request,
the number of splits, the allocation retry count and any resulting batch limit.
These are implementation diagnostics. Sampling, gate thresholds and the number of
rows checked stay fixed. No rows are discarded.

- The ordinary code uses them for the recorded energies and for both packaged
  calculations of the closing kinetic check.
- With a kernel they serve that closing check only. The compiled code runs its own
  threads and is never called concurrently. See the
  [CPU replay](experiments/heg_replay/closing-workers.md). For large states a small
  chunk (`--chunk-size 1`) keeps more workers busy.

## Every electron-gas score now ends with a crowded-start check

A state can hold most of its weight in tight clusters of electrons that no other gate sees. Each HEG `score`, and so each
run of a `pair`, now starts 128 short chains from its own samples with one cluster squeezed together. It takes about 5 %
of the moves. If the compiled walk cannot be validated, the packaged state repeats the diagnostic. Read `heg_crowding` in the scorecard and `crowded_starts` in the pair summary.

- **clear**: nothing to do.
- **hidden weight**: the score is not qualified and the pair fails. The energy describes only part of the state. Put a limit
  on the term that grows with the local density, for example `c * tanh(w / c)` for each electron, refit and score again. Don't
  change the seed to get a pass.
- **borderline** or **not run**: a warning. Say so with the result.

Try it on a new state before paying for a score. `--moves 1000` gives a first look.

```sh
python op_verify.py heg-crowding --instance-file "$INSTANCE" --state jax:state.py:build --params params.npz
```

`--no-heg-crowding` skips it on `score` and `pair`, and the card says so. Energies, error bars and random streams are the
same with and without it. `--plain` doesn't skip it, because it is a gate and not a shortcut. [DESIGN.md](DESIGN.md) has the rules and limits.

## Every electron-gas score with both spins now asks whether the spin order has settled

Which spins are neighbours changes only as fast as electrons walk past each other. In a dilute gas that can outlast the
warm-up, and then the energy describes spins that still remember the start. Six of our 60 entries of one state form were
2.5 to 38 microhartree per electron too low for this reason, all from short runs of our own.

After the measurement, one copy of the last sample of every chain exchanges random pairs of an up and a down electron,
accepted with the ratio of |psi|^2. That leaves |psi|^2 as it is, so no average may change if the samples were settled.
Compared are the opposite minus same spin neighbours, the long waves of the spin density and log|psi|. It takes 1 to 3 %
of the run's moves. Read `heg_spin_order` in the scorecard and `spin_order` in the pair summary.

- **settled**: nothing to do. **one spin**: nothing to test.
- **not settled**: the score is not qualified and the pair fails. Don't change the seed to get a pass. Warm up with
  exchanges in your own sampler, see how far the energy moves, and tell us if the state needs a longer warm-up here.
  With a compiled kernel the card also estimates the shift (`energy_change_per_electron`).
- **borderline** or **not decided** (too few exchanges accepted): a warning. Say so with the result.
- **not run**: the check itself failed, and with it the score. Send us the card.

Energies, error bars and random streams are the same with and without it. `--plain` doesn't skip it, because it is a
gate and not a shortcut. [DESIGN.md](DESIGN.md) has the rules, limits and tests.

## Gases with both spins now swap spins between the moves

The moves carry electrons and settle the spins only slowly. At 130 electrons and rs 50 (Open Problems #583) that takes more
than 15,000 moves from a random start, and the warm-up has 7,200. A full score of that sound state failed the thermalisation gate
for this reason. `score` and `pair` therefore exchange a random up and a random down electron, accepted with the ratio of
|psi|^2: once for each move of all electrons in the warm-up, and 16 times between two samples. The spins of #583 are settled
after 1,400 moves, and the energy forgets twice as fast, so its error bar is about 1.5 times smaller from the same samples.

**This is another protocol, not a speed-up.** The sampling differs, so energies and error bars of a gas with both spins
differ from those of 2.10.0 and of upstream, within the statistics. Gates, limits and budgets are the same. It applies with
and without a compiled kernel. `--plain` disables exchanges and retains the step cap. The card holds `spin_swaps` with the protocol's
name and all tries, a pair repeats the name as `protocol`, and the audit counts the tries against the warm-up and the
samples. A score with exchanges and one without never make a pair. The mobility gate counts the moves only.

## The independent local-energy check

`score` recomputes some local energies in every block with code of its own (32 samples in the first block, 4 in
every later one). It asked for log psi on every row of `get_conn_padded`, 64 rows per call, and that includes the rows
that only fill a sample up to `max_conn_size`: x itself with matrix element 0. On hydrogen chains in STO-6G these are
two rows in three at 16 atoms and five in six at 70, where one sample has two million rows.

The filled-in rows are now left out, and the number of rows per call grows from 64 to at most 1,024
(`qrec_verify/rowbatch.py`). It stops earlier at `--chunk-size` or `--spin-batch` if one is given, and when a doubled
batch might not fit the free memory. Samples, matrix elements and tolerances are the same, and no decision reads a
clock. A checkpoint saves the selected batch size and any reason growth stopped.

## Gaussian integral checks

For scoring, the largest singular value of the orbital coefficients must be at most 1,000.
This applies to full Löwdin bases and supplied orbitals. A full basis with a smallest overlap
eigenvalue below 10⁻⁶ fails before two-electron work. The verifier never drops columns to pass
this check. A state written in a well-conditioned subspace can supply that frame explicitly.

The card records the overlap range, coefficient norm, orthogonality error and direct Coulomb
and exchange comparisons in `integral_checks`. The comparisons use PySCF contractions in
the atomic basis for three large-norm columns and the column of lowest one-body energy.
Each tested difference must be at most 5 × 10⁻⁶ Ha. These spot checks cannot bound the
energy error of every state. Dense scores also check symmetry and nonnegative self integrals
before symmetrization. The sampled operator and MPS code use the same checked tensor.
The Cholesky tolerance controls atomic-basis residuals only. Above a coefficient norm of 40
it tightens from 10⁻¹⁰ to 10⁻¹³. Cards report the actual tolerance and rank.
Import checks the saved diagnostics against these limits and the orbital route.
Missing or inconsistent diagnostics prevent a verified pair.

## Any state above 128 orbitals

A sampled state over all functions of a larger basis, `--state flax:FILE.py --params PARAMS` as for a small one, is now scored. Before, only
determinants and states with at most 128 orbitals of their own were. Nothing has to be switched on.

A submitted `--kernel` is used only on the first measurement. Above 128 orbitals the verifier checks
one configuration per block against the full connected sum. Beyond one million connections it refuses
the submission before scoring. Omit `--kernel` to use random excitations for both measurements.
The second measurement always uses random excitations on this route. A built-in `det:` state uses
the analytic kernel twice, with an explicit exemption when the full check exceeds this limit.

A sample of 10 electrons in 300 functions is connected with over 3 million configurations, too many to ask a state for. The verifier draws 1024
double excitations for each sample, and 1024 single ones where there are more, with known probabilities, and divides by them
(`qrec_verify/chem_sampled.py` has the formulas). The average over the draws is the exact local energy for every state and sample, so the
energy means the same as below 128 orbitals. The draws add noise to every sample:

- The error bar contains it. A configuration that comes back gets new draws, since a fixed draw would leave an error that never averages out
  and that the error bar would miss.
- `variance_total` contains it too, so it is above the state's own variance. The card says so in `sampled_doubles`.

How well the draws are aimed depends on the state's mean occupations, which two short pilot runs count. The sampler uses them too: electrons
go to orbitals that the state occupies, where uniform moves would mostly try empty ones. Both corrections are exact whatever the pilot runs
gave. For a determinant of 10 electrons in 140 functions the noise is about twice the state's own variance.
For a good state of beryllium in 181 functions it is some 20 times that, and the default 131,072 samples give an error of 4 millihartree. Ask
for more samples with `--min-samples` on `score` where that matters.

The second measurement draws with other probabilities, from pilot runs of its own, and also moves electrons to near orbitals at random. A few
samples of every block are repeated by plain loops on the same draws. Tests compare the average over many draws with the sum over all
configurations, and a full score with a known energy.
Above about 900 functions two tables of integrals would pass 6 GB, and the verifier says so and stops. Determinants go on as before.

## Hydrogen above 128 orbitals

`mps-score` and `run_pair.py --mps` now take matrix product states for hydrogen in a Gaussian basis, of any size.
The energy is exact: the chain of orbitals is cut in the middle and the two-electron sum is contracted by parts
(`qrec_verify/mps_chem.py`), so there is no sampling error. A state may live in at most 128 orthonormal orbitals of its
own out of a larger basis: the file's dataset `orbitals`, or `--orbitals FILE.npz` for a sampled state. All other
orbitals are empty, so the energy is an upper bound for the whole basis. Nothing has to be switched on: the verifier
picks this route from the instance and the file, and says so when a file doesn't fit it. Determinants (`det:`) are scored
as before. [MPS_FORMAT.md](MPS_FORMAT.md) has the file format and `adapters/mps_block2.py` writes it from block2.

From 600 basis functions on, the integrals of a state's own orbitals are added up piece by piece in memory, where pyscf would write up to
250 GB to disk. Pairs of functions without any integral above 1e-13 are skipped. The largest rows, 50 atoms in cc-pV5Z with 2,750 functions,
take hours on a few cores, once for each set of orbitals: the work is saved every 5 minutes in `~/.cache/qrec-verify` (or `QREC_CACHE`), a
killed run continues there, and the second score of a pair reuses it. Set `OMP_NUM_THREADS` to the number of free cores,
since threads that wait for busy cores slow this step down many times.

When the second cut fits the memory and operation limits, the energies must agree within
`1e-9 * max(1, abs(E))`. A skipped cut produces a warning. The sampling check also warns if it
cannot run, including above 80 orbitals or when too many configurations are connected.
For research evidence each card needs a matching contraction at a distinct cut or a passing
molecular sampling check with at least 32 samples. When neither is available the exact energy
remains on the card as a screen. A second cut checks the contraction, while both cuts share
the same integrals. There is no variance on these rows.

## Variance of matrix product states

`mps-score` contracts `<H^2>` with the square of the Hamiltonian's operator. With D channels on a bond the square has D^2,
and O_a O_b and O_b O_a on separate sites are the same up to a sign. Such parallel channels are now merged
(`mps_blocks.compress_square`), which leaves about D^2 / 2 and keeps the tensors sparse. Only channels with equal entries
up to one factor are merged, so nothing is truncated. The merged operator is compared with the full one on a random
product state, and the full one is used if they differ.

For states with charges the size limits now judge the blocks that are contracted, not dense tensors of the same bond
dimension, and the memory limit is at most 80% of what the machine has free. `--variance auto` therefore reports a
variance for larger states than before. The card has the operator under `speedups`, and both costs. `--plain` uses the
full operator and the dense limits, as QMBL's verifier does. States without charges take the dense route as before.

## Research-stable 2.9.1

On a new pair with a deterministic, row-independent C spin state,
`--spin-host-dedup` (on by itself, after a check) evaluates each consecutive run of identical inputs
once per NetKet energy callback. All copies return to their original slots
before reduction. The first score records requested and evaluated rows in
`spin_host_work`. Both cards record the option. All sampling, repeated
amplitudes, dense checks and the second estimator use their usual paths.
See [square-196 checks and limitations](https://github.com/jjoshua2/verifier/tree/research-stable/experiments/spin_host).
A host whose output depends on batch size or row position fails the check.

## Research-stable 2.9.0

For a **new** research pair on a costly projected spin state, see the
[hybrid PT protocol and checks](https://github.com/jjoshua2/verifier/tree/research-stable/experiments/spin_production).
`--spin-guide FILE --spin-hybrid` retains a full ordinary exchange sweep at
physical temperature on the first score. Corrected determinant proposals
run across the ladder and four more times in each physical slot. The second sampler's production stays unchanged.
The swap schedule changes, so compare mixing and uncertainty on fresh runs.
This option requires a supported Heisenberg or J1–J2 determinant guide.
Guide alone leaves production unchanged. Dense replays in both guided
modes now use LU directly and skip unused inverse rebuilds.
Check the [full-width diagnostic](https://github.com/jjoshua2/verifier/blob/research-stable/experiments/spin_production/refreshed/README.md)
before planning a pair. Keep each run on its starting verifier revision.

## Phonons and bosons on a lattice

`score`, `pair`, `info`, `neel-check` and `probe` now take QMBL's `Holstein` (29 rows), `HubbardHolstein` (43) and
`BoseHubbard` (8) instances. QMBL's verifier has no such route yet, so a pair is research evidence only.

A state is log psi of occupation numbers, in plain integers:

| Instance | One row of numbers |
|---|---|
| Holstein with spinless fermions, `f<N>` | electrons on sites 0 .. L-1, then phonons on sites 0 .. L-1 |
| Holstein `e<N>`, Hubbard-Holstein | down electrons, then up electrons, then phonons, L numbers each |
| Bose-Hubbard | bosons on sites 0 .. L-1, site (x, y) of a square is x L + y |

Fermion signs follow the order of the row, as for Hubbard. An antiperiodic chain (`A`) has the opposite sign on the hop
between the last site and the first. All state formats work (`jax:`, `flax`, `python:`, `torch:`, `c:`, `julia:`).

**Nothing about a phonon cutoff has to be declared.** The verifier counts up to 127 bosons on a site and sets psi to zero above
that, in the sampler and in the local energy alike. The number it measures is the energy of the state cut that way, and that
is an upper bound for every state; a score is an estimate of it with an error bar. The card says `max_occupation`. What would break the bound is to sample below a cutoff and still count the amplitude
above it in the local energy. A test has a state that lands below the exact ground state in that way, and the
verifier's number for the same state stays above it. If your state has a cutoff of its own, return `-inf` above it.

- **Samplers.** The first moves electrons along bonds, exchanges neighbouring sites together with their phonons and changes one
  phonon at a time. The second moves electrons and phonons between any two sites, near ones more often, adds or removes
  several phonons at once, and turns a window of sites by one, which flips a charge order. Settings: 64 and 128 chains, 1,024 warm-up sweeps, 131,072 samples. Bosons: moves along bonds, and
  moves or exchanges between any two sites.
- **Matrix elements** come from two codes. A compiled operator gives every energy. Plain loops over the formulas recompute 32
  of them in the first block and 4 in every later one.
- **Floor.** An energy more than three error bars below a proven lower bound fails. The bound completes the square of each
  oscillator, and for bosons fills the lattice evenly. It is far from tight.
- **Known state** (`neel-check`): shifted oscillators around fixed electrons, or all bosons in the uniform orbital, on the
  instance itself.
- **Saved progress** works as for the other lattices.

Not covered: phonons on other lattices than a chain, and infinite systems.

### Matrix product states with phonons or bosons

`mps-score` and `run_pair.py --mps` take matrix product states for all three models, on every one of their instances. The file is that of
[MPS_FORMAT.md](MPS_FORMAT.md#phonons-and-bosons-research), with one tensor per site or with the electrons and the phonons of a site apart.
`adapters/mps_tenpy.py` writes it from TeNPy, `adapters/mps_numpy.py` from arrays.

- The energy is contracted exactly with an operator built from the same bonds and parameters as in the sampled route, by blocks of N_up and
  N_dn, or of the particle number.
- Every tensor has its own cutoff. The variance counts the step H makes over the cutoff, which an operator cut at the same level misses.
- At least 512 independent samples of the state are scored with the compiled operator of the sampled route, which has its own code for the matrix elements
  and its own order of the electrons. Without that check a card is a screen.
  Their spread can be smaller than the variance on the card. The samples never see configurations where the state is zero and H psi is not.
- Operators of wide sites count against `--max-gb` before they are made. If the square of the operator would not fit, the variance is
  left out and the card says so. The energy and the samples don't need it.
- A spread of the sampled energies below 1e-11 of the energy is rounding and counts as zero. It occurs for exact ground states.
- **What a pair shows.** Both seeds contract one file with one code, so the energies must agree. The two sets of samples are independent of
  each other. This is not a pair of two independent measurements of the energy, as the two samplers of the sampled route are.

## Atoms and molecules with all electrons

`score`, `pair` and `probe` now take QMBL's `Atom` (33 rows) and `Molecule` (253 rows) instances with basis `none` and all electrons,
from 2 to 116 electrons. QMBL's verifier has no such route yet, so a pair is research evidence only. Rows with a pseudopotential
or a basis set have sections of their own below.

A state takes x of shape (batch, 3 N), positions in bohr in the frame of the instance's geometry (an atom sits at the origin),
the N_up spin-up electrons first, and returns log psi or (sign, log|psi|), as for hydrogen in open space. The energy is the total
in hartree, with the nuclear repulsion.

- **Samplers.** The first moves all electrons, each by a tuned factor times a width that grows from 1 / (1 + Z)
  at a nucleus to 1 bohr far out, and corrects for the unequal widths. The second moves one electron at a time by a step whose width is drawn anew each time.
- **Kinetic energy.** Two independent calculations, as elsewhere. The finite-difference step shrinks near a nucleus and near another electron.
- **Hidden weight.** The compression check also pulls the nearest electron of each spin, and the nearest two at once, towards every
  nucleus down to 1e-8 of their distance, and the closest two of every combination of spins towards each other. Hydrogen without a basis has the same check.
- **Floor.** An energy more than three error bars below a proven lower bound fails. The bound puts independent electrons in the
  field of one nucleus with the whole charge. It is far from tight.
- **Known states.** One electron at any charge (exact at every point), two electrons in closed form, and pyscf's Hartree-Fock
  determinant of the instance itself in a 6-31G basis: `python op_verify.py neel-check --instance-file instance.json` (needs pyscf).
- **Samples.** 2^20 for up to 30 electrons, 2^18 above, the electron gas's rule. Above 30 electrons no correlated state has
  been measured with all electrons yet, so call such a result provisional until one has. A killed run continues by the same command. Set `--max-hours`
  for the whole run.

Not covered: frozen cores and elements beyond krypton.

## Pseudopotentials

QMBL's 146 `Atom` and `Molecule` rows with a pseudopotential are scored like the all-electron ones: ccECP, BFD and Stuttgart (without
its core-polarization term) with the tables that pyscf ships, as the rows ask for, and eCEPP with the authors' tables. A state is a function of the valence electrons only.
Nuclei without a potential in the row, usually hydrogen, keep all their electrons.

A pseudopotential acts differently on s, p and d waves. For each electron near a core the verifier turns the electron around the
nucleus and averages psi over the directions, 12 in the first measurement and 26 in the second, at a random angle that depends on the
configuration and the seed. One such average is a random estimate of the
exact one. Over all angles it has no error for any psi, so a pair's energy is an estimate of the state's true energy, with the usual
error bars and no bias from the angles. The two measurements use other angles and other sets of directions, and their agreement
tests this. The locality approximation of other codes is not used. It costs up to 12 or 26 more evaluations of psi per electron close to a core.

- **Checks.** Every score recomputes the potential on 4 samples with plain loops. The lower bound uses the potential itself, with levels from a
  fine grid and a margin of 0.2 percent. For one electron it is the exact energy up to that margin.
- **Known states** (`neel-check`): pyscf's Hartree-Fock determinant with the same potential.

- **eCEPP** (28 rows). The tables are those of J. R. Trail and R. J. Needs, J. Chem. Phys. 146, 204107 (2017), CC BY 4.0, as copied by the
  [QMCPACK pseudopotential library](https://github.com/QMCPACK/pseudopotentiallibrary). 14 rows add core polarization: every core
  gains `-alpha |F|^2 / 2` in the field F of all electrons and of the other nuclei, which couples the electrons in pairs. With one
  electron, lithium, the exact levels are -0.19785 with it and -0.19586 without, just below the listed -0.19783 and -0.19585.
  The electrons' field is cut off near the core as the paper says. The field of the other nuclei is not, which the paper leaves open;
  with the same cut-off LiH changes by less than 1e-6 hartree.

**Checked against numbers that need no sampling.** The listed energies are neural-network VMC, upper bounds of the row's Hamiltonian, so the exact
energy must be just below them. It is, for 15 of 16 rows with one or two valence electrons:

- One electron: the radial equation gives -0.196326 (BFD), -0.196853 (ccECP), -0.196037 (Stuttgart), -0.197850 and -0.195864 (eCEPP with and
  without core polarization) for Li, and -0.182144, -0.186206 and -0.182127 for Na. All are 1e-5 to 5e-5 below the listed values.
- Two electrons: partial waves in B-splines, extrapolated to about 1e-5, give -1.01019 (BFD), -1.01017 (ccECP), -1.01099 (Stuttgart) and -1.00771
  (eCEPP without core polarization) for Be, and -0.81981, -0.82349 and -0.82074 for Mg. The same program gives -2.90372 for helium.
- **Beryllium with core polarization does not fit: -1.01206 here, -1.01315 listed, 1.1 millihartree lower.** Without the part of the term
  that couples the two electrons the program gives -1.01317. The source of the listed value (arXiv 2403.08287, Eq. 11) also shows the one-electron part
  only.
  The verifier keeps the whole term, as the potential's authors describe it, and its energy is
  0.2 millihartree from the two measured ionisation energies of beryllium (NIST, together 1.01185 hartree). **For the 13 rows with core
  polarization and more than one electron, a listed energy and a score cannot be compared: they belong to two Hamiltonians.** The score card, the
  pair's `summary.json` and `info` say so, and `combine` gives no gap and no record mark there.

## Hydrogen solids

`score`, `pair`, `probe`, `info` and `neel-check` take QMBL's 11 `Solid` rows: 8 to 128 hydrogen atoms at fixed positions in a periodic
cube, without a basis set, at the Gamma point. QMBL's verifier has no such route yet, so a pair is research evidence only.

A state takes x of shape (batch, 3 N), positions in bohr in the frame of the instance's `cell` and `geometry`, the N_up spin-up
electrons first, and returns log psi or (sign, log|psi|), as for the electron gas. Moving an electron by a cell vector must leave psi as
it is. The energy is the total of the cell in hartree with the proton repulsion, and the shown one is per atom.

- **Coulomb energy.** Ewald sums of electrons and protons over all images with a conducting boundary, the electron gas's convention.
  Every score repeats it on 16 samples with plain sums over all charges and another splitting.
- **Samplers, warm-up and samples** are the electron gas's: 128 chains and 65,536 samples, all-electron moves first, one-electron moves second.
- **Hidden weight.** Crowded starts as for the electron gas, and the nearest electron of each spin, and the nearest two at once, are pulled towards every
  proton, down to 1e-8 of their distance. In a cell with
  more than eight protons each proton gets its share of the samples.
- **Floor.** An energy more than three error bars below a lower bound fails. The bound is a proof up to one
  number from a differential equation solver. It is 2 to 3 hartree per atom, far from tight.
- **Known state** (`neel-check`): a determinant of plane waves mixed by the protons, whose energy has a closed form on the
  instance itself.

Not covered: other elements, twists, basis sets, and saved progress.

## Spin chains, the open Hubbard chain and two clusters

These rows are scored like the other spin and Hubbard rows, sampled or as a matrix product state:

| Rows | Sites |
|---|---|
| `J1J2/chain_100_P_J2`, J2 0.1, 0.2, 0.3, 0.4 and 0.6 | position on the ring. J1 joins neighbours, J2 second neighbours |
| `Hubbard/chain_24_O_10_8` | position on the open chain. 10 electrons of each spin |
| `Heisenberg/kagome-2r3x2r3-4x4_576_P` | 4 x 4 copies of the 36-site cell with edges 2 (a1 + a2) and 2 (2 a2 - a1). In a cell, 12 kagome cells at u (1, 1) + v (-1, 2) + (0, 0), (0, 1) or (1, 0), each with its three sites in NetKet's order |
| `J1J2/triangular-XC6x24_144_PO_0.12` | row y, then position x along the open axis: y 24 + x at (x + (y mod 2) / 2, y sqrt 3 / 2) |

**One assumption.** QMBL's file gives the width, the length and the direction of the cylinder and not the shape of its open ends. This
verifier cuts every row after 24 sites, which leaves zigzag ends, the usual XC cylinder. Other ends would shift the energy. So every
score and pair of this row carries `provisional` with the reason, and nothing on it is compared with the listed energies. A pair can pass
and be verified there, which says that its two energies agree for the cylinder as built. It is never `claim_ready` or a record.

`op_verify.py neel-check` scores a known configuration of the spin rows at their full size, and `fermi-sea` gives the free electrons'
energy of the Hubbard row. The tests compare the bond counts of the kagome torus and the cylinder. No full pair has been run on them.

## Atoms and molecules in a Gaussian basis

The routes for hydrogen in a Gaussian basis (sampled states, `det:` files, matrix product states, a state's own orbitals) now take
QMBL's 30 `Atom` and `Molecule` rows in STO-3G, 6-311G, aug-cc-pCVQZ, aug-cc-pCV5Z and Roos-aug-DZ-ANO, with any N_up and N_dn. The file
formats are the hydrogen ones. Energies are totals in hartree. A frozen core or a pseudopotential in a basis is refused.

**What fits.** Subject to the Gaussian integral checks above, 10 of the 30 rows have at most 128 functions and take any state. The other 20 have 155 to 712. There the verifier scores
Hartree-Fock determinants (`det:`) in the whole basis, matrix product states or sampled states that come with their own orbitals, at
most 128, and any other sampled state over all functions as the next section says.

pyscf has no aug-cc-pCVnZ and names the Roos set differently, so these come from the Basis Set Exchange as files in `qrec_verify/basis/`
(sources and licence in its `NOTICE.md`).
Hydrogen has no core functions: its aug-cc-pCVnZ is aug-cc-pVnZ.

The Exchange has no aug-cc-pCV5Z for Li and Be. Those functions (Prascher and others, Theor. Chem. Acc. 128, 69 (2011)) come from Psi4's
copy. They give the listed Hartree-Fock energies, -7.432747 and -14.57301. pyscf's own Hartree-Fock misses them by up to 0.2 mhartree,
because it drops a nearly dependent combination of functions. The unscreened HF reference tests keep all the functions.
Both full orbital frames exceed the scoring norm limit, so a score requires an explicit well-conditioned frame.

**Samplers.** Half of the proposals move two electrons at once, and a sample is taken every 8 sweeps. In Hartree-Fock or natural orbitals the state
between two hops often has amplitude zero by symmetry, and with single hops 22 of 64 chains of a full-CI beryllium state never moved. The first
sampler takes any two empty orbitals, the second prefers orbitals close in the file's order. Hydrogen chains and sheets keep QMBL's sampler.

**What the listed energies show.** They are checked against pyscf where the basis is small:

- B, Be, C+, F, Ne in STO-3G and water in 6-311G: the listed Hartree-Fock energies are reproduced.
- C, N and O in STO-3G: the listed -37.08959, -53.5545 and -73.6618 are the energies of the low-spin state (0, 1 and 0 unpaired
  electrons). In the rows' own spin state Hartree-Fock gives -37.19839, -53.71901 and -73.80415.
- Water in Roos-aug-DZ-ANO: the listed -76.0672 is below Hartree-Fock in the 41 functions of that set, -76.06384. The triple-zeta set of
  the same family gives -76.06689, so the source probably used another set.

## Research-stable 2.8.0

### Harmonic quantum dots

The research fork now scores `QDot2D` states in a two-dimensional open harmonic trap.
[Claude's scorer](https://github.com/jjoshua2/verifier/pull/1) supplies the Hamiltonian,
the reference determinants, the two kinetic calculations and the tests against
known energies. The pinned upstream scorer does not include this route.

Use the exact `omega` in the JSON. A rounded filename is only an identifier.
Positions have shape `(batch, 2*N)` in effective bohr with all spin-up electrons
first. Each row starts at the first electron’s x coordinate. Export a JAX or
Flax wavefunction. A host-only evaluator has no derivatives. Inspect `info` and
run `probe` before scoring. The latter checks only a small set of inputs.
The `neel-check` command scores the lowest oscillator determinant against
its independently integrated energy. Its high-energy tails can be substantial.

```sh
python op_verify.py info --instance-file "$INSTANCE"
python op_verify.py probe --instance-file "$INSTANCE" --state jax:state.py:build --params params.npz --seed 4101
python run_pair.py --instance-file "$INSTANCE" --state jax:state.py:build --params params.npz --dir new-dot-pair
```

The energy and uncertainty are **totals in effective hartree** even in the
`energy_per_site` and `sigma_per_site` fields. The divisor is one. A pair uses
1,048,576 samples per score through N=30 and 262,144 above. Warm-up uses
max(4,000, 100N) all-electron moves or max(4,000, 1,000N) single-electron
moves. Each retained sample is separated by max(50, 8N) moves.
The planner checks these settings, both move families and all nine physics
checks. Watch the tails and the uncertainty warnings. The radial calculation
is a numerical plausibility check. It cannot certify a lower bound.

The collector checks time during burn, sampling and energy batches. An
interrupted run has no usable score. In-flight work can exceed the cap.
Save time for the closing checks. Gate positions are selected in advance
and the recorded kinetic energies at those positions are checked against
the independent evaluation, in units scaled by the trap frequency.

## Research-stable 2.7.2

### HEG time and memory

The sampling clock now checks time during burn, between groups of moves and between
energy batches. A CPU window holds up to `--heg-workers` chunks, an accelerator
window up to eight. A running window can exceed the limit. Compilation and final
physics checks still need separate time. Budget for both. A timeout, nonfinite
energy component, invalid sampled value or failed repeat check returns an
incomplete, unqualified card without an estimate. The CLI exits 3.
`n_samples` counts complete checked blocks. `partial_energy_rows` reports work in
the interrupted block and `failed_stage` locates the stop. Preserve these fields.

Positions for the compression gate now go straight into the final buffer.
At 128 chains, 32 steps per block and 65536 samples, the old path saved 64
positions per chain and copied 32 into a second array. The new buffer holds
32. This reduces the peak storage of these two arrays by two thirds. Wavefunction,
compiler and sampler memory are separate. Every gate still receives the same rows.

### HEG evaluator checks

For accelerated code, save `x`, `logpsi` and `kinetic` in a fixture. Include
`eloc` for the total including the Ewald potential and `t_grad` for
`0.5 * sum(abs(grad log psi)**2)` when available. All energies are cell totals
in hartree. Use the same ordered configurations for every field. Check ordinary
samples and stress cases separately.

```sh
python op_verify.py compare-evaluators --instance-file "$INSTANCE" \
  --state jax:state.py:build --params params.npz --configs candidate.npz \
  --chunk-size 4 --out replay.json
```

Default kinetic replay uses reverse-over-reverse differentiation. The signed
mean (candidate minus reference), RMS and maximum errors complement each other.
For a failed comparison see `failed_count`, the first 32 `failed_indices`
and `worst_failure` (largest excess above the row-specific tolerance).
Kinetic and potential mistakes can cancel in a total. Require separate checks.

For an additional derivative-independent screen, repeat the command with
`--heg-fd-screen` and a separate output path. It evaluates the wavefunction
at ±4h and ±8h for each coordinate, h = 1e−4 times the mean spacing. It combines
second derivatives as (4 D(4h) − D(8h)) / 3, where D is the centered difference,
and uses the matching fourth-order gradient. It retains the complex phase.
Only fixture replay uses this stencil. Finite differences can disagree near
nodes, contacts or sharp features. Investigate disagreements with the default
replay on identical rows. Keep the declared tolerances. Neither route
certifies a sampler or a run. Production still uses its original independent
kinetic methods, budgets and thresholds. No accelerated scoring kernel is
enabled by this release.

## Research-stable 2.7.1

For exactly constant MPS cross-check samples, take the repeated value and zero
spread directly. Summing a repeated float can create a spurious nonzero standard
error and reject a product state. The exact-energy comparison and sampling gates
still apply. Any variation uses the usual sample statistics.

## Research-stable 2.7.0

This release combines the Impurity MPS checks with the opt-in spin tools.
The ordinary protocols remain the defaults. Start a new pair for this
revision. Keep earlier pairs and replays on their original commits.
Hubbard and HEG gain no new accelerator or restart mode from these options.

### Impurity MPS

Research cards identify this route with
`research.impurity_mps = endpoint-v1`, a source digest, the Hamiltonian parameter
file hash, and the checkpoint hash. It is separate from official QMBL scoring.
For reproducibility, use the full verifier checkout with its `instances` folder,
install `requirements.txt` and `requirements-mps.txt`, and run from the checkout.

```bash
export JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run_pair.py --instance-file instances/Impurity/TB-DMFT-SOC_19.json \
  --mps /path/to/state.h5 --dir results/soc19 --no-mps-variance
```

Use a new directory for every pair. Omitting the last flag restores automatic
second-moment evaluation. The flag skips only the optional variance on both
measurements. Neither mode skips the energy, charge or local-energy checks.
Inspect `summary.json` and both cards. Each full research card needs at least
512 independent Born draws with the recorded seed and a passing NetKet check.
The seeds differ but the sampling implementation is the same. The energy itself
is the deterministic expectation of the input state. A skipped cross-check is
a screen even when an individual contraction qualifies with a warning.

The implementation follows the [proposed impurity route](https://github.com/quantum-many-body-leaderboard/verifier/pull/3)
and the [independent replay](https://github.com/jjoshua2/open-problems/tree/b9d512c0609d6ec67a02963678b567167e1f7436/research/impurity-soc-oracle).
It keeps the stable imaginary-mean and exact-reference tests. In the star geometry
the coefficient of a bath hop sits at the bath endpoint. Shared impurity endpoints
need at most four odd channels per orbital. The three-orbital model needs at
most twelve more even channels and two boundary channels. This width bound
does not cover bath-bath hopping. Solver-specific layouts and real-subspace
approximations are outside the verifier.

```bash
python -m pytest -q tests/test_impurity_oracle.py tests/test_impurity_evidence.py tests/test_research.py tests/test_pair.py
for name in TB-DMFT_9 TB-DMFT-SOC_9 TB-DMFT_19 TB-DMFT-SOC_19
do
  python tests/check_impurity_connections.py "$name"
done
```

### Spin uncertainty and trace

A spin pair makes a passive check of variance concentration and tail
sensitivity to chain membership (`--spin-diagnostics`, on by itself). Add `--spin-trace`
to a score or pair to also retain the real per-site energy series and two
spin configurations per block. The trace can be audited offline. The new
advisories leave the energy, uncertainty, sampling and gates unchanged.
See [thresholds, trace format and limitations](SPIN_DIAGNOSTICS.md#tail-stability-and-replay).
The optional determinant guide now also supports 196 sites.

### Guided spin burn

For an expensive projected-pair wavefunction, try [determinant-guided
burn](experiments/lanczos_burn/README.md) with `--spin-guide weights.npz`.
The guide supports 8, 16, 64, 96, 108 and 196 sites, including the 3×3×3 pyrochlore.
The full state corrects the guide on every sweep. By default production uses the
normal exchange samplers. This opt-in research protocol changes warm-up
and records the guide hash and actual proposal counts on each card.
Keep guided results distinct from ordinary and official measurements.

### Spin diagnostics and compact estimator

Read [Spin diagnostics](SPIN_DIAGNOSTICS.md) before using `--early-abort`.
The passive check of a research pair runs by itself. See the [failure replays and controls](experiments/spin_watch/README.md).

The compact estimator (`--spin-compact`) is on by itself since it leaves the numbers as they are.
It skips exact zero-weight copies of the current configuration when computing
the second sampler's local energy. Both samplers retain all draws. Every block
gets a dense reference check on the compact energies and on the Hermitian
control. See [CPU timings, limits and exact commands](experiments/compact_spin/README.md).
The first estimator, burn and chain counts are unchanged.

## Research-stable 2.6.2

For slow CPU measurements of exported HEG states, try `--chunk-size 4` on a fresh run.
The number of workers is now chosen from the cores and the free memory
(see Local-energy workers above). `--heg-workers N` on `pair` and `score` fixes it.
Multiple workers need the CPU backend. Keep BLAS threads at one and
benchmark on your hardware. The benefit depends on the state, chunk size,
available cores and how much of the run is spent on local energies.

The option parallelizes independent chunks of the existing local-energy
calculation. Each worker uses the same JAX executable. Results are collected
in order, including the final short chunk. The chain updates, PRNG sequence,
burn-in, derivative methods, sample budget and all diagnostics are unchanged.
Memory for concurrent energy evaluations can grow with the product of worker
count and chunk size. A wall-clock cap still applies. The requested count
is saved in the pair plan, scorecard and research provenance. The two counts
in a pair must match. Keep `--upstream` runs on the original interface.

## Research-stable 2.6.1

The optional `--heg-residuals` report now includes `heg_diagnostics.bands` for
square and simple cubic cells with 3–256 electrons. It streams the measured
positions and local energies once, without asking for more wavefunction or
kinetic evaluations. It stores sums per chain. Without the flag the feature
calculations are skipped. As with any timed run, allow for analysis time
near a wall-clock limit. The budget, proposals and all physics checks stay
the same. Keep paired measurements at one pin.

Each column reports twice the covariance with the local energy, in µHa/e
per training standard deviation of log amplitude. Compare sign and magnitude
between the first half of the chains and the remaining chains. The standard
errors use whole chains with the fitted scale held fixed. These correlated
columns have no multiple-testing correction. A negative slope favors increasing
the coefficient locally. Neither the slope nor a small error bar measures
the energy gain of a proposed state.

* The radial columns average density powers over all grid orientations with
  weight max(0, 1 − 2 abs(|h| − h₀)). Here h is an integer vector, h₀ is
  the number following `h` and one unit is `h_unit_inverse_bohr`. The
  square grid covers 6 < |h| < 13 and the cubic grid covers 13 < |h|² < 36.
  For mixed spins `same` is (|ρ↑|² + |ρ↓|²)/N including the constant self
  term. `opposite` is 2 Re(ρ↑ ρ↓*)/N. Their sum is the charge power and
  their difference is the spin power. Polarized cells use charge alone.
* In 2D the two new triangle searches have determinants N−2 and N+2.
  In 3D the cubic charge triples have squared lengths (4,6,6) and (8,8,8).
  They use the distinct-electron subtraction described below. The original
  `residuals` models keep their existing columns and split on the retained
  sample. The new `bands` summary uses the full measured trajectory.

Check two independently started move families. Freeze the correction, test it on
fresh samples and run the complete pair. The [finite-cell study](https://github.com/jjoshua2/open-problems/tree/research-heg-residuals-25/research/heg-residuals-25/followup)
has examples of deletion tests and comparisons in both sampling directions.

## Research-stable 2.6

Use `--spin-batch 32` on `score` or `run_pair.py` to bound the number of configurations
in each JAX or Flax spin proposal evaluation. This is optional. Without it the original
path runs unchanged. It is separate from `--chunk-size`, which controls local-energy
work. A small local-energy batch alone can leave the first spin sampler evaluating
all 256 chains × 16 replicas at once.

This option splits the wavefunction calls inside the existing NetKet computation.
All configurations stay in order. A partial final group is evaluated at its true size.
The proposal rules, seeds, replica swaps, burn-in, chain counts and sample budgets
are unchanged. The second estimator also uses the smaller of its normal chunk and
the spin batch. The independent local-energy check asks for at most that many rows
per call too. The option cannot guarantee a process memory limit.

Each measured block includes an extra check of the sampler's actual log probabilities
at the final configurations. For tempering we select the physical replica separately
on each chain. We compare log magnitudes and wrapped phases from the retained batch
with individual evaluations, and log magnitudes from the sampler with the same
reference. The check uses 32 chains in the first block and four thereafter, or all
available chains if fewer. Its random selections use a separate generator. A difference
above 1e−8, a non-finite value or a missing check invalidates the result. See
`kernel_checks[].spin_batch` and `research.spin_batch`. Both measurements must use
the same setting. Batch-sensitive arithmetic can change trajectories near a node.
Keep those runs separate and report the selected batch.

### Check the memory cost before a long run

In the full verifier checkout, `tests/bench_spin_batch.py` accepts a directory containing
`instance.json`, `state.py` with a JAX `build` entry point, and `params.npz`. Use a fresh
process, one device and FP64. For example, with the index in `$INDEX` and the matching
full verifier checkout as the current directory, run

```bash
D="$(python "$INDEX/library/recheck.py" 344 --prepare)"
python tests/bench_spin_batch.py "$D" --batch 32 --seed 82420344 --sweep
```

This compiles the large wavefunction call for comparison and executes only the bounded
one on a batch of that size. The two temporary byte counts come from XLA's memory
analysis. They exclude the rest of the sampler, the compiler and other processes.
The tool also checks 32 positions individually. With `--sweep` it runs one full
tempering sweep, including every replica, and checks every physical chain. The time
includes compilation. The test produces no energy. Passing it cannot establish
equilibration or predict the cost of later estimator batches.

## Research-stable 2.5

HEG scorecards include `heg_diagnostics`. These are research advisories.
The sampler, precision, budgets, energy, uncertainty, pass criteria and
independent kinetic check are unchanged. Hydrogen and lattice models do
not use the new diagnostics.

### Read the kinetic diagnostics

`kinetic.comparisons` reports RMS, real mean, 95th percentile of absolute
error and peak absolute error in microhartree per electron. It uses the
same up to 256 configurations as the existing gate. Read the three rows together.

* `recorded_vs_fresh` compares the kinetic energy actually scored to the same
  method evaluated again. Check batching and reproducibility if this is large.
* `fresh_vs_independent` compares the two freshly evaluated methods.
* `recorded_vs_independent` compares the original measurement to the other method.

`strata` splits these errors at median closest-pair distance in bohr and at
median log amplitude. Ties stay together. Short distances can expose cusp
problems. Small amplitude can have several causes, including proximity to a
node. A difference between groups is a lead to inspect.

The absolute RMS alert levels are 0.05 µHa/e for same-method replay and
0.25 µHa/e otherwise. Peak errors over four times the corresponding level
also trigger inspection. These are heuristic triage settings. They may be
noisy for high-energy cells. No extra state calls occur on a clean check.
On alert, up to eight of the worst configurations get central differences
of the complex wavefunction at twice the usual step. This checks step
sensitivity and shares finite-difference errors with the ordinary path.
The subset is deliberately selected and cannot correct or certify the mean.
A failure to compute a diagnostic is reported as `unavailable`.

### Optional physics screen

Add `--heg-residuals` to a research `score` or `pair` command. Both scorecards
in a pair get separate reports. This uses the retained compression positions
and their real local energies, up to 32 draws per chain. It adds no state
evaluations. The first half of the chains fits a linear model. The remaining
whole chains test it against predicting the training mean. Negative
`heldout_r2` means worse prediction. The models successively use the
first four charge shells, spin shells for mixed spins, and closest-pair
distance in units of rs. The extended model uses 20 shells in 2D or 13 in 3D.
`shell_k2` lists the squared wavevectors in inverse bohr squared in shell order.
The shell observable is the star average of |rho(k)|²/N with electron weights
1 for charge and ±1 for spin.

For square cells the final model adds three-density correlations. For each
of N−1, N and N+1 primitive cells in the box, it looks for a near-equilateral
closed triple on the reciprocal grid. Its label gives the absolute integer
determinant followed by three squared integer lengths. It averages the real
density product over orientations, removes repeated particle indices and
divides by N^(3/2). This finite-cell probe by itself cannot identify a phase.

`gradients` reports twice the covariance of each standardized feature with
the local energy on each split. A positive value favors decreasing its
log-amplitude coefficient at first order. The descriptive standard errors
are computed across chains. Check convergence and tails before interpretation.
Many directions are examined and some are correlated. Refit a smooth state
on discovery data, freeze coefficients, then test it on fresh chains. R²
does not measure an energy gain. Only a complete new pair can qualify a
candidate for a research result. Only QMBL reports official measurements.

## Research-stable 2.4

The HEG scorer keeps the same FP64 energies, Metropolis proposals, burn-in rules,
sample counts and tolerances. It now cross-checks the **actual recorded kinetic
energies** at the same positions used for the independent Laplacian test.
The scorecard reports `recorded_max_diff` and `recorded_mean_gap` inside
`kinetic_paths`. A failure there can indicate a state whose derivatives depend
on its batch. Check the state on the original and reshuffled batches before
using its energy. The original comparison of two fresh evaluations still runs.

The scorer reuses the primary compiled function within one exported HEG run.
Neither the measured energies nor the independent evaluator are cached across
runs. The arithmetic for the derivatives and the Ewald sum stays unchanged.
Both fresh kinetic evaluations retain their full output signatures.
The sampler transfers bounded groups of results, stores only the positions
needed for later checks and constructs one compression map at a time.
The shared continuum code also covers hydrogen.

### Reproduce the CPU comparisons

Use the same Python environment, CPU affinity and JAX configuration for both
checkouts. Run each case in a fresh process. The baseline for 2.4 is
`4aeb6566713637aa94bbdd84e79a1c10ddc7d096`. From this checkout run

```bash
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for tree in "$BASELINE" "$PWD"; do
    python tests/bench_heg.py "$tree" memory
    python tests/bench_heg.py "$tree" slater --full
    python tests/bench_heg.py "$tree" slater --full --second
    python tests/bench_heg.py "$tree" export
    python tests/bench_heg.py "$tree" export --second
done
```

Set `BASELINE` to the other checkout's absolute path first. Compare the hashes
of all shared arrays and the scorecard decisions. Times and peak RSS depend on
hardware and load. The 216-electron memory test isolates the compression check
with a synthetic log amplitude. The two 3D export runs use short diagnostic
budgets and can legitimately fail convergence.

For the 21-electron fixed-input test, use `checkpoint --entry DIR` in place of
`memory` with the local `research/heg2d-refit-21p40-muse` directory from
`jjoshua2/open-problems` at `054dba7cad4332cb6e9668a8f1366adbdc4c3e68`.
This runs both kinetic methods on 64 positions with a batch size of four.
None of these benchmarks establish a leaderboard result.

## Research-stable 2.3

### Before paying for a measurement

For a new architecture, changed checkpoint format or suspected implementation bug, try
a fixed-input diagnostic. The optional command takes the same state or MPS specification
as a measurement.

```bash
python op_verify.py probe --instance-file "$INSTANCE" --state jax:state.py:build \
  --params params.npz --seed 123 --out probe.json
python op_verify.py probe --instance-file "$INSTANCE" --mps state.h5 --out layout.json
```

The probe has no energy estimate. It writes `diagnostic_only: true` and `qualified: false`
even on success. Inspect the named checks and scope. Use fresh measurement seeds.
The probe uses the existing isolated state loader for executable models. Python startup,
compilation and loading can still be slow. Skip this extra process when measuring a known
implementation if the check would duplicate existing testing.

| Route | What the probe does | What still needs a measurement |
| --- | --- | --- |
| Electron gas | Eight uniform inputs, reversed batch, same-spin swaps and boundary phases | Kinetic energy, continuity, compression, warm-up and mode coverage |
| Continuous hydrogen | Eight starts near the nuclei, repeated amplitudes, exchange and far-field decay | Derivatives, energy, rare events and mixing |
| Spins, Hubbard, t-J and impurities | Up to eight supported inputs from the instance sector, repeated amplitudes, finite generic local energies or a comparison to a supplied kernel | Full blocks and energy statistics under both samplers |
| Gaussian hydrogen | Basis and overlap checks. For determinant files, check orbital shape, finiteness and rank without constructing the two-electron integrals. For other supported states, check repeated amplitudes | Full integrals, kernel and sampling |
| MPS | HDF5 layout, site count, basis, operator construction and dense cost estimate | Actual symmetry blocks, sector, contraction and independent sampling |

Legitimate nodes are allowed. An entirely nodal test batch is inconclusive. A failed probe
is a reason to investigate, never an energy verdict. For fast implementations always use
`compare-evaluators` on representative configurations and include local or kinetic energies.
A successful probe cannot establish that the sampler visits the right configurations.

### What changes during verification

- A constant sampled energy keeps its zero reported uncertainty. The verifier still checks
  chain count, mobility, mode coverage and the split R-hat of varying log amplitudes. A
  state with only one supported configuration can fail the mobility check. Use a direct
  calculation when possible. Constant observed energy alone cannot establish exactness.
- A constant series also reports zero uncertainty during progress updates. Lattice
  measurements stop at the first failed consistency check, nonfinite sampled value or
  time cap during warm-up. An early failure gives `incomplete: true`, actual work counts,
  the stop reason and JSON null energy and uncertainty. Check `qualified` before reading
  estimates. A live time cap is checked between chunks or blocks.
- Invalid swap, twist and repeat errors propagate to a failed check. The lattice reference
  comparison requires finite, shape-matched vectors. For a fluctuating energy, the card's
  `values` identify the zero-based `largest_draw_chain` and `largest_draw_step`, its total
  local energy and its share of the centered sum of squares. No draws are removed.
- The runner checks each score against the plan immediately. An unqualified or malformed
  first score leaves the plan, logs, available card and failed summary with `second_skipped`.
  A warning or an unfavorable energy alone never cancels the second run. A failed second
  card also leaves a failed summary. The separate upstream runner uses the same stop on
  unusable output. The upstream scoring code and combining rules remain unchanged.
- Research combinations check units, gate evidence, per-block checks, repeat evidence,
  continuum moves and the HEG adaptive burn requirement. Pair summaries list seeds at
  the HEG cap and skipped kernel checks. For an MPS inspect `sampling_cross_check_draws`.
  Zero means the cross-check did not run. Read the sampling warning on the card.
- There are no changes to the sample budgets, burn-in schedule or energy estimators.
  Complete existing runs at their starting revision. Never mix versions of cards.

To run the new tests, use the full checkout.

```bash
python -m pytest -q tests/test_probe.py tests/test_pair.py tests/test_research.py tests/test_stats.py
python tests/check_pair_matrix.py open-problems.json "$INDEX/data/progress.csv"
```

The matrix uses synthetic cards for the team's entered problem IDs. Each problem exercises
the sampled route, regardless of how the actual entry was measured. These are tests of
the combiner. They cannot determine whether a historical measurement was accurate.

To compare a local copy of the QMBL catalog
with the geometry, basis and fixture checks, run `python tests/check_catalog.py open-problems.json`.
A discrepancy produces exit code 1. This checks setup only. The 50-site Hubbard square
remains ambiguous under [issue 9](https://github.com/quantum-many-body-leaderboard/verifier/issues/9).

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
are for predeclared experiments or reproduction. The directory must be new, except to
[continue a lattice pair that was killed](#a-stopped-lattice-run-continues-by-itself). Keep the plan,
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

GitHub runs every test file on each pull request and on each push to `research-stable` (`.github/workflows/tests.yml`), split into groups
that run side by side. Some files hold checks that run only when they are started as scripts, covered by `scripts` and the three `adapter-*` jobs. Each adapter job also checks the Flax reference. A branch named `ci/...` runs them without a pull request. `python tests/ci.py GROUP` is the same on your own machine.
The adapter CLI checks compare 16,384 or more draws to full summation. The JAX job requires a qualified spin result with the normal warm-up.
The other jobs compare 256-sweep spin screens against Flax, including any failed gates.
The H10 comparison against Hartree–Fock uses 32 test sweeps and 8,192 draws. Its qualification and four-sigma checks still apply.
The large impurity test runs alone after the parallel scripts. Only Julia is optional among the requested CI adapters.
Test files outside `tests/`, such as those of an experiment, run in `rest`. The TeNPy checks of `tests/test_mps.py` run in `scripts`.
The full pairs behind `QMBL_FULL_PAIR=1` and `QMBL_LOWER_FULL=1` stay out and show as skipped.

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
