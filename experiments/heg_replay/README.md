# Single-electron replay on the 184-electron fcc fixture

This CPU experiment is scoped to a trusted frozen 161+23 electron state at rs 80. It neither loads general entries nor implements a scoring option. The archive already has an incremental Metropolis path. The experiment adds matched acceptance replay, determinant parity, independent signed displacements from a shared immutable center and an Ewald accuracy check.

Use the research environment on x86-64 with AVX-512, GCC, OpenMP and a Linux NumPy wheel with bundled ILP64 OpenBLAS. Run from this checkout. Set OP to a local clone of jjoshua2/open-problems with [the frozen commit](https://github.com/jjoshua2/open-problems/tree/37437346e2616960fd8d894b0201b7665a86f4bd/research/heg3d-fcc/claude-q15) fetched. Use an empty working directory for outputs. This extracts and executes trusted reference code.

```sh
set -eu
sha=37437346e2616960fd8d894b0201b7665a86f4bd
dir=research/heg3d-fcc/claude-q15
d=$(mktemp -d)
for f in sjb.cpp heg.py export.py picks.json pkg/state.py params/h184b_80.npz cmp/184b_80.npz timing/own_184b_80.json timing/shared_184b_80.json
do
  mkdir -p "$d/$(dirname "$f")"
  git -C "$OP" show "$sha:$dir/$f" > "$d/$f"
done
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu
e="$PWD/experiments/heg_replay"
cd "$d"
unset ARCHIVE_MATH
python "$e/bench.py" "$d" > finite.json
OMP_NUM_THREADS=1 python "$e/components.py" "$d" > components.json
export ARCHIVE_MATH=1
for name in bench steps sweep reference transfer
do
  python "$e/$name.py" "$d" > "$name.json"
done
OMP_NUM_THREADS=8 python "$e/sweep.py" "$d" > eight.json
```

- `bench.py` checks input hashes and adds sign tracking to the archived LU in a temporary build. It includes pivot swaps and negative diagonals in both spin sectors. `ARCHIVE_MATH=1` uses the archived fast-math flags. The other build also requests `-fno-finite-math-only`. Neither provides a guarantee about arbitrary nonfinite inputs. Keep the scorer's nonfinite checks.
- Full and cached paths use the same proposals, wrapped coordinates, uniforms and refresh after 100 accepts. Check every decision and proposed sign, both spin sectors, fresh current and proposed log magnitudes, final positions and acceptance counts. The 128 chains start at 16 tiled configurations. They are timing fixtures. No statistical inference is made from them.
- For each displacement keep the center fixed. Recompute all changed backflow orbitals and refactor both determinants. A plain rank-one inverse update is invalid for this state. Accumulate sign times exp(Δlog) minus one using expm1 and a wide accumulator. The zero-displacement variant uses the same incremental operation to compute a per-electron center. Two artificial near contacts exercise sign changes and never enter the timings.
- `components.py` isolates the first 16 ordinary configurations, compares packaged gradients, recomputes verifier Ewald energies and subtracts those from archived reverse-mode energies. Only the Ewald splitting parameter varies. The two older timing JSONs supply the matched totals. `steps.py` includes four more crowded configurations. It reports a step sweep and the fourth-order combination [4T(h) − T(2h)]/3 indexed by the larger step. `transfer.py` freezes the 2h and 4h combination and checks other perturbed and compressed geometries. These are dependent diagnostics.
- `sweep.py` measures a complete 184-move interval for 128 chains plus one energy per chain, with splitting parameter 5.25. The gradient and potential function never calls the analytic Laplacian. `reference.py` uses the current JAX move operations and the ordinary independent second energy on the same machine. It compares the median transition time of three single JAX calls with three amortized 184-step cached intervals. Energy timing uses 16 identical warm inputs, chunk one and four workers for JAX. Random streams across languages differ. Use the within-C++ replay for exact trajectory comparisons.
- Report costs separately. The 771,358-transition model assumes minimum burn and 65,536 energies. It omits compilation, adaptation overhead, gate tests, persistence and any additional burn. A matched replay cannot qualify a verification or relax a tolerance.

## Paired PR 14 CPU benchmark

On an AVX-512 system with glibc libmvec, use the extracted fcc folder d from above.
Set BASE to a separate trusted checkout of the verifier at
`000addfeac7da9a668db3205ef08de0a3c0e1bcb`. Run from the candidate verifier root.

```sh
export PYTHONPATH="$PWD" OMP_WAIT_POLICY=passive OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
python experiments/heg_replay/draft_bench.py "$d" "$BASE" > draft.json
python experiments/heg_replay/adaptive_bench.py "$d" > adaptive.json
```

The comparison loads trusted C++ and Python from both checkouts in one process.
It tests 20 signed amplitudes and kinetic energies, including four compressed
positions, and 16 ordinary total energies. Variant 0 is the base and 1 the candidate.
For each move type, first compare 64 individual proposals on each of 128 chains
from tiled starts with a rebuild between proposals. Separately time 50 and 184
consecutive moves with the normal batched call boundaries and the same JAX keys.
Compare final positions exactly, acceptance counts per chain and local energies.
Each `move_s` covers random draws and the move across all chains. Each `energy_s` is
per configuration. The second program measures 16 consecutive step adaptations
starting from uniform positions. It drops the first window from the timing mean.
Neither program runs to equilibrium, evaluates the closing gates, or qualifies a card.

## Selected single-electron proposals

The draft's CPU kernel can draw just the selected electron's displacement
using the original flattened JAX indices. The first use of each window shape
checks each returned batch against dense JAX and stops on any byte difference.
It requires the pinned x64 CPU JAX and jaxlib 0.8.3, partitionable Threefry
and at least 32 electrons. Other layouts and the all-electron sampler keep
the full draws. This changes no step sizes, keys, samples or energy checks.

From the verifier root, using the frozen archive extracted above, run

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python experiments/heg_replay/proposal_bench.py "$d" > proposals.json
```

Pass the directory containing `cmp` and `params` as the archive argument.
Three paired repetitions use keys 4101–4103, each with 128 chains and 50 or
184 steps. The dense and selected arms must agree on every proposal, final
position, acceptance count, sign and log amplitude, plus the energy components
at the end of the 184-step windows. The script also times the unchanged
all-electron sampler. Warm timings exclude compilation and initial comparisons.
Report draw time separately from kernel and total time. Seconds saved producing
draws do not establish an end-to-end speedup on a shared host.

## Block timings and full-rebuild comparison

Use the same extracted directory d and script directory e as above, in the same
environment. These experiments do not modify the source archive.

```sh
export ARCHIVE_MATH=1 OMP_WAIT_POLICY=passive
OMP_NUM_THREADS=4 python "$e/panels.py" "$d" > panels.json
OMP_NUM_THREADS=8 python "$e/audit_panels.py" "$d" > decisions.json
OMP_NUM_THREADS=8 python "$e/workload.py" "$d" 32 > block.json
OMP_NUM_THREADS=1 python "$e/closing.py" "$d" > closing.json
```

- `panels.py` runs the old and new trailing matrix update in one process. The columns are variant (0 original, 1 blocked), moves and stencil wall seconds, then their process CPU seconds. Each round includes 32 chains × 184 moves and 20 × 1,104 displacements.
- `audit_panels.py` compares the blocked update and a further vectorized pivot search (2) with the original rebuild at **every** proposal. It also tests contact signs. The last table times 184 moves on 128 chains. Columns are variant, wall and CPU seconds per move.
- `workload.py` uses variant 1 only. It times sixteen 50-move windows at fixed step and 32 consecutive retained slices (one block) from tiled archived positions. Every position gets an independent signed stencil and the log gradient and potential. The analytic Laplacian checks that work outside the timed path. The two projections give hours for minimum burn, production moves, energies and their sum. They omit JAX random draws, gates, compilation and I/O.
- `closing.py` times both packaged calculations in process on three archived rows, one at a time. It bills the last two timings to a 256-row scenario, excluding the first compilation. This is a small cost probe. It does not run the gate, the exported-state isolation layer, or the other required checks.

For a second scenario use `OMP_NUM_THREADS=1 python "$e/closing.py" "$d" --parallel`.
This warms each operation on row 15 and tests two ordered groups of four singleton calls
on rows 0–7 through the existing CPU worker helper. The standard closing gate runs serially. The accelerated option can use
ordered workers for the packaged checks. See [the worker probe](closing-workers.md).
