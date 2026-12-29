# Held-out variance tests

These scripts run separately from the scorer. They never change a card or authorize fewer samples. Use the research environment, an empty output directory and trusted local fixtures only. Run from the verifier root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -m pytest -q experiments/controls
for case in 0 1 2
do
  python experiments/controls/dots.py "$case" > "dot-$case.json"
done
python experiments/controls/gas.py > gas.json
```

For fixed parameters, sampling density p proportional to |ψ|² and vector field F, use

    C = div F + 2 F · grad log|ψ|

because the integral of p C is the boundary flux of p F. That flux vanishes for these bound states or cancels across opposite faces of a periodic cell. The node carries zero density. Repeat the boundary and integrability argument before using other states. A small sample mean alone cannot establish the identity.

Fit coefficients b on an independent pilot by ridge regression on standardized centered columns with penalty 1e-5. Freeze b. Evaluate E + C b using the **uncentered** controls. The paired shift is the chain mean of C b. Compare means over independent chains, keeping within-chain autocorrelation. A common adaptive warm-up step is a potential dependence between chains. Retain the original scorer's diagnostics and repeat with separate seeds. For the exact independent determinant draws each row is its own chain.

- `dots.py` calls the 2.8.0 research quantum-dot evaluator on known functions in-process. It uses the ordinary reverse and finite-difference methods. A temporary wrapper observes positions and unmodified local energies. Run one evaluator per process. The extra pass differentiates the log magnitude. Fields include dilation, center-of-mass motion, four radial widths and four same/opposite-spin pair widths. Both pilots and holdouts are reduced-budget tests. The two-electron integral is for the specified imperfect trial, not the ground energy.
- `gas.py` uses a 14-electron simple cubic Hartree–Fock determinant at rs 40. Plane waves are orthonormal under uniform measure. Sequentially accept a candidate position with probability equal to the squared projected row norm divided by the number of occupied orbitals of that spin. Orthogonal projection removes the previously drawn span. The integrated acceptance depends only on the current rank, so the joint density is proportional to the squared determinant by Gram–Schmidt. The two spins are drawn independently. Use the constant kinetic energy and verifier Ewald potential and compare with the separate reciprocal-space exchange formula. This tests the estimator on a calibration state without Markov-chain equilibration. It cannot establish efficiency on trained backflow states.
- The gas fields on each pair are equal and opposite. They multiply the minimum-image vector by t^k (1−t)³ for t below 1, with t twice the separation divided by the side length and k from −1 through 2. They vanish smoothly before wrapping. For k = −1 the vector stays bounded around contact, so the flux through a shrinking sphere goes to zero. The 1/r divergence has a locally integrable square in **three** dimensions. Do not reuse this singular field in two dimensions.

`variance_factor` is squared raw SE divided by squared adjusted SE. `warm_efficiency` divides that by the observed cost ratio including feature and analysis time. `with_pilot` additionally bills the entire pilot, including its setup, to each holdout in isolation. All three are estimates at this workload. They cannot be used as stopping rules. Inspect per-seed warnings, paired shifts, exact controls and tails. Keep raw samples authoritative.

## Transfer to trained gas states

Use a separate trusted, writable source tree for the 2D engine (it compiles in place).
Set OP as in the [184-electron instructions](../heg_replay/README.md) and THREE to
that extracted directory. From the verifier root, extract only the required 2D files.

```sh
set -eu
two=$(mktemp -d)
ref=6d7eb07f0cf95efee78fc71d1397a9fcdfdde990
dir=research/heg2d-ladder/claude-pair-motion
case2=square_114_P_57_57_30
for f in train/engine.cpp train/engine.py train/model.py train/wave.hpp train/energy.hpp train/bracket.hpp \
         "$case2/state.py" "$case2/params.npz" "$case2/checks/compare-evaluators.npz"
do
  mkdir -p "$two/$(dirname "$f")"
  git -C "$OP" show "$ref:$dir/$f" > "$two/$f"
done
export JAX_ENABLE_X64=true ARCHIVE_MATH=1 OMP_WAIT_POLICY=passive OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
for d in 2 3
do
  if [ "$d" = 2 ]; then root="$two"; else root="$THREE"; fi
  python experiments/controls/check_trained.py "$root" "$d" > "check$d.json"
  python experiments/controls/trained.py "$root" "$d" --calibrate > "calibration$d.jsonl"
  python experiments/controls/trained.py "$root" "$d" > "trained$d.json"
done
```

The field support ends at the cell inradius. Separate like and unlike spins.
The powers start at zero for the square and minus one for the fcc cell.
The above tests include a numerical divergence with explicit images, independent of
the nearest-image shortcut. The fixture check compares a directional derivative and
the effects of a primitive translation on all sixteen ordinary positions.

Use the frozen sampling settings in the source. The short step scans are for
calibration only. Archived starts 0–3 train the slopes, 4–9 and 10–15 are separate
evaluation groups. Each start has eight descendants and each chain retains 16 samples.
Read both the chain SE and the SE after grouping descendants by start. There are
only six such groups per evaluation. The archived reference numbers in microhartree
per electron are context, with neither exactness nor independence assumed. Timing
starts after compilation and fixture checks. The extra pass includes extracting
gradients. Each holdout is charged the full timed pilot for `with_pilot`.
