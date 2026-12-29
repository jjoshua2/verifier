# Impurity MPS replay and orbital ordering

Research only. The base is [verifier #3](https://github.com/quantum-many-body-leaderboard/verifier/pull/3) at `66161dc2ad5a0bfcdc8c94237329c406cf635304`. The symmetry contraction and its regression tests come from [#14](https://github.com/quantum-many-body-leaderboard/verifier/pull/14) at `62837b4a128783a7957ed23fe23dc9c6ff2315d3`. Neither PR needs to be updated to replay this branch.

Use a CPU checkout of this revision. Run each command from the verifier root. Tested on Python 3.12 with NetKet 3.22.4, JAX and jaxlib 0.8.3, Flax 0.12.6, Optax 0.2.8, NumPy 2.5.5, SciPy 1.18.1, h5py 3.16.0 and physics-tenpy 1.1.1. The JAX x64 flag matters.

```bash
export PYTHONPATH="$PWD" JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tests/test_mps.py
python tests/test_mps_blocks.py
python tests/test_impurity_oracle.py
for name in TB-DMFT_9 TB-DMFT-SOC_9 TB-DMFT_19 TB-DMFT-SOC_19
do
  python tests/check_impurity_connections.py "$name"
done
```

The oracle builds all columns of the six-orbital Fock matrix independently in three site orders. The second test uses 32 configurations per full Hamiltonian, including unbalanced SOC blocks. It compares the sparse term list and the particle-conserving NetKet operator against direct creation and annihilation. NetKet recommends its specialized representation at fixed filling. Its padding is larger for these sparse stars. The evaluator uses the generic operator for impurity sampling and drops only zero matrix elements before fetching amplitudes. Neither gate threshold changes. An expected failure on a Hermitian two-site state shows why the pointwise imaginary limit needs upstream review. Inspect the imaginary mean and standard error as diagnostics only.

### Faster DMRG on the three-orbital star

Use this branch for **optimization**. Use the [scoring preview](https://github.com/jjoshua2/verifier/pull/5) in a separate checkout for research pairs. The older pilots below describe the original branch and its sampling checks.

From the verifier root with the solver environment above, set JAX x64 and run one CPU thread per solver. Each output path must be new.

```bash
export PYTHONPATH="$PWD" JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/impurity/check_star.py
for n in 9 19
do
  for graph in stock grouped
  do
    python experiments/impurity/bench.py "$n" 64 8 arms "$graph" "runs/$n-64-$graph"
  done
  for sector in odd complex
  do
    python experiments/impurity/bench.py "$n" 64 8 arms grouped "runs/$n-64-$sector" --sector "$sector"
  done
  python experiments/impurity/bench.py "$n" 192 12 arms grouped "runs/$n-192"
done
python experiments/impurity/bench.py 9 192 12 arms stock runs/9-192-stock
for layout in arms wings
do
  python experiments/impurity/bench.py 19 160 8 "$layout" grouped "runs/19-160-$layout"
done
python experiments/impurity/bench.py 9 384 16 arms grouped runs/9-384
python experiments/impurity/bench.py 19 256 12 arms grouped runs/19-256
```

The two graphs use identical explicit TeNPy couplings. In `star.py` the channel on each cut is indexed by its impurity endpoint and operator, with the hopping coefficient on the bath end. This is specific to the finite star Hamiltonian. The reference TeNPy graph remains the default in the low-level test script. The regression constructs the two complete 4096-dimensional sparse matrices independently of the direct Fock calculation. It checks the original, arms and wings permutations for plain, complex SOC and rephased real SOC models. The wrong Kanamori role assignment must fail the comparison.

On both production inputs the number of electrons in a balanced block is even. The default search uses that parity and a rephased real basis. The odd start moves one electron between blocks at fixed total charge. The complex control keeps even parity and the unrotated complex Hamiltonian. Each search uses the same seed and a new product state. The `sweeps` input is TeNPy's max_sweeps setting. Read the actual final sweep from `sweeps_done`.

In state.json, `cpu_s` counts process time in dmrg.run alone. `solve_s` is elapsed time for that call. Neither includes graph construction, export, variance or verification. `stored` is solver metadata. Use `contracted` (ungrouped verifier operator) and `second` (grouped operator) on the reloaded state to compare final energies. Both evaluations use the full complex Hamiltonian with restored phases. A changed DMRG trajectory at fixed truncation is possible even for identical operators. The gap uses the instance's best variational total. Preserve state.h5 for independent verification.

### Reproduce queued checkpoints

Use the HDF5 release assets linked from the entry metadata in [#82](https://github.com/quantum-many-body-leaderboard/open-problems/pull/82), [#84](https://github.com/quantum-many-body-leaderboard/open-problems/pull/84) and [#119](https://github.com/quantum-many-body-leaderboard/open-problems/pull/119). Put them at `entry/82.h5`, `entry/84.h5` and `entry/119.h5`. The runner verifies each SHA-256 before loading. Use fresh output paths and separate processes for the two measurements. Each includes 512 independent samples and an exact contraction of the trial. The optional second moment is disabled. Both draws use the same sampling implementation.

```bash
mkdir -p results
for n in 82 84 119
do
  for seed in 7291 7292
  do
    python experiments/impurity/replay.py "$n" "entry/$n.h5" "$seed" "results/$n-$seed.json"
  done
done
python experiments/impurity/soc_probe.py entry/84.h5
```

The archived cards used [8e244eb](https://github.com/jjoshua2/verifier/tree/8e244ebe4978edc3c58c86a21d95807392e660a9). This revision also explains the imaginary threshold and an explicitly skipped variance on the card, and reports nonfinite sampling as a failure. A trial energy from deterministic contraction and a small signed difference from a reference are distinct from a proof of the physical ground energy.

### Repeat the ordering experiment

```bash
for nb in 9 19
do
  for kind in plain complex real odd energy wings arms
  do
    python experiments/impurity/compare.py "$nb" 64 8 "$kind"
  done
  for kind in real wings arms
  do
    python experiments/impurity/compare.py "$nb" 192 12 "$kind"
  done
done
for layout in original wings strong alternate energy
do
  python experiments/impurity/compare.py 9 64 8 "$layout" --no-soc
done
for layout in original wings
do
  python experiments/impurity/compare.py 19 64 8 "$layout" --no-soc
done
python experiments/impurity/profiles.py
python experiments/impurity/score_trial.py pilot/19-192-12-wings.h5 check.json
python experiments/impurity/score_trial.py pilot/19-192-12-wings.h5 extended.json --seed 7346 --samples 4096
```

The last two numeric arguments are the bond dimension and maximum sweeps. Each trial starts from a filled product state. For SOC, `plain` uses complex tensors and charge alone, `complex` adds the starting block parity, `real` adds the phase convention below and `odd` changes the parity. Other SOC layouts use the same real search and starting parity. For plain TB-DMFT the solver conserves both spin populations. The final comparison uses the reloaded state, original full Hamiltonian, correct site order and charge contraction. The solver's internal energy, variance and number diagnostics can differ at finite truncation. Inspect the exported tensor train first.

- `original` places the three impurities first, then the three baths.
- `wings` places bath 0 and the negative energies of bath 1 on the left. Bath 2 and the remaining levels of bath 1 go on the right. The three impurities sit between them. Sort by increasing absolute bath energy away from the center. The split uses a tolerance of 1e-8 for nominal zero levels.
- `arms` orders the chain as bath 0, impurities 0 and 1, bath 1, impurity 2, bath 2. Each bath places the smallest absolute energies nearest its impurity.
- `energy` puts all negative energies on the left and all others on the right. `strong` puts the strongest couplings first after the three impurities. `alternate` puts those couplings on alternating sides of the three central impurities.

For real SOC the same phase i multiplies the two modes of orbital 1 and all its bath levels. Rotate the one-body matrix and flip the pair-hopping sign on edges incident to orbital 1. For real vectors only the real symmetric part contributes. Restore the phases in the exported state before evaluating the full complex Hamiltonian. This is a variational restriction. The imaginary residue is small but nonzero. Block parity is exact because a spin-flip term can transfer two electrons between blocks, never one. TeNPy encodes it as twice the spin projection modulo four at fixed total charge. Always compare competing parities before drawing a conclusion about the physical sector.

The profile script reports entropy in nats at each cut and the sum of the squared Schmidt values after ranks 32 and 64. Those are the tails of the exported state. They cannot recover weight discarded when making that state. Do not interpret a shorter entropy profile as proof of lower energy or reduced wall time.

### Memory and calibration

The comparison driver skips TeNPy's optional second moment after export. For a wide operator the second moment can run out of memory even when the energy is cheap. The TeNPy test script still computes it by default. Keep the energy, sector and sampling checks. If giving a timing, say whether it includes the second moment.

For exact calibration rows this research branch reuses the [research-stable combined-energy check](https://github.com/jjoshua2/verifier/blob/9d3ac1701450cee06016a8e7cb9c863ca7537dc0/qrec_verify/instance.py). A 4×4 J1J2 state previously failed combine by two floating-point steps. The zero-error allowance is 16 steps, covered by a boundary regression in `tests/test_mps.py`. Exact targets remain ineligible for a record. No impurity reference in this experiment is an exact row.

### Operator width with baths on both sides

For left bath to right impurity hopping, combine all sources with the same final site and final operator. Put each coefficient at its source and keep the Jordan–Wigner string until the common destination. For impurity to right bath hopping, share the source and weight each destination. This only regroups terms. No SVD threshold is involved. The two kinds of channel must stay separate.

Across any cut each of three impurity orbitals participates on one side only and needs at most four odd channels (two modes and two directions). At most two impurities have an even interaction crossing to their right, each with two densities, two spin flips and two pair terms. With start and finish this bounds the width by 26 for the three-orbital star, independent of bath count. Additional bath-bath hopping would change the argument.

```bash
python experiments/impurity/operator_cost.py
python experiments/impurity/large_check.py > large.csv
```

The cost comparison expects a completed trial directory and uses the same exported tensors twice. The original orientation can exhaust memory on large stars. Run only the second command on the 119- and 309-bath inputs. That test uses a normalized one-particle superposition on each block and compares against the direct one-body matrix. It covers both directed hops, phases and site mapping, with no claim about interacting ground energies. The full Fock tests cover the interaction separately. Use `group_bath=False` on `build_impurity_mpo` for the old grouping. Archived energies and gate cards may differ in the last bits after regrouping.
