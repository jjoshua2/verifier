# SOC 19 warm starts and exact variance

These are solver experiments. For evaluation use [the pinned research runner](https://github.com/jjoshua2/verifier/blob/4ec3ca28b0dee8b2ebb2116ff8f13e00b0ca1bba/RESEARCH.md#impurity-mps-research-preview) in a separate environment. For the full tables see the [research index](https://github.com/jjoshua2/open-problems/tree/research-index/research/impurity-variance-step).

Use the [solver environment](README.md) on a CPU. Python 3.12.16, physics-tenpy 1.1.1, NumPy 2.5.5, SciPy 1.18.1 and h5py 3.16.0 were used here. Set a single thread per process. Use new output directories and several GiB of scratch space. Repeat runs can vary slightly with libraries and hardware. Always measure the actual exported tensor file.

## Reproduce the search

From the solver root, make the original even-parity, real-rotated χ256 state or use the one in the [previous study](https://github.com/jjoshua2/open-problems/tree/9dda80624822c54f891d80337151965cfe435bb9/research/impurity-optimizer). Its SHA-256 is `af28a97d8906885f5a20a275e1f3c6352019ea4a413af1a4ed5105d168f75afc`.

```bash
export PYTHONPATH="$PWD" JAX_ENABLE_X64=true OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/impurity
python "$D/check_variance.py"
python "$D/bench.py" 19 256 12 arms grouped parent
python "$D/resume.py" parent/state.h5 warm 384 512 640 768 --iters 7
python "$D/resume.py" warm/step3-chi640.h5 high 960 --iters 7 --stream
python "$D/cross.py" warm/step4-chi768.h5 cross768.json
python "$D/cross.py" high/step1-chi960.h5 cross960.json
python "$D/centered.py" high/step1-chi960.h5 centered960.json
```

The two largest states branch independently from χ640. To produce only χ960, stop the first schedule at 640. Each schedule entry performs one two-site sweep. Seven bounds the inner Lanczos iterations. The direct sweep bypasses TeNPy's outer stopping loop. TeNPy warns about unused outer-loop settings. We use the raw single sweep without turning on its mixer and record the maximum discarded weight. `--stream` writes one dense tensor at a time with lossless compression. The initial parser only accepts the arms permutation and tensors that become real after undoing the known local phases. It is unsuitable for arbitrary SOC files. The physical state exported to the scorer has the phases restored.

`cross.py` constructs the full complex operator with TeNPy and restores the phases as local gates before measuring it. `centered.py` is an independent diagnostic relative to the standard variance path. It uses the same verifier Hamiltonian construction but contracts the square of H − E. Scalar offsets in the direct identity channel sum to E. This avoids subtracting two extensive squared quantities at the end. It checks both particle number and block parity from tensor zeros. The patch to candidate charges is scoped to the local process and cannot change a saved scorer or scorecard. Always preserve the physical Hamiltonian when shifting. TeNPy MPO.copy is shallow.

## Test an explicit residual correction

Use a real paired card with the matching hash and a finite positive contracted variance. To regenerate the parent card, follow the scoring instructions below without the variance skip flag. The independent cross-check must still pass.

```bash
python "$D/resume.py" parent/state.h5 control 320
python "$D/residual_step.py" parent/state.h5 parent-pair/first.json r64 64 --steps 3
python "$D/residual_step.py" parent/state.h5 parent-pair/first.json r128 128 --steps 3
python "$D/bench.py" 19 192 12 arms grouped previous
python "$D/recycle.py" parent/state.h5 r64/state.h5 previous/state.h5 recycle
```

The fit setting 3 completed four variational MPO sweeps in TeNPy 1.1.1. The correction uses a normalized, compressed approximation φ to the rephased real residual. The squared coupling to the parent, divided by the perpendicular norm squared and the exact full-complex parent variance, measures the fraction captured. A 2×2 generalized eigenproblem sets the mixing coefficient. An independent complex expectation checks the predicted change. The correction is allowed to grow the total bond cap, so always compare with ordinary DMRG given the same final cap. CPU times for the correction include more work than the raw sweep times. Recycling also adds the old χ192 state, checks the three-vector prediction, then recompresses to the same final cap. A gain before compression may disappear afterward.

## Exact transfer controls

```bash
python "$D/transfer.py" one
python "$D/transfer.py" one --hubbard
python "$D/history.py" twelve
python "$D/history.py" twelve --hubbard
```

Use raw total energies from the instance files. Spin exchange uses Pauli units here. The Hubbard control uses a 1820 × 1820 coefficient array, with four electrons of each spin. Its two spin blocks have identical signed hopping matrices. The reference is checked with a 110-vector, two-pass Lanczos calculation. Each comparison starts from the same seeded random vector projected into Krylov subspaces of dimension 4, 10 and 18. The 12-step comparisons reuse all previous H products, with one fresh H application per step per method plus initialization and a final consistency check. Retaining the previous search direction costs additional vector storage. The full-vector tests establish no scaling claim for tensor networks or stochastic methods.

## Frozen evaluation

Set V to a separate full checkout at `4ec3ca28b0dee8b2ebb2116ff8f13e00b0ca1bba`. Its tree is identical to the research-stable merge `382c83de113ef7e5b2e08f9b116ed9a0f1ec5b48`. Use its pinned packages in a fresh environment. Clear the solver's PYTHONPATH. Omit the seed arguments for new independent checks. Preserve both cards and the plan.

```bash
unset PYTHONPATH
python -m pip install -r "$V/requirements.txt" -r "$V/requirements-mps.txt"
I="$V/instances/Impurity/TB-DMFT-SOC_19.json"
python "$V/run_pair.py" --instance-file "$I" --mps parent/state.h5 --dir parent-pair
python "$V/run_pair.py" --instance-file "$I" --mps r64/state.h5 --seeds 7811 7812 --dir residual-pair
python "$V/run_pair.py" --instance-file "$I" --mps warm/step4-chi768.h5 --seeds 7841 7842 --dir pair768 --no-mps-variance
python "$V/run_pair.py" --instance-file "$I" --mps high/step1-chi960.h5 --seeds 7843 7844 --dir pair960 --no-mps-variance
```

Both high-cap pairs skip the expensive optional second moment. Run the centered measurement once per frozen state in the solver environment. The two seeds of a pair cross-check the contracted energy with independent draws from one sampling implementation. Research pairs are separate from an official measurement.

## What survives a fixed bond cap?

Use the same solver checkout. These small tests represent full vectors during arithmetic and truncate by successive SVDs. They compare projected residual steps, without DMRG sweeps. They cannot establish efficiency on a large MPS. For exchange models the SVD preserves the half-filled sector. The basis splits from the most significant site bit down. Both methods keep the parent after any rejected update. Both recompute the energy after truncation with a second matrix-vector product. The history version carries the previous accepted state and its H image and resets on rejection. With backtracking, either method halves its next interpolation fraction on rejection, consumes one attempt, and returns to full scale after acceptance.

```bash
python "$D/compressed.py" base
python "$D/compressed.py" re10 --backtrack
python "$D/compressed.py" re50 --depth 50 --backtrack
python "$D/compressed.py" held10 --holdout --backtrack
python "$D/compressed.py" held50 --holdout --depth 50 --backtrack
```

Use 12 attempted updates each. The default controls use seeds 7831–7833, two caps per cell, six instances. The held-out test uses seeds 7845–7847 on four different instances. The default depth is 10. Depth 50 starts with more Lanczos work before compressing. Only the reference check uses an independently diagonalized solution. The optional policy in the trace selects history when at least half of the first predicted decrease survives compression. Both methods have the same first update. This policy missed many improvements on the held-out cells. Always inspect both trajectories.
