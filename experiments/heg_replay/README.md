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
