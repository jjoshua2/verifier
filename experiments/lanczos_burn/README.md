# Determinant-guided burn for spin exchange

Research only, opt in with `--spin-guide WEIGHTS.npz`. The NPZ contains a
real, symmetric, finite matrix `f` with shape (N, N). Its determinant
on the up/down partition should have support on all accessible
configurations and be a useful proxy for the state. A zero or numerically
invalid guide determinant fails the run. The method supports zero-magnetization
Heisenberg and J1-J2 exchange at N = 8, 16, 64, 96 or 196 on CPU with g++,
OpenMP and the dependencies in requirements.txt. The verifier compiles
its own fixed source in a temporary directory. It reads only numeric
guide data and evaluates the actual state through the existing interface.

## Why a sweep can use two full proposals

Let l(x) = 2 log |ψ(x)| for the **actual** spin state and
g(x) = 2 log |det f(up,down)| for the guide. At inverse temperature β the
chain targets exp(β l). The sign remains part of the wavefunction used for
local energies. No sign enters these probabilities.

1. At each replica make N single exchanges with target exp(β g). The
   exchange graph comes from the original sampler. Choose uniformly among
   bonds with unlike spins. With A active bonds, log acceptance uses
   β Δg + log A(x) − log A(y). The second term accounts for the reverse
   move. Every rejection stays in the path.
2. N repetitions of the same reversible kernel remain reversible for the
   guide. Consequently the reverse/forward probability ratio of the
   **whole path proposal** is exp(−β Δg). Accept the endpoint using
   min(1, exp(β (Δl − Δg))). Rejecting restores the original state.
3. Make one additional direct, ordinary exchange per replica with log
   ratio β Δl + log A(x) − log A(y). This retains a route across poor
   guide overlaps and does not involve division by a guide ratio.
4. In tempering, choose one of two disjoint even/odd pairings on the
   periodic ladder and attempt swaps with log ratio
   (β₂ − β₁)(l₁ − l₂). Use the original ladder of 16 inverse temperatures.
   The second sampler has no swaps. Each of these kernels preserves the
   desired target, so their composition does too.

Each guided sweep has N inner proposals, one outer correction and one
direct proposal. There is one swap round per tempered sweep. The original
NetKet sampler attempts a full exchange and, for tempering, a swap round
at **each** of N steps. These are different transition kernels with a
common invariant measure. There is no claim of equal mixing after a
finite burn. The default remains unchanged.

The budget is 4,096 such sweeps per replica followed by 16 extra ordinary
NetKet sweeps. By default all production moves run through the ordinary sampler.
See the separate [hybrid production preview](../spin_production/README.md)
for the additional `--spin-hybrid` flag.
No warm-up draws enter measurements. There is no sample clipping,
importance weighting, seed replacement or condition on an observed energy.
Use fresh seeds and keep all warnings. A reduced budget, custom starts or
early stopping retain their screen restrictions.

## Numerical safeguards and tests

* The guide uses two-by-two block pivots. Small or large determinant ratios
  fall back to a fresh computation. Independent partial-pivot LU checks the
  endpoints and a random interior move on every path. Drift above 1e−8
  triggers dense replay of that path with the **same** random stream. Raw
  drift and replay counts are recorded. One independently chosen entire
  path per sweep is checked against dense updates, including accept counts.
  A failed check stops the run.
* The true target is re-evaluated for **all** replicas at each burn
  boundary. The code checks the temperature permutation, physical replica,
  spin sector, graph, actual work counts and moves per chain. A full
  research pair requires independent seeds, both sampler types, the original
  production budgets, local-energy checks at randomly selected positions,
  repeat checks and the ordinary statistical gates. Passing the movement
  checks alone does not demonstrate equilibration.
* [Tests](../../tests/test_guided.py) enumerate all 70 balanced states
  on eight sites and check the invariant measure, including unequal active
  edge counts, for β = 0.03, 0.42 and 1. They exercise the actual sampler
  on an equilibrium ensemble, compare optimized and dense paths at all
  supported sizes, check replica swap probabilities and reject tampered
  cards, singular guides and invalid graphs.

## Example

Set TRANSFER to the absolute path of the [frozen experiment](https://github.com/jjoshua2/open-problems/tree/f6b0b5d874c2d1c7f3eb075d57172647de68944b/research/x-j1j2-sq196-frust/transfer).
Build the host in a fresh copy with the adjacent code directory present.
This example starts a fresh pair at new seeds. For a technical replay
use the [fixed protocol and seeds](https://github.com/jjoshua2/open-problems/blob/637353bc978ab55dcac98f2ac670b44da08543ca/research/x-j1j2-sq196-frust/transfer/full/guided/PLAN.md).

```bash
V=$PWD
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=9 OMP_WAIT_POLICY=PASSIVE
python -m pytest -q tests/test_guided.py tests/test_spin_watch.py tests/test_spin_compact.py
cd "$TRANSFER/full"
bash build.sh
name=pyrochlore-2x2x4_64
python "$V/run_pair.py" --instance-file "../instances/Heisenberg/${name}_P.json" \
  --state c:host.so --params 64/state.dat --configs "../checks/c-${name}-70219.npz" \
  --spin-guide "../checks/c-${name}-70219-weights.npz" --spin-compact --spin-diagnostics \
  --host-chunk 8192 --chunk-size 4096 --max-hours 4 --dir fresh-guided-64
```

For shuriken 96 use `name=shuriken_96`, `96/state.dat` and a new directory.
A guide can reduce acceptance and may cost more than an inexpensive state.
Inspect the actual physical-change and swap counts, the two energies,
uncertainties, mixing and tail diagnostics. Compare against a separate
ordinary run. Do not scale a guided sweep's time to predict the duration of
ordinary production or the official verifier. The original measurement
revision `ffc393f` did this in the optional forecast. The follow-up removes
that projection. Forecasts do not change full-pair decisions.
