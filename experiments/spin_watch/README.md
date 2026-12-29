# Spin screens, 28 December 2026

Research only. The [revised runtime](https://github.com/jjoshua2/verifier/commit/b887ac24e86d1f7599ae70bd3965151732e5af61) includes the existing 2.6.1 and 2.6.2 HEG changes after 4014328. The [decision rules](../../SPIN_DIAGNOSTICS.md) were developed with the two failure examples in view. The data below are a regression set. Further calibration on unrelated wavefunctions is needed.

## What tripped

**Honeycomb 98, J2 = 0.2.** The [earlier run](https://github.com/jjoshua2/open-problems/blob/eca522e56b9162e0cd37b5ed3b242692e04d5749/log/2026-12-28-X-j1j2-sq144-frust-044-046-Hubbard.md) reached 512 of 4096 burn sweeps in 36,698.3 s and drew zero samples. A [first CPU build](https://github.com/jjoshua2/verifier/commit/bdadca9e3ee498940103e5d6e3e5cf3fced178de) running the archived C state, seed 1, 256 chains × 16 replicas, 8 h cap and 8192 requested samples, warned on sweep 1 and stopped on sweep 4 in 282.89 s. The fastest warm interval implied 78.36 h to finish burn alone. This took 99.23% less elapsed time than the historical failure, across different runs. The 209-sweep or smaller second-sampler pilot suggestions need their own timing. Neither yields full evidence.

See the [log](honeycomb/run.log), [report](honeycomb/watch.json), [failed screen](honeycomb/score.json) and [256 × 98 physical spins](honeycomb/watch.json.npz). The screen exited 3 and reported no energy. The original time cap and full budget are unchanged for standard runs.

I also [reloaded the checkpoint](honeycomb/reload.json) with seed 2, the same inputs, `--spin-warm-start watch.json.npz` and a deliberately tiny cap of 0.00001 h. This tested one synchronized sweep. All 256 physical chains changed configuration, stayed in the zero-magnetization sector and were [saved again](honeycomb/reload.json.npz). The [new screen](honeycomb/reload-score.json) stopped on the time cap without any production samples. Even a tiny cap can overrun by one synchronous sweep.

After revising the spike rule I repeated the same pilot under concurrent CPU load. The [new report](honeycomb/revised-watch.json) projects 87.75 h of burn. The [score](honeycomb/revised-score.json) and [log](honeycomb/revised.log) confirm the stop in 322.53 s, again after four sweeps. The checkpoint is byte-identical to watch.json.npz (SHA-256 `88b69ad26091fab085afe2e52e2632cf14f7c96c0cc878ae2bd7f133c0aa7d38`). This repeat illustrates timing sensitivity to load.

**Square 196, J2 = 0.6.** I ran the archived two-step solver with its original shared library at POLY = 0.85. Each run used 16 stored and 16 random chains, 200 host burn sweeps, one host draw, 40 dressed burn sweeps, then 200 draws per chain at stride two. The table uses unchanged full arrays. SE is the sample standard deviation of chain means divided by √32. The heavy tails make these SEs unreliable.

| State | Seed | Mean per site ± chain SE | Hill √n / 1% | First √n < 2, draws per chain | First stop |
| --- | ---: | ---: | ---: | ---: | --- |
| two | 11 | −0.477068 ± 0.000063 | 1.83 / 1.88 | 32 | none |
| two | 22 | −0.596640 ± 0.119778 | tied / tied | 16 | block 1 |
| refit | 11 | −0.476942 ± 0.000093 | 1.62 / 1.60 | 32 | none |
| refit | 22 | −0.476922 ± 0.000074 | 1.71 / 1.67 | 48 | none |

On two/22, the stored and random means were −0.476825 and −0.716455. Their gap was only about one combined SE. One random chain inflated its own group's variance. Chain 26 (indexed from zero) recorded **−5866.3674/site for the host** in column 0 and **−7.214986/site for the dressed state** in column 4. The same configuration persisted from draw 1 through 114. The dressed value stood 2956 scaled MADs from the first pooled median. The full variance divided by N was 155.716. Repetition made both final Hill estimates undefined. A naïve implementation printed infinity.

[Prefix replay](replay.json) finds the first hard alert after 512 of 6400 samples. An online producer could skip 92% of production draws, excluding burn and setup. The original solver returns its whole array at once, so these runs measured no such time saving. Its acceptance stages differ from NetKet's. A verifier run with new chains need not visit the same configuration.

## Why the chain stalled

For the [recorded spins](trap.json) I enumerated all 9604 opposite-spin pairs, retaining the original proposal mass (80% random bond, 20% ordered random pair, same-spin proposals stay put). With host, guide and dressing ratios r, g, f, define A(z) = min(1, |z|²). The solver multiplies A(r) A(g) A(f/g). A single Metropolis test of the same target uses A(r f). These move probabilities are conditional on the current configuration, averaged over all proposals including no-ops.

| Draw | Staged, rebuilt | Single test, rebuilt | Single / staged |
| ---: | ---: | ---: | ---: |
| 1 | 0.000000720 | 0.484275 | 672,712 |
| 115 | 0.000288 | 0.330501 | 1,149 |
| 151 | 0.092326 | 0.100893 | 1.09 |

[Rebuilding every neighbor](exchanges.json) confirms the trap even without accumulated update errors. The original update formula gives 0.000000699 versus 0.484270 at the first draw. At that point the host determinant matrix had condition number 2.54 × 10¹⁰. Against independent NumPy slogdet ratios, 103 fast ratios and zero rebuilt ratios exceeded absolute tolerance 1e−6 plus relative tolerance 2e−5. At draw 115 the saved dressed energy was −0.431621/site versus −0.432964 rebuilt. Numerical drift merits a separate check.

The dressing factor at the trapped point was about 620,123. A small floor under that factor would barely affect it. The archived driver also resets tw[6] to zero. Test a fixed, configuration-independent fraction of proposals with full-ratio acceptance and fresh determinant evaluation in the solver, then compare mixing and cost per independent draw on new seeds. The probability ratio above gives no end-to-end speedup estimate. This experiment leaves the solver, scoring and target distribution unchanged.

## Controls and cost

- Square 100 at J2 = 0.44, refit, seeds 11 and 22, 32 × 400 draws. Both survived, final Hill pairs 2.25 / 2.32 and 2.53 / 2.33. All eight archived honeycomb solver traces survived as well. **Eight of these ten** crossed below 2 transiently. Stopping on that estimate alone would be unsafe.
- 100 independent Gaussian and 100 stationary Gaussian AR(1) trials at lag coefficient 0.95, each 32 × 256, gave zero stops. This cannot bound the risk on other states. Median diagnostic computation over five trials for 65,536 draws was 149 ms (256 chains) and 148 ms (1024 chains) on this CPU, excluding file writes and sampling.
- [TFIsing 10 parity](parity.json) used 4096 burn sweeps, 65,536 draws on **each** sampler and seeds 134 and 135. The two versions had exactly equal combined summaries. Only runtime metadata, time and diagnostics differed on individual cards. The first sampler temporarily reported a tied 1% tail. The combined energy per site was −1.17989301 ± 0.00047097 in both runs. The unit tests also compare raw energy, amplitude and move arrays on the two J1J2 samplers.
- 166 focused tests passed, including the full Hubbard pair. The CLI, combination and optional MPS regression tests also passed on rerun after installing the pinned h5py dependency and adjusting the CPU test allowance. See the commands below.
- The original J1J2 square 16 CLI fixture hit its six-minute cap in burn-in. I raised the **test-only** allowance to twelve minutes per score and added assertions for full burn and production. With seeds 5 and 6, both first-sampler runs on the revised default path [exactly matched the earlier passive runs](rbm-match.json) on all listed fields. Different concurrent workloads and CPU affinities make these wall times unsuitable for benchmarking. Both scores qualified individually. Combining two first samplers still fails the required variant check.

### Why a single extreme now warns

I stressed the rule on four independent-draw distributions, 100 runs each, 256 chains × 256 steps. Each Student t stream used location −0.47 and scale 0.002. The bounded mixture used uniform noise ±0.002 around −0.47 with an independent +3 event at probability 1/65536 per draw. Every event in this experiment is valid. The initial single-draw rule stopped 63 of 100 bounded trials. The revised rule requires four consecutive extremes on one chain on the same side of the median. In the [same trials](stress.json) the counts were as follows.

| Distribution | Hill ever below 2 | Final Hill below 2 | Extreme warning | New stops |
| --- | ---: | ---: | ---: | ---: |
| t, 1.8 degrees of freedom | 100 | 99 | 11 | 0 |
| t, 2.1 degrees of freedom | 76 | 29 | 2 | 0 |
| t, 3 degrees of freedom | 1 | 0 | 0 | 0 |
| Bounded mixture | 0 | 0 | 63 | 0 |

Either tail fit counts. A run can survive with infinite variance. Inspect the warnings even after a completed pilot. These same draws informed the threshold change, so this is regression evidence. Rare **correlated** physical events can still trigger a false abort. The square trap still tripped in block 1, with the first four extreme samples on chain 26 at draws 1–4.

## Reproduce

Use a clean working directory, the verifier environment and frozen snapshots of [square 196](https://github.com/jjoshua2/open-problems/tree/742f26b657efaedb0e4ff5b5fc2f6449d6e87bfe/research/x-j1j2-sq196-frust), [square 100](https://github.com/jjoshua2/open-problems/tree/1463ba3ce25d5a2794a92d1657adbf4f2599c8eb/research/x-j1j2-sq100-frust) and [honeycomb 98](https://github.com/jjoshua2/open-problems/tree/cea4848e284886beab427cc5a99ee97325ac0cb4/research/x-j1j2-honeycomb98-cpu) under research/. Set V to this verifier checkout and OLD to a separate checkout of 9d3ac1701450cee06016a8e7cb9c863ca7537dc0, both absolute paths. Use isolated scratch copies for external solver code and native libraries. CPU flags can affect the trajectories.

```sh
D="$V/experiments/spin_watch"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
A=research/x-j1j2-sq196-frust
B=research/x-j1j2-sq100-frust
H=research/x-j1j2-honeycomb98-cpu
(
  cd "$V" && QMBL_FULL_PAIR=1 python -m pytest -q tests/test_spin_watch.py tests/test_spin_batch.py \
    tests/test_invalid_lattice.py tests/test_research.py tests/test_pair.py tests/test_heg_workers.py \
    tests/test_heg_bands.py tests/test_heg_diagnostics.py tests/test_stats.py
  python -m pytest -q tests/test_score.py::test_cli tests/test_score.py::test_combine_rules \
    tests/test_research.py::test_mps_complex_local_energy
)
python "$V/op_verify.py" score --instance-file "$V/instances/J1J2/honeycomb-7x7_98_P_0.2.json" \
  --state "c:$H/entry_hc/libfast.so" --params "$H/entry_hc/state.bin" --host-chunk 256 --seed 1 \
  --min-samples 8192 --max-hours 8 --early-abort --abort-report watch.json \
  --progress score.progress --out score.json
# Expected exit code 3 for the pilot above.
```

```sh
export POLY=0.85
g++ -O3 -march=native -mprefer-vector-width=512 -ffast-math -fno-finite-math-only \
  -fopenmp -shared -fPIC -o "$B/code/libpair.so" "$B/code/pair.cpp"
for seed in 11 22
do
  for kind in two refit
  do
    OMP_NUM_THREADS=2 python "$A/code/measure_poly.py" "$A/runs/${kind}_0.6_bc11.npz" \
      200 "$seed" 32 "archived-$kind-$seed.npy"
  done
  python "$B/code/measure_poly.py" "$B/runs/refit_044_pbc.npz" 400 "$seed" 32 "control-$seed.npy"
done
PYTHONPATH="$V" python "$D/replay.py" --sq196 archived-*.npy --sq100 control-*.npy \
  --hc98 "$H"/runs/meas*.npy --calibrate > replay.json
PYTHONPATH="$V" python "$D/stress.py" > stress.json
g++ -O3 -march=native -fopenmp -shared -fPIC -I "$A/code" "$D/exchanges.cpp" -o exchanges.so
PYTHONPATH="$A/code" OMP_NUM_THREADS=2 python "$D/exchanges.py" "$A/runs/two_0.6_bc11.npz" \
  "$D/trap.json" ./exchanges.so > exchanges.json
unset POLY
```

The square 196 binary had SHA-256 `352f5eab0a1d1674455c68bd25a78cee8a2aaa2e050e6ac7740cc6dff8eac876`. To check the 114 repeated spins, rebuild its solver separately with the square 100 flags. In a copy of measure_poly.py, retain the fourth return of second.run2 and save it with np.save. Compare chain 26 to its first row. The rebuilt seed 22 energies differed from the archived binary by at most 1.18e−13/site, and saving the spins left its measured array bit-for-bit unchanged.

```sh
python "$D/parity.py" --fixture control
(
  cd control
  python "$OLD/run_pair.py" --instance-file "$OLD/instances/TFIsing/chain_10_P_1.json" \
    --state jax:spin.py:build --params state.npz --configs ref.npz --dir stable --seeds 134 135 --max-hours .25
  python "$V/run_pair.py" --instance-file "$V/instances/TFIsing/chain_10_P_1.json" \
    --state jax:spin.py:build --params state.npz --configs ref.npz --dir observed --spin-diagnostics \
    --seeds 134 135 --max-hours .25
  python "$D/parity.py" --compare stable observed
)
```
