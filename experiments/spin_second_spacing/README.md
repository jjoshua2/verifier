# Spacing of the second spin sampler's samples

The second spin sampler (no tempering) runs 1,024 chains for 4,096 warm-up sweeps and then takes 65,536 samples.
That is 64 samples a chain. One sweep apart, 64 samples are too few for the R-hat test even when all chains have settled:
the excess over 1 is about (tau - 1) / 64 for a correlation time of tau sweeps in log psi, so a tau above about 4 fails
the limit of 1.05. More warm-up can't help. The sampler now keeps every 4th sweep. Chains, warm-up, number of samples
and all limits are unchanged, and the run has 4,352 sweeps instead of 4,160.

## The case that showed it

Open entry #286, a periodic 16 x 16 Ising square at h = 3.05, failed on R-hat 1.0627 at an energy that agrees with
the first sampler. An independent sampler (settled chains, `log/2026-12-30-X-ising-21-pairs-Claude.md` on the research
index) gives for 1,024 chains of 64 samples:

| sweeps between samples | R-hat of log psi |
|---|---|
| 1 | 1.062 (1.059 to 1.067) |
| 2 | 1.027 |
| **4** | **1.010** |
| 8 | 1.003 |

## States with known energies

`known_states.py` runs the sampler on 4 x 4 states whose energy comes from the full sum, 40 times each, from random starts with
the full warm-up, and applies the verifier's own gates. Passed means no failed gate.

| state | 1,024 x 64, one sweep apart | 256 x 256, one sweep apart | 1,024 x 64, four sweeps apart |
|---|---|---|---|
| Ising pair .10 | 100%, R-hat 1.011 | 100%, 1.003 | 98%, 1.001 |
| Ising pair .16 | 95%, 1.046 | 100%, 1.012 | 98%, 1.005 |
| Ising pair .20 | **0%, 1.068** | 98%, 1.017 | **100%, 1.009** |
| Ising pair .24 | 0%, 1.061 | 98%, 1.015 | 100%, 1.008 |
| Ising pair .28 | 0%, 1.045 | 92%, 1.011 | 55%, 1.005 |
| Ising pair .32 | 0%, 1.033 | 0%, 1.008 | 0%, 1.003 |
| Heisenberg pair .15 | **0%, 1.059** | 100%, 1.015 | **100%, 1.008** |
| Heisenberg pair .25 | 0%, 1.113 | 0%, 1.028 | 0%, 1.019 |
| Heisenberg order .1 | 98%, 1.045 | 100%, 1.011 | 100%, 1.005 |
| **must fail:** Ising, two wells .45 | 0%, 2.5 | 0%, 2.5 | 0%, 2.5 |
| **must fail:** Ising, two wells .6 | 0%, 6.5 | 0%, 6.4 | 0%, 6.3 |
| **must fail:** Ising, two wells .8 | 0%, above 50 | 0%, above 50 | 0%, 27 |
| **must fail:** Heisenberg, two stripe patterns .6 | 0%, 1.31 | 0%, 1.13 | 0%, 1.12 |
| **must fail:** Heisenberg, two stripe patterns 1.0 | 0%, 2.7 | 0%, 2.2 | 0%, 2.2 |

- R-hat no longer rejects a settled state, and every stuck state still fails on R-hat.
- The energies agree with the full sum: the root mean square of (energy - exact) / sigma is 0.8 to 1.3 in every spaced row,
  and no run with a pass is more than 4 sigma off.
- Movement is still counted from sweep to sweep, so the lower limit on it means the same as before. The test for frozen
  chains looks at the last quarter of the run, which is now 64 sweeps and was 16. A chain that rests for a while is no
  longer called frozen. That, and not R-hat alone, is why Ising .24 and part of .28 pass now.
- The most ordered 4 x 4 states (part of Ising .28, .32 and Heisenberg .25) still fail that test. With 16 sites a chain can
  keep its configuration for 64 sweeps.

## Why not fewer chains

256 chains of 256 samples also cure R-hat, and their warm-up costs a quarter. But they start in a quarter of the places.
`hidden_well.py` puts half of all weight on one configuration that a chain finds only by chance:

| a chain finds the well | 1,024 x 64, one apart | 256 x 256 | 1,024 x 64, four apart |
|---|---|---|---|
| rarely (pair factor -.10) | noticed in 100% of the runs | **80%** | 100% |
| more rarely (-.13) | 35% | 20% | 38% |
| almost never (-.16) | 7% | 10% | 7% |

A run that misses the well passes with a wrong energy in every layout, which no second sampler of this kind can exclude.

## Checks of the code

`tests/test_second.py` and `tests/test_resume.py`: the kept samples are exactly every fourth draw of the full run with the
same seed, movement is counted on every sweep, a stopped and continued run is identical, `--plain` and pilots with `--spin-chains` keep every sweep, and a
settled state passes while a stuck one fails. `tests/test_research.py`: a pair
refuses a second spin card without the field or with another spacing. `evaluate` refuses the spacing for any other sampler.
