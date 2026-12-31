# Verifier design (v1.7, 2026-10-09)

The verifier re-measures a trained state and decides whether its energy beats a QMBL record. It is
separate from every training code base: it builds the Hamiltonian itself from the QMBL instance file,
runs its own chains from random configurations, and computes its own statistics. The submitter supplies
only the wave function: a function returning log psi in any framework plus a parameter checkpoint (and,
for large fermion systems, a bounded local-energy kernel, which the verifier checks against the generic
one on a sample batch).

## States from other frameworks (2026-10-15)

The scorer measures a flax module. `qrec_verify/external.py` turns every other state into one, so the
samplers, the estimator, the gates and the budgets are the same for every entry:
- JAX without flax: `apply_fn(params, x)` and its parameter tree become a flax module that is traced and
  compiled like any other (the parameter tree is the variable `params/tree`).
- PyTorch, C/C++ (ctypes), plain Python and Julia: a host function `logpsi(x int8 (n, n_dof)) ->
  complex128 (n,)`, called from inside the compiled sampler through `jax.pure_callback` (one host call
  per batch, vmap dimensions folded into the batch, chunks of at most 8192 configurations, one call at a
  time). Julia runs in a child process (`qrec_verify/hostproc.py`), because it must stay on the thread
  that started it.
- The state hash of a host state is the sha256 of its files (code or library and parameters), stored
  as the variable `qmbl_state/sha256`; the scorecard records `state_framework`.
`tests/test_adapters.py` checks that the same states written in every framework agree with flax to
1e-10 in log psi and in the full-sum energy and give the same Monte Carlo energy.

Code: `qrec_verify/` (package), `tests/`. Statistics (`stats.py`) are numpy/scipy only and know nothing
about physics; everything physical is in `instance.py`, `hamiltonians.py` and `measure.py`.

## Continuous space: the electron gas (2026-11-10)

QMBL's electron-gas instances (`HEG2D`, `HEG3D`, RULES.md §12) are scored by `qrec_verify/continuum.py`.
A state is a flax module or a JAX function (`--state jax:...`) of the electron positions: `x` of shape
`(batch, N * dim)`, Cartesian coordinates in bohr, the N_up spin-up electrons first. It returns log psi
(complex where needed) or a pair `(sign, log|psi|)`, the output of fvmc's wave functions. Host states
(PyTorch, C, Julia, numpy) are refused: the kinetic energy needs derivatives of log psi.
- Cell: the instance's lattice (`sc`, `bcc`, `fcc`, `square`, `triangular`, `rect-AxBxC`) scaled to
  N electrons at rs, exactly as QMBL's `checks/heg-hf/hf.mjs`.
- Coulomb energy: an Ewald sum with the uniform background, E = 1/2 sum_{i != j} phi(r_i - r_j) + N xi / 2,
  in 2D and 3D, real-space images after reduction to fractional coordinates and the reciprocal sum as a
  structure factor; the splitting is set by the cell so that both sums are converged to 1e-16.
- Kinetic energy: -1/2 (lap log psi + (grad log psi)^2) by the forward Laplacian (`_vendor/fwdlap.py`,
  Y. Chen, Apache-2.0, unchanged at 84c2dc7); `jax.hessian` is the cross-check in the tests.
- Sampler: all-electron Gaussian Metropolis moves from uniform random positions, the step tuned to 50 %
  acceptance during burn-in only (then fixed); at least N moves between recorded samples and 20 N moves
  of burn-in, and at least four times the moves a random walk of that step needs to cover the electron spacing
  (up to ten times the minimum).
  Mobility is the fraction of recorded samples that moved.
  Experimental opt-in `score --heg-burnin-refresh` (issue #5): propose a whole configuration uniformly
  in the periodic cell between 50-move burn-in blocks, accept with the exact squared-amplitude ratio
  (uniform density cancels), and log attempts/acceptances separately. Gaussian step tuning and production
  sampling are unchanged; the default scoring protocol is unchanged. No forced chain replacement.
- Gates beyond the statistics: `madelung` (the verifier's xi against the hf.mjs formula at another
  splitting, 1e-10), `antisymmetry` (log psi + i pi after swapping two same-spin electrons) and `twist`
  (log psi + i k_s . A_k after moving one electron by a cell vector), 1e-6 on samples of the chains.
- Known state (`op_verify.py hf-check`): the plane-wave Slater determinant, scored by the verifier, gives
  QMBL's Hartree-Fock energy within 4 sigma, and its kinetic local energy is the constant sum k^2 / 2.
- Checked against independent codes on six cells (sc, bcc, fcc, rect 3x3x2, square, triangular):
  hf.mjs (xi and Hartree-Fock energies, `tests/test_continuum.py`), FermiNet's `pbc/ewald.py`
  (5e-15 absolute, `tests/xcheck_ferminet.json`), fvmc's Ewald sum (derived from PyQMC; 3e-9, the
  limit of its reciprocal cut, `tests/xcheck_fvmc.json`) and the verifier's own sum at a second
  splitting (1e-11).

## v1.9 (2026-11-11): the lattices of qrec-verifier, t-J, hydrogen in a Gaussian basis, impurity models

The public line and qrec-verifier (the QMBL record loops' own verifier) split after v1.7. The public line went on
with MPS files, framework adapters and the electron gas (its v1.8, above); qrec-verifier added the triangular lattice
(its v1.8), kagome, pyrochlore and shuriken (its v1.9), Shastry-Sutherland (its v1.10) and the transverse-field Ising
model (its v1.11). The version numbers collide; the merge is v1.9 of the public line. What came from where:

| part | from | where |
|---|---|---|
| MPS files, adapters, electron gas, statistics, scorecard | public line v1.7-v1.8, unchanged | `mps.py`, `external.py`, `continuum.py`, `stats.py`, `measure.py` |
| triangular L x L and 3 m^2 (C6v) clusters, stripe known state | qrec-verifier v1.8 | `hamiltonians.triangular_cluster`, `score.stripe_check` |
| kagome, pyrochlore (primitive and 16-site cubic cells), shuriken, configuration-pair known state | qrec-verifier v1.9 | `hamiltonians.frustrated_cluster`, `score.frustrated_check` |
| Shastry-Sutherland on the torus, Neel-pair known state | qrec-verifier v1.10 | `hamiltonians.shastry_dimers`, `score.shastry_check` |
| Shastry-Sutherland on the open square (setup B of arXiv:2309.10955) | new | `hamiltonians.shastry_dimers(L, "O")` |
| transverse-field Ising, ferromagnetic-pair known state, single-flip sampler | qrec-verifier v1.11 | `hamiltonians.tfising`, `score.tfising_check` |
| honeycomb L x M tori (Heisenberg, J1-J2) | new | `frustrated_cluster("honeycomb", ...)` |
| t-J (clusters, Hilbert space without double occupancy, operator, sampler) | new | `tj.py` |
| hydrogen chains in a Gaussian basis | new | `chem.py` |
| Anderson impurity models (VarBench's parameters, forkTPS's Kanamori form) | new | `impurity.py`, `instances/Impurity/HamParams/` (VarBench, Apache-2.0) |
| MPOs of every new spin lattice, of TFIsing and of t-J | new | `mps.py` (`spin_lattice`, channels `zz`, `tjhop`, `tjJ`) |

Not taken from qrec-verifier: its continuum hydrogen path (`molecule.py`, `molecular_score.py`, its v2.1, for the
`basis: none` instances) and the record loops' own bookkeeping. Comments ported from qrec-verifier are rewritten for
the public command line (`op_verify.py`).

One bond list per lattice: `hamiltonians.spin_lattice(inst)` returns the bonds and couplings of every Heisenberg-type
instance (square, rectangular, triangular, kagome, pyrochlore, shuriken, honeycomb, Shastry-Sutherland); the sampled
NetKet Hamiltonian, the spin sampler's exchange moves, the MPO and the exact diagonalisations of the tests are all
built from it. Square and Hubbard systems are unchanged bit for bit.

MPS route (`mps-score`): the new spin lattices, TFIsing and t-J are built as MPOs (checked against NetKet's operators
in `tests/test_mps.py`). Hydrogen in a Gaussian basis is contracted without an MPO (`mps_chem.py`, below). The impurity
models (spin-dependent complex hybridisation, Kanamori terms) are refused with that reason.

Gates of the new models (the statistics are unchanged):
- Hamiltonian identity: every new lattice or model reproduces QMBL's exact rows (1e-8 relative, or half a unit of the
  row's last printed decimal when it is printed to fewer digits) where a diagonalisation fits: NetKet's Lanczos up to
  about 24 sites, `tests/ed_sz.py` (matrix-free S^z-sector Lanczos on the verifier's bond lists) up to 32 spins,
  `tests/ed_tj.py` (matrix-free t-J Lanczos) up to about 2e8 states, `tests/dmrg_mpo.py` (DMRG on the verifier's own
  MPO) for long chains, pyscf's FCI for hydrogen. Where QMBL has no exact row, a small cluster of the same
  construction against an independent one: NetKet's lattices and operators (honeycomb, open Shastry-Sutherland,
  t-J matrix elements), pyscf's own FCI in canonical orbitals (hydrogen), TeNPy's independently built model on a
  truncated bath, forkTPS's atomic-limit test and full-size DMRG against VarBench's rows (three-band impurity
  models). The spin-orbit impurity models fail the last check (DMRG of the verifier's Hamiltonian goes below
  VarBench's converged energy) and are refused. The exact rows that are not reproduced
  (clusters beyond a plain S^z Lanczos) are listed in `COVERAGE.md`.
- Known state at full size (`op_verify.py neel-check`): a state whose energy follows in closed form from the geometry
  or the parameters: the stripe pair (triangular), configuration pairs (kagome, pyrochlore, shuriken, honeycomb), the
  Neel pair (Shastry-Sutherland), the ferromagnetic pair (TFIsing), and single configurations for t-J, hydrogen and
  impurity models (the diagonal of H, by the Slater-Condon rule from the integrals for hydrogen).
- Sector: t-J configurations never hold a doubly occupied site (constrained Hilbert space; the sampler only exchanges
  site occupations; the MPS sector gate counts doubly occupied sites). Hydrogen and impurity states are sampled at
  fixed (N_dn, N_up).
- Size: hydrogen is built with NetKet's operator up to 128 orbitals (n_orb^4 two-electron integrals); above, v1.10
  factorises the integrals (below). Continuous-space hydrogen (`basis: none`) is scored by v1.10's molecule.py.
- Units and per-site divisors (DATA.md): Pauli totals for spin models (TFIsing per site E / N), units of t for t-J
  (E / N), hartree per atom with the nuclear repulsion for hydrogen, totals for impurity models (divisor 1).

## v1.10 (2026-11-11): spin-orbit impurity models, hydrogen in continuous space and in large Gaussian bases

What came from where:

| part | from | where |
|---|---|---|
| hydrogen in continuous space (`basis: none`): geometry, Coulomb sums, the RHF known state, sampler settings | qrec-verifier v2.1 (`molecule.py`, `molecular_score.py`), rewritten on the public line's continuous-space interface | `molecule.py` |
| kinetic energy for hydrogen (forward Laplacian) | public line v1.8 (`continuum.py`'s vendored fwdlap) | `molecule.kinetic_parts_fn` |
| spin-orbit impurity models: forkTPS's Kanamori roles, total-N space | new (forkTPS's `AIM_SpinOrbit.cpp`) | `impurity.roles`, `impurity.build_from_params` |
| particle moves between the spin blocks | new | `score.particle_move_rule` (total-N spaces only) |
| hydrogen above 128 orbitals: Cholesky integrals, determinant kernel, `det:` states | new | `chem_large.py`, `external._load_det` |
| symmetry-resolved Lanczos for the big exact rows | new | `tests/ed_sym.py` |

Spin-orbit impurity models (TB-DMFT-SOC). forkTPS orders the six impurity sites ud_0[0], ud_1[0], ud_1[1], ud_0[1],
ud_1[2], ud_0[2] and writes the Kanamori interaction by site position (odd "up", even "down"), so orbital 0 has its
blocks' roles swapped relative to orbitals 1 and 2. v1.9 wrote ud_1 as "up" for every orbital; that Hamiltonian's DMRG
went below VarBench's converged forkTPS rows and the models were refused. With forkTPS's roles the spin-flip and pair-
hopping terms between orbital 0 and orbitals 1, 2 move electrons between the blocks: only the total N is conserved,
the Hilbert space is the total-N space, and the sampler adds moves of one electron between any two spin-orbitals.
Gate: full-size DMRG (TeNPy, independently built) of TB-DMFT-SOC_9 lands 4.2e-7 above VarBench's lowest row (3.7e-9
relative; TB-DMFT_9: 8.7e-7 above); the conjugate hybridisation convention falls 1.0e-3 below, so the check
discriminates. Truncated bath: ED of the verifier's operator = TeNPy DMRG to 6e-14.

Hydrogen in continuous space. Same contract as the electron gas (a state of electron positions, the verifier's own
local energy, Metropolis sampler, statistics, scorecard). Gates on every score: Coulomb sums against pyscf's
point-charge sum (independent code), forward Laplacian against jax.hessian, the Laplacian and gradient kinetic
estimators against each other (integration by parts), antisymmetry, decay far out. References in the tests: the
hydrogen atom's exact state (E_loc = -1/2 at every point, sigma 0), the two-electron FCI wave function of H2 in
cc-pVDZ (scores pyscf's FCI energy, above the exact H2 energy of Pachucki 2010), RHF determinants (score pyscf's
RHF energies, above the sources' near-exact rows). Periodic cells are refused (no QMBL instance has one).

Hydrogen above 128 orbitals. The Hamiltonian is unchanged (chem.py's Loewdin orbitals); the two-electron integrals are
stored as a pivoted Cholesky decomposition of pyscf's AO integrals (residual diagonal below 1e-10) transformed to the
Loewdin orbitals. Determinant states are scored with the verifier's kernel (mixed Green's function and Wick's theorem,
exact for a determinant); general states are not (about 10^6 connected configurations per sample). Gates: up to 128
orbitals the Cholesky integrals equal pyscf's (5e-9), the kernel equals NetKet's generic estimator with the dense
operator and the verifier's own Slater-Condon engine (`chem_large.connected`) equals NetKet's get_conn; above,
pyscf's RHF energy is reproduced exactly by the determinant's density-matrix energy and by Monte Carlo of the kernel,
<H> of a random CI vector in an active space equals pyscf's direct_spin1 contraction with pyscf's own integrals, and
every score checks the kernel against `connected` on one sample (up to 1e6 connected configurations). The hop graph
of the hydrogen sampler is now complete (v1.9 linked orbitals with |h_ab| > 1e-6, which leaves sigma and pi orbitals
of a chain unconnected: a chain starting with an electron where a sigma determinant vanishes could not leave).
Refused: Cholesky vectors above 64 GB (above 850 orbitals) and nearly singular overlaps.

Big exact rows. `tests/ed_sym.py` diagonalises the trivial sector of the full automorphism group of the verifier's
bond list times the spin flip, or the sector of any real 1D character of that group (`--character K FLIP`; the
dimer-singlet character of the Shastry-Sutherland torus is one of them, `--dimer-sector`); TFIsing (no U(1)) over
all 2^n configurations, where the trivial sector holds the ground state (stoquastic). The lowest energy of a sector is
an upper bound; equality with a row to 1e-8 reproduces it. Checked on 16-site rows and on a 12-site ring (every real
sector against brute-force projection, 3e-14). Reproduced: Heisenberg triangular 36 P, TFIsing square 36 P (h = 3)
and the Shastry-Sutherland square 36 P rows listed in COVERAGE.md (1e-14 to 3e-11). Not attempted: the 48-site rows
(triangular, kagome-4x4), whose sectors hold about 3e10 states (triangular, |G| = 1152) and 6e10 (kagome); the 36-site matrix alone takes about 7 GB per 6e7 states.

## v1.11 (2026-12-09): checks against states built to score below their true energy

The gates up to v1.10 catch honest mistakes. v1.11 asks what a state built to cheat could do and closes four ways,
each with a test state that scored or would have scored with v1.10 and fails now (`tests/test_continuum.py` and
`tests/test_score.py`, names starting `test_v111_`):

| way | v1.10 | v1.11 |
|---|---|---|
| local-energy kernel that is right only where it is checked | kernel called on its own for the first and last 32 samples | the values the measurement used, taken out of the full batch at positions the verifier draws: 32 in the first block, 4 in every later one; also NetKet's values when there is no kernel (`score.KERNEL_CHECK`) |
| state that answers differently over time (counter, noise, drifting cache) | `logpsi-check` on 16 configurations, by the entrant | `repeat`: log psi of up to 64 earlier samples asked again inside later batches, relative 1e-8 (`score.REPEAT_CHECK`; lattice and electron gas) |
| electron gas: antisymmetric in one pair only | one swap per spin | every adjacent same-spin pair (they generate all permutations) and four random pairs per spin, as `molecule.py` |
| continuous space: psi with a jump (a sign change where \|psi\| is not zero) | none: the local energy misses the infinite kinetic energy on the jump; a constant magnitude times the sign of the sorting permutation passes antisymmetry and twist and scores the bosonic energy (HEG3D sc_14 rs 1: below Hartree-Fock by more than 0.5 hartree per electron) | `continuity`: psi / max\|psi\| along straight paths of one electron (a full period along a cell diagonal; through the molecule for hydrogen), the 16 steepest of 1024 steps halved 30 times; the change left must be below 1e-6 |
| electron gas: psi with a kink on a surface | none | `kinetic_estimators` (integration by parts), as `molecule.py`: a kink puts a surface delta in the Laplacian that no sample sees, while the gradient estimator is exact |

Sampling a region the chains never reach was left to the existing rule: an energy below a projected or
extrapolated reference gets a second measurement with a different sampler before any public claim. v1.13 adds a
gate for it in continuous space, since a second local sampler misses the same region.

## v1.12 (2026-12-11): the submitted code in a child process; the second measurement

**Isolation** (`qrec_verify/isolate.py`). Up to v1.11 a state's Python file was imported into the scorer's own
process: it ran with the scorer's memory, so at import it could replace the scorer's functions or write a score
file of its own. Since v1.12 no submitted code runs in the scorer:

- flax and JAX states, and a flax state's local-energy kernel: a child process imports the state and hands back
  its log psi as a `jax.export` artefact (StableHLO with a symbolic batch dimension; for continuous space with
  derivatives to second order). The scorer checks the artefact (only JAX's stable custom calls, so no host
  callback, which would run Python; one device; the scorer's platform), reads the variables from the parameter
  file itself (msgpack or npz, never pickle; they must equal the child's) and evaluates the compiled function.
  The state hash is the same as before, so v1.11 and v1.12 measurements of one state combine.
- PyTorch, plain Python and C states: the child serves log psi over a pipe, as Julia states already did.
- The child runs in its own user, mount, network and PID namespaces (`unshare -rmnpf`, no root): the scorer's
  working directory, the score's directory, the instance file, the state's files and the verifier with its Python
  environment are read-only to it, it has no network and sees no process of the scorer, and every process it
  starts ends with it. Inside QMBL: Open Problems' re-measurement it runs within `maintainer/jail.sh`.

Exported functions have no forward-mode derivatives, so the kinetic energy of a submitted continuous-space state is
the trace of its Hessian by reverse mode over reverse mode (`revrev`, column by column, no vmap); the verifier's
own states keep the forward Laplacian. `tests/test_isolation.py`: a state whose module, at import, replaces the
scorer's `evaluate` and writes a forged score file, a file next to the instance and a file into the verifier
changes nothing (the same state loaded in the scorer's process does change the score, so the test would see the
attack); the exported function equals the state in log psi, full-sum energy and state hash.

**Second measurement** (`op_verify.py score --second`): another sampler and another local-energy code, for the
claim rule below a projected or extrapolated energy (Decision):

| family | first measurement | second measurement |
|---|---|---|
| spins | parallel tempering over exchanges on the J1 and J2 bonds (and graph distance 2), 256 chains x 16 replicas; NetKet's local estimator | Metropolis exchanges on the J1 and J2 bonds only, no tempering, 1024 chains, a sample every 4 sweeps, every sweep with `--plain`; movement is counted on every sweep, and the frozen-chain test covers the last quarter, 64 sweeps instead of 16 (single flips for the transverse-field Ising model); the verifier's own estimator over the connected elements (`score.own_local_energy_fn`) |
| fermions | nearest-neighbour hops and site exchanges 3:1, 64 chains with NetKet's estimator or the state's kernel | hops up to graph distance 2 and site exchanges 1:1, 128 chains. The score records any distance fallback and the chosen estimator. |
| t-J | bond and random site exchanges 3:1, 64 chains | same rules at 1:1, 128 chains. Unless `--plain` is used, the estimator reuses the sampled amplitude for the diagonal and skips exactly zero matrix elements. Each block checks energies and the Hermitian control independently. |
| electron gas, hydrogen | all-electron Gaussian moves; Laplacian by reverse over reverse (forward Laplacian for the verifier's own states) | one-electron Gaussian moves, N times the burn-in moves (a move moves 1/N of the electrons); -1/2 lap psi / psi by central differences of psi itself, step 1e-4 of the electron spacing (1e-4 bohr for hydrogen), from log psi values alone (jax.hessian for the verifier's own states) |

Differences of psi rather than of the gradient of log psi: psi is smooth through its nodes, log psi is not, so the
difference error stays finite in the |psi|^2-weighted mean (differences of the gradient failed the
kinetic-estimators gate on a Slater-Jastrow state). The card records `variant`; `combine` records the variants
and sets `second_sampler` and `claim_ready` (verified, and a second measurement wherever the energy lies below a
projected or extrapolated one). `tests/test_second.py`: each family's second measurement against the full sum or
the first.

## v1.13 (2026-12-16): the samples carry the weight of |psi|^2

A state can put almost all of |psi|^2 where a local sampler never goes. A submitter found it in their own
electron-gas states (QMBL: Open Problems PRs #15-#22, withdrawn): a Jastrow term +w sum |F_i|^2 grows without limit
as electrons crowd together, the chains stay on spread-out configurations of negligible weight, and the energy
they measure is far below the state's true one. Both samplers of v1.12 move electrons locally, so both miss it.

`compression` (`continuum.compression_gate`; electron gas and hydrogen in continuous space): for a one-to-one map
T with constant Jacobian J, R = |psi(T x)|^2 J / |psi(x)|^2 has mean at most 1 under |psi|^2, so
P(log R >= b) <= e^-b. The maps: all electrons squeezed towards the cell centre (in fractional coordinates;
towards the centre of the nuclei for hydrogen) by c = 0.98, 0.9, 0.7, 0.5, J = c^(N dim); one electron moved
towards another (nearest image) by c = 0.5, 0.1 for 8 random pairs (N >= 2), J = c^dim. On 32 samples spread over the
measurement of each chain, the gate fails when, for any map and b = 2, 5, 10, the mean over chains of the fraction
with log R >= b exceeds e^-b by more than the Hoeffding margin sqrt(log(60 / 1e-6) / (2 n_chains)) (the chains are
independent), or when one sample has log R above log(maps x samples) + 20. A sampler that draws from |psi|^2 fails
with probability below 1e-6 + e^-20. The gate sees only what one of its maps reaches: a weight hidden elsewhere
(a cluster of three away from both others, a region of the spin or particle sectors) needs a map of its own.
`tests/test_continuum.py`, `test_v113_`: no false alarm on exact samples of a Gaussian and of a constant psi; the
Slater determinant times exp(2 sum 1/r_ij) fails on spread-out samples, the determinant alone passes.

## v1.14 (2026-12-17): derivatives the state defines; narrow steps

Two more ways for a continuous-space state to score below its true energy, each with a test state
(`tests/test_continuum.py`, `test_v114_`):

| way | v1.13 | v1.14 |
|---|---|---|
| derivatives the state defines: log psi through a `jax.custom_jvp` whose tangent is zero (or anything else). The values are right, so the sampler and every value-based gate see the true state; automatic differentiation sees what the state says. An exported state (v1.12) carries the rule: for the plane-wave determinant at HEG3D sc_14 rs 1, reverse over reverse gives a kinetic energy of 0 and finite differences 1.1209 hartree per electron | the first measurement's Laplacian is automatic differentiation; `kinetic_estimators` compares two estimators that both use it (both 0), so every gate passes and the state scores its potential energy, about 1 hartree per electron below Hartree-Fock; the hydrogen gate `kinetic_paths` compared two automatic-differentiation Laplacians on 8 samples | `kinetic_paths` on every continuous-space measurement: the measurement's Laplacian against finite differences of psi itself (`fdpsi`, values only), relative 1e-5 per sample, on 256 samples spread over the chains and the measurement (`molecule.paths_methods`); a second measurement, which takes `fdpsi`, checks it against the automatic-differentiation one |
| a smooth step in psi much narrower than the electron spacing: it holds a kinetic energy of order (height)^2 / width that the sampler seldom lands on | `continuity` passes it (the change left after 30 halvings is small for any smooth psi) | `gradient`: on the same paths and brackets, the slope of psi / max\|psi\| at the last halving where the bracket is at least 1e-6 of the electron spacing wide (narrower, rounding of psi dominates), times the spacing (1 bohr for hydrogen), must stay below 1e3. A factor of each electron stepping from 0.5 to 1.5 over 2e-5 of the cell fails; the same step at width 0.05 of the cell, plane-wave determinants and Slater-Jastrow states pass |

## v1.14.1 (2026-12-19): kinetic_paths, two rules

v1.14 asked 1e-5 relative on each of the 256 samples. On the 45 electron-gas entries of Open Problems PRs #2 and #7
(2026-12-17) three real states failed at 1.7e-5 to 2.4e-5 (HEG2D square_26 rs 1, HEG3D sc_14 rs 3 and rs 4): finite
differences of psi lose digits on samples near a node. The means of the two Laplacians differed by at most 1.4e-4 of
the measurement's error bar on all 45. The rule on each sample is relative to max(1, |T|), so at low density, where
the total kinetic energy is far below 1 hartree, it also let a shift of 1e-5 hartree on every sample through (0.3
error bars per electron at HEG3D sc_14 rs 90). Now two rules:

- each sample within 1e-3 relative (40 times the largest seen on a real state);
- the two means within 0.1 of the measurement's error bar on the total energy, plus 1e-6 of max(1, |T|) for states
  with an error bar of 0.

`test_v1141_`: tangents scaled by 0.996 at HEG3D sc_14 rs 30, on samples of |psi|^2, pass the rule on each sample
(largest 6.2e-4) and fail the rule on the mean against a full measurement's error bar (gap 1.35e-5, limit 5.5e-6);
the determinant with its own derivatives passes both (2.9e-9, 1.4e-11).

## v1.14.2 (2026-12-22): --chunk-size in continuous space

`op_verify.py score --chunk-size` now also sets how many configurations the electron-gas and hydrogen scorers
evaluate at once (local energies; the kinetic_paths gate takes at most 64). It was fixed at 64 there, which a state
whose own derivative is large per configuration cannot fit on one card (Open Problems #152, HEG2D square_90: 165 GB
for 64 configurations on a 96 GB H100). Energies do not depend on it.

## v1.14.3 (2026-12-23): progress file

`op_verify.py score --progress FILE`: every sampler (lattice, electron gas, hydrogen) rewrites FILE after each block
with "<samples> <budget> <seconds>". open-problems maintainer/remeasure.sh reads it to stop a measurement that records no
sample in 2 h, or whose rate projects more than 48 h for the budget (Open Problems #109: 24 h of XLA compilation, no
sample). The measurement does not depend on it.

## Research fork (2026-12-31): one evaluation for many directions of the Laplacian

An exported state has no forward mode, so since v1.12 its Laplacian is taken by reverse over reverse, one coordinate after
another, and every one evaluates log psi and its gradient again. The child now also exports the second derivatives itself:
(variables, x, k directions t) to sum t H t and the gradient, forward over reverse, with everything the directions share
evaluated once. The scorer passes the unit vectors, k at a time (32, fewer from 396 coordinates on, for the memory).

What it means for trust: nothing new. Both derivatives of the first export come from the child as well and carry whatever
rules the state defines. The check on them is `kinetic_paths`, finite differences of psi, and it is unchanged. Before a run
the two exports are compared at two or three random configurations, with another random direction in every place and each
component of the gradient (limit 1e-9), which catches a compiler or export fault. The card and `kinetic_paths` name the route.

It must never cost a state that loads without it. The child sends the first export and the numbers before it starts on the
second. If it then dies, runs out of memory or needs more than ten minutes, if one configuration would take more than 40 %
of the free memory, or if the two differ, the first export is used and the scorecard says why (`isolation.shared_derivatives`). What stays the scorer's own risk is its
compiler, as with the first export: an abort in there, for lack of memory while it compiles, ends the run.
The audit wants that record exactly where the plan has it. `--plain` leaves the second export out.

Measured on 4 cores, seconds per configuration with four at a time: 130 electrons, plain form 1.50 against 2.75. Per
coordinate with two at a time: the same cell with electrons that move in rounds 47 ms against 86, 2D with 90 and 114
electrons 11 against 29 and 9 against 24, 2D with 58 electrons (116 coordinates) 5.7 against 3.9. So it starts at 150
coordinates.

## lower-check 1 (2026-12-25): certified lower bounds

`op_verify.py lower-check` (`qrec_verify/lower/`, `LOWER_BOUNDS.md`) is a path of its own: a declarative certificate, a
registry of checkers kept in this repository, exact arithmetic, one JSON result. The first checker, `lattice-cluster`,
proves cluster bounds for the Heisenberg-type models and Hubbard on the verifier's own bond lists. It has its own version
string; the scorer's version, `score`, `mps-score`, `combine` and their outputs are unchanged.

## Research fork (2026-12-31): the spin order at the end of every electron-gas score with both spins

The moves carry electrons, so which spins are neighbours changes only by electrons walking past each other. In a dilute gas
that can outlast the warm-up. The chains then agree with each other, R-hat and the drift tests see a slow or no change, and
the energy belongs to spins that still remember the start. Six entries of one state form (Open Problems #550, #564, #565,
#576, #577, #626) were 2.5 to 38 microhartree per electron too low for this reason, in short runs of our own.

`qrec_verify/heg_spins.py` runs after the measurement, on both samplers. One copy of the last sample of each of the 128
chains goes on with exchanges of a random up and a random down electron, accepted with the ratio of |psi|^2, and one move
of all electrons after each. The proposal is symmetric and the step is the measurement's own, fixed at the end of its warm-up
(over sqrt(N) if that moved one electron at a time), so |psi|^2 stays as it is, and with it every average, if the samples
followed it. A step tuned on the samples themselves would tie the chains together. Each chain gives one difference between the
second half of its copy and its recorded samples, for three quantities: opposite minus same spin pairs within 2 rs, the
structure factor of the spin density at the shortest waves, log|psi|. The chains are independent, so the mean difference
over its standard error follows Student's t with 127 degrees of freedom.

| Verdict | Rule | Effect |
|---|---|---|
| settled | no \|t\| of 3.3 or more | gate `spin_order` passes |
| one spin | polarized gas | gate passes |
| borderline | 3.3 to 5 after three times as many exchanges | warning |
| not settled | \|t\| of 5 or more. By chance less than once in 50,000 runs, counting three quantities and three looks | gate fails, the score is not qualified, the pair fails |
| not decided | fewer accepted exchanges per chain than half of the rarer spin | warning |
| not run | an error in the check itself. Nothing else in a score looks at the spins | gate fails |

Length: 4 exchanges tried per electron and chain, at least 400, up to three times that while the result is borderline or
too few were accepted. With a compiled kernel log|psi| comes from it, the state is asked again on 16 final copies, and the
card estimates the shift of the energy (`energy_change_per_electron`). That estimate is no gate.

Limits. It tests whether samples have settled among the orders that exchanges reach. An order behind a barrier for both
kinds of move stays unseen, and "settled" is no proof. In a crystal of alternating spins nearly all exchanges are refused,
which gives "not decided" and not a pass. The check draws its own random numbers after the last sample: energy, error bar
and the other gates are the same bit for bit.

The audit of a pair works the verdict out again from the numbers on the card, and does the same for the kernel's comparisons. That
finds a card that is truncated, mixed or from other code. It can't find one that somebody made up with care: whoever wants to
be sure of a measurement repeats it.

Tests (`tests/test_heg_spins.py`): chains started from a wrong spin order fail, chains started right pass, a model with
frozen spins is not decided, a kernel that drifts is caught and the state takes over.

It was also run on the last positions of all 54 published fcc fluids of the rounds form with both spins (with a step tuned
on copies of the chains, because those runs' own steps were not kept). Their settled spin
order is known from chains started from two opposite orders (Open Problems, 2026-12-30):

| states | verdict |
|---|---|
| the six with a wrong energy | all "not settled": #550 12.9, #564 17.8, #565 5.9, #576 23.2, #577 17.9, #626 11.6 standard errors |
| 43 with a right energy | "settled", the largest at 3.2 |
| #546, right energy | "borderline", 3.8. Neighbours 34, then 28 +- 2 (two-start chains: 28 and 29) |
| #547, #569, #570, #574, right energies | "not settled", 5.2 to 6.6. Neighbours 25, -2, -1, -19, then 14, -14, -10, -30 +- 3 (two-start chains: 13 to 15, -15, -12, -30) |

So these five warnings are real as well: the short runs had not settled, and it moved their energies by less than three
standard errors. The check judges the samples and not the size of the damage. A right energy can therefore fail. The remedy
is a longer warm-up and never a wider limit.

## Research fork (2026-12-31): spin exchanges in the electron-gas samplers

The first full score of a state of the rounds form (HEG3D fcc 130, 65 of each spin, rs 50, seed 1091231846) failed: Geweke z
+3.67, though the energy agrees with two earlier ones and every gate on the state passes. Chains from random starts show why.
Opposite minus same spin neighbours within 2 rs, 128 chains, mean +- 1.8 without and +- 0.8 with an exchange after every move:

| moves | 1,400 | 2,600 | 5,000 | 7,400 | 11,000 | 15,800 | settled |
|---|---:|---:|---:|---:|---:|---:|---:|
| moves only | 13 | 17 | 23 | 25 | 31 | 33 | 37 |
| with exchanges | 36 | 37 | 37 | 37 | 37 | 37 | 37 |

An exchange of a random up and a random down electron has a symmetric proposal, so accepting it with the ratio of |psi|^2
leaves |psi|^2 invariant, like the moves, and any sequence of the two does. The warm-up takes one for each move of all
electrons (one for N moves of one electron), the measurement 16 between two samples. Random numbers for them come from a
stream of their own. They cost an evaluation of log|psi| each: twice the warm-up and an eighth more between two samples of 130
electrons, a fifth more in all for the first measurement of that entry.

From settled starts, 128 chains, 160 samples each:

| exchanges between samples | correlation time of the energy, in samples | of the neighbours | energy, microhartree per electron |
|---:|---:|---:|---:|
| 0 | 3.34 +- 0.42 | 38 +- 5 | -14478.05 +- 0.29 |
| 16 | 1.52 +- 0.19 | 8 +- 1 | -14478.46 +- 0.19 |

With exchanges the pair that had failed passed (seeds 1880363008 and 2188701707): Geweke, spin order and all physics gates
pass in both runs. Warnings are left for R-hat (1.012 and 1.013), a few chains at a higher log|psi|, and in the first run the tails.

Both samplers exchange, so an order that neither moves nor exchanges reach stays unseen by both. The `spin_order` check
still runs at the end.

Tests (`tests/test_heg_spins.py`): from random spins exchanges reach the exact averages of a model with 12,870 spin
arrangements, and exact samples stay exact. A score of the plane-wave determinant has the energy of the formula in both measurements.
Compiled and ordinary code take the same exchanges. The tries of a card have to be exactly those that its warm-up and
samples need, and only where the plan has them. With electrons that never move, exchanges don't raise the mobility.

## Research fork (2026-12-29): crowded starts at the end of every electron-gas score

A term that grows with the square of the local density, such as a three-electron factor without a limit, can give a tight
cluster a larger |psi|^2 than any ordinary configuration. The chains start from uniform positions and rarely meet it, and
the compression maps shrink too many electrons at once. The first state of Open Problems #158 (HEG2D square_114, rs 50)
hid most of its weight that way.

`qrec_verify/heg_crowding.py` runs after the measurement, on both samplers. 128 recorded samples each get one cluster of
4 to N electrons, squeezed to 0.6, 0.4, 0.25 or 0.12 of its size. Each becomes a Metropolis chain in |psi|^2 with a step
of its own. The number of moves is 5 % of the measurement's, at least 1,000 and at most 50 per electron (4,000 for small
cells). "Ordinary" is the median of the recorded log|psi| and 8 robust standard deviations around it.

| Verdict | Rule | Effect |
|---|---|---|
| clear | clusters dissolve, or stay at a log\|psi\| below the ordinary range | gate `crowded_starts` passes |
| borderline | a chain stays crowded at an ordinary log\|psi\| after four times the moves | warning |
| hidden weight | a chain is above the ordinary range in the second half of its moves | gate fails, the score is not qualified, the pair fails |
| not run | skipped with `--no-heg-crowding`, fewer than three electrons, or an error in the check itself | warning |

Why an ordinary log|psi| is only a warning: k electrons in a cluster squeezed to a fraction f have about
dim (k - 1) ln(1/f) less room, so at equal density the region holds next to no weight.

The check draws its own random numbers after the last sample. Energy, error bar and the other gates are the same bit for bit
with and without it. It compares densities. It does not integrate the weight of a region, and "clear" does not prove that
no other region exists.

## Research fork (2026-12-30): phonons and bosons (`qrec_verify/bosons.py`)

- **Cutoff.** The boson space is infinite. The verifier projects onto at most 127 bosons on a site (P) in the sampler and in the
  local energy, so it measures <P psi|H|P psi> / <P psi|P psi>, an upper bound for any psi. A declared cutoff with a check
  that psi vanishes above it is not needed. The dangerous mix is P in the sampler only: <P psi|H|psi> / <P psi|P psi> has no bound.
- **Two codes.** The generic estimator, which checks the energies of every block, takes its matrix elements from loops over the
  formulas for these models, not from the compiled operator. The tests compare both with an exact diagonalisation built
  from Kronecker products.
- **Start.** Random electrons with Poisson phonons around (g n / w)^2. psi may vanish there, for example for a product of tiles with
  fixed electron numbers, so a chain takes the first of twelve starts where psi is finite.
- **Second sampler.** With equal chances for all pairs of sites, a charge order 2020 / 0202 on 8 sites flipped too rarely (R-hat 1.5 on
  it after 256 sweeps), and a 32-site state failed the R-hat gate with the right energy. Pairs are now chosen as 1 / distance and a
  window of sites can turn by one with all it holds (R-hat 1.05).
- **Open.** Weight that no chain reaches stays unseen, as for the other fermion models: there is no tempering here.
- **Matrix product states** (`qrec_verify/mps_bosons.py`, 2026-12-31). Zero above the cutoff of its tensors, a state needs no projector: <psi|H|psi> is
  exact with a cut H. <psi|H^2|psi> is not, it misses g^2 n^2 (M + 1) of the weight at the cutoff M. One empty level per tensor repairs it.
  The samples use the compiled operator, so an error in the matrix product operator or in the signs of the electrons shows as disagreement
  (tested with both).

## Research fork (2026-12-30): atoms and molecules (`qrec_verify/atoms.py`)

- **Shared code.** Potential, kinetic energies, chains and gates are molecule.py's, which hydrogen uses. `collect` takes an optional
  proposal and `compression_gate` optional anchor points. Hydrogen's samples and energies are bit for bit as before (tested).
- **Moves.** One Gaussian width is poor from Z = 3 on. All-electron moves use sigma(r) = step * scale(r) with the Hastings
  ratio prod (sigma / sigma')^3 exp(...). One-electron moves are symmetric: the width is log-uniform between the tuned one
  and 1 / (1 + Z) of it, so the two measurements share no rule. A test moves both through a known density.
- **Floor.** Drop the electron repulsion (positive). The field of the nuclei is the average, with weights Z_I / Z, of atoms of
  charge Z centred on each nucleus, and the sum of the N lowest levels is concave in the Hamiltonian (Ky Fan), so it is
  at least that of one atom of charge Z, plus the nuclear repulsion.
- **Anchors.** The first version pulled electrons to 1e-3 bohr of a nucleus and passed a well of width 1e-5 bohr. The maps now go
  down to 1e-8 bohr. The second version drew the electrons that are moved from all of them and used at most eight nuclei: with
  both draws from one spin (4 to 20 of 40 seeds in small atoms) weight hidden by the other spin passed, and so did any at the
  ninth nucleus or later (20 molecules have more than eight). Now every nucleus gets one electron of each spin, and the squeezed pairs
  take the three combinations of spins in turn. Hydrogen in space, which had no such maps, uses them as well. Two gaps were left.
  Weight that needs two electrons at the nucleus at once is reached by no single electron (He: log R = 77 for both, below the limit
  for each), so two go there together as well, and the closest two go to each other down to 1e-8. And a drawn electron may come from
  the far end of a stretched chain, where the empty place it leaves costs more than the hidden weight gives (ten atoms 10 bohr
  apart). So the nearest electron of the spin moves. The map stays one to one with J = c^3 because the nearest one is still the
  nearest after it came closer; for the closest two, samples where that fails are left out, which only lowers the mean of R.
- **Open.** Weight that needs three or more electrons in one narrow spot, or in a region of space no map leads to, away from nuclei and from other electrons, stays unseen.

## Research fork (2026-12-30): hydrogen solids (`qrec_verify/solids.py`)

- **Shared code.** `Solid` is an electron-gas cell with protons. `continuum.collect` asks the cell for its Coulomb energy and its
  finite-difference step, and the electron gas's own results stay bit for bit the same (compared on a 2D and a 3D cell).
- **Neutral cell.** Electrons, protons and the attraction each carry a background term. The three cancel, so no background enters.
- **Closed form.** A determinant of plain plane waves has uniform density and does not see the protons, so its energy is the
  electron gas's Hartree-Fock energy plus the proton lattice's. Mixed plane waves test the attraction through the Slater rules.
- **Floor.** Charges spread over spheres of radius a have a positive total energy with their self energies. Spreading lowers equal
  charges' repulsion and changes electron and proton only within 2 a, where the remaining attraction has a lowest Neumann
  level e(a) in a ball. So E >= N (e(a) - 1 / a), with the balls apart.
- **Anchors on a torus.** The maps that pull an electron to a proton use its nearest image and only shrink, so they stay one to one.
- **Open.** Weight that no map or crowded start leads to stays unseen, as for the electron gas.

## Research fork (2026-12-30): spin chains and two clusters

- Every new lattice goes through `hamiltonians.spin_lattice`, so the sampled Hamiltonian and the matrix product operator use the
  same bonds. Hubbard's chain is an n x 1 strip with an open second axis, as for the Ising chain.
- The 576-site kagome torus is one more entry of FRUSTRATED with a 36-site cell. Tests place each site on the infinite kagome
  lattice and count bonds by brute force over images. The XC cylinder is counted the same way.
- The chain is compared with a matrix from bit patterns, and at J2 = 1/2 with the exact dimer state.

## Research fork (2026-12-30): pseudopotentials (`qrec_verify/ecp.py`)

- **No locality approximation.** The projector is an integral over a sphere. A quadrature rule turned uniformly at random has the integral
  as its mean for every psi, so the local energy is unbiased, at the price of noise where psi has angular momentum above the rule's
  degree (5 and 7).
- **Turns from a hash.** They depend on the bits of the configuration and on the seed, so energies can be repeated and a state cannot
  know them in advance.
- **Cost.** Pairs of an electron and a core are sorted by the size of their term, and blocks below 1e-10 hartree are skipped.
- **Core polarization.** Part of the local potential, since eCEPP's cutoff is the same for all angular momenta. It couples electrons, so the
  floor bounds the square of the summed fields by the number of fields times the sum of their squares.
- **Which nuclei.** The row's `variant` text is matched as a whole and the cores must add up to `core_electrons`. Any other
  wording is refused.

## Research fork (2026-12-31): own orbitals in a large basis (`chem.own_integrals`)

- For m orbitals the result has m^4 / 8 numbers and the half-transformed integrals m^2 n^2 / 4. The new route never holds the latter. It
  is compared with pyscf's transformation to 1e-10 and takes over from 600 functions on, so results below stay as they were.
- The saved file is named by a hash of the nuclei, the basis functions, the orbitals and the code, and carries a checksum. It is a cache of
  the verifier's own machine: whoever can write there can also change the verifier.

## Research fork (2026-12-30): atoms and molecules in a Gaussian basis

- **Open shells.** NetKet's `from_pyscf_molecule` puts pyscf's (N_up, N_dn) into a space whose order is (down, up). With unequal
  numbers the operator is therefore built from pyscf's transformed integrals, the route of a state's own orbitals.
- **Basis files.** pyscf's loader returns every line of a file for an element that is not in it, which gives a wrong Hamiltonian without
  an error. The verifier picks an element's lines itself and refuses an element without any. The files are part of the source digest.

## Open: ways not closed yet

- **Weight the compression maps do not reach** (v1.13 sees only what its maps reach). Continuous space: for the
  electron gas the research fork starts chains in crowded configurations at the end of every score (above). A region
  that no squeezed cluster leads to stays open, and so do hydrogen and quantum dots; a general check is tempering in
  \|psi\|^(2 beta), whose chains at beta near 0 cover the whole cell. Lattices: weight in configurations the moves
  rarely connect (fermions and t-J have no tempering in the first measurement); the compression gate's Markov test
  with bijections of the lattice (random site swaps, translations, a global spin flip).
- **Error bars that are too small**: autocorrelation longer than the blocks (HEG3D sc_14 rs 70 needed a fourth
  measurement, 2026-12-15) and local energies of infinite variance. Checks: the blocking error has reached its
  plateau, split R-hat as a fail and not only a warning, the tail shape and the sensitivity to individual observations and chains.

## Input to the statistics

Arrays shaped `(n_chains, n_steps)` in sampling order, after the declared burn-in:
- `e_loc` contains the total local energies. For real arrays, `e_loc_imag` can carry a separate imaginary part.
- `logabs`: log|psi| of each sample (optional, for mode coverage and R-hat on the state itself);
- `acc`: acceptance rate per chain per block (optional).

The score and its standard error use the real part of the local energy. For a Hermitian Hamiltonian
the expected imaginary part is zero. The reported `variance_total` adds the mean squared imaginary part
to the sample variance of the real part used for the V-score. `sampled_squared_residual` uses the
empirical mean square for both terms. Neither quantity can recover residual weight outside the
wave function's support. A `constant_real` gate means only that the observed real range is at most
1e-10 times the larger of one and the magnitude of the mean. This gives a zero real-part variance
and error bar while retaining the imaginary check, chain mobility, mode coverage and R-hat for
a varying log amplitude. The exact MPS contraction has its own variance calculation.

## Gates

| gate | quantity | pass | warn | fail |
|---|---|---|---|---|
| chains | number of independent chains M | M >= 32 | 16 <= M < 32 | M < 16 |
| mixing | rank-normalised split R-hat, bulk and folded, on e_loc and log|psi| (Vehtari et al. 2021) | <= 1.01 | <= 1.05 | > 1.05 |
| mixing | ESS bulk / ESS tail of e_loc (Geyer initial monotone sequence, chains combined as in Stan) | >= 1e4 / >= 1e3 | lower | |
| mobility | fraction of consecutive samples (one sweep apart) that changed, per chain and block; chains frozen in the last quarter; last-quarter / first-quarter ratio | > 0.005, no frozen chain, ratio >= 0.5 | ratio < 0.5 | frozen chain or mean <= 0.005 |
| modes | chains whose median log|psi| sits Delta above the median of chain medians: weight = fraction x exp(2 Delta) | weight <= 0.05 | weight > 0.05 | weight > 0.05 and Delta >= 5 |
| thermalisation | Geweke z (first 10 % vs last 50 %), halves z, MSER-5 cut and cut z | short cut and no drift | paired drift or cut >= 10 % | absolute Geweke or halves z >= 3, or absolute cut z >= 3 with cut >= 10 % |
| imaginary mean | mean imaginary energy if any sample has a nonzero imaginary part | within 3 estimated standard errors or the constant-energy tolerance | outside both | |
| error bar | sigma from (a) variance x integrated autocorrelation time, (b) Jonsson's automated blocking of the chains laid end to end, (c) spread of chain means | max/min <= 1.5; the reported sigma is the largest | > 1.5 | |
| tails | Hill tail index alpha of \|e_loc - median\| (k = sqrt(n) and k = 0.1 % of n; the smaller counts) | alpha >= 3 or fit unavailable, without concentrated influence | alpha < 3 or concentrated influence. Either alpha below 2 or concentrated influence marks sigma unreliable | |
| zero mean (second measurement, lattices) | z of the mean of sum_x' H(x,x') psi(x')/psi(x) (ln\|psi(x')\| - ln\|psi(x)\|), which is zero for every state if the samples follow \|psi\|^2 (H is Hermitian). At a trained state the energy does not change to first order when the sampled law is slightly wrong; this mean does | \|z\| < 3 | \|z\| >= 3 | |
| precision | reported sigma per site against the caller's target; entries have no target, so the gate is not applied to them | <= target | | > target |

The original drift checks use the separate spreads of the window means over chains. A second check
uses the spread of the paired differences over chains and therefore includes window covariance.
It reports a warning using a two-sided Student t cutoff with M - 1 degrees of freedom and the
three-sigma tail probability divided over the three comparisons. MSER also divides its share
over the possible nonzero cuts because the data select the window. The warning remains
exploratory. A nonzero difference with no estimated spread is flagged
explicitly, except for floating-point rounding.

Tied largest deviations or a zero threshold can leave a Hill estimate unavailable. A concentration
warning applies if a single draw accounts for at least 5 % of squared deviations and at most
sqrt(N) draws reach half the largest deviation. It also applies if a chain accounts for at least
max(10 %, 4/M) of squared deviations and omitting one chain can move the mean by at least half
a reported standard error. These are sensitivity diagnostics. No draw or chain is dropped from
the energy, variance or error bar.

The physics gates live in `measure.py` and the scorecard: Hamiltonian identity (exact diagonalisation on
a small instance of the same family to 1e-10, a known state at full size, `dof`/`einf` recomputed and
compared with the QMBL row), local-energy identity (bounded kernel vs generic, 1e-10), plausibility
against exact / fixed-node / extrapolated references, and the record decision.

## Deterministic route: MPS files (2026-10-15)

A matrix product state is submitted as a file (`MPS_FORMAT.md`) and evaluated exactly
(`qrec_verify/mps.py`, `op_verify.py mps-score`). The verifier takes only the tensors and the declared
site order from the file. It builds the Hamiltonian as an MPO from its own bond lists (`square_bonds`),
with Jordan-Wigner strings in the format's fixed fermion order, and contracts `<psi|H|psi>/<psi|psi>`
and, where it fits, `<H^2>`. Any state evaluated this way is a true upper bound, whatever conventions
the submitter used, so convention errors cost the entrant energy but cannot fake a record. Gates: format,
size, real energy, sector (`<(Q - Q0)^2> <= 1e-8`), stated energy (relative 1e-8), sampling cross-check
(perfect samples from the MPS, local energies with NetKet's Hamiltonian and its own fermion ordering,
|z| <= 4), variance >= 0. The card has `sigma_per_site` 0; `combine` requires two cards of the same file
with different seeds and equal energies (relative 1e-11). `tests/test_mps.py` checks the MPO against
NetKet's sparse Hamiltonian on random states in the sector (1e-10) and DMRG states from TeNPy and
ITensors.jl against QMBL's exact energies.

States that conserve particle number or S^z are contracted by blocks (`qrec_verify/mps_blocks.py`). The
charges are read from the exact zeros of the tensors and of the verifier's own MPO, never from a label in the
file, so only products with an exact zero are left out. A state without charges takes the dense route. The size
gate judges the route that is taken. `tests/test_mps_blocks.py` compares both routes.

### Hydrogen in a Gaussian basis

An MPO of the full two-electron Hamiltonian has a bond dimension of order n_orb^2, so `mps_chem.py` sums
`<psi|H|psi>` by parts instead: the chain is cut in the middle, and the terms with 4, 3, 2, 1 and 0 operators left of
the cut are contracted from the reduced matrices of c, c c and c+ c and of the sums of three operators that end on one
operator across the cut. The cost is about 5 n^3 chi^3 / 3 operations before the particle numbers divide it, the memory
n^2 chi^2 / 2. Checks: `tests/test_mps.py` compares it with the sum over all orbital quadruples on random states, at
every cut, and with NetKet's operator; on the scorecard, a second cut and perfect samples with NetKet's local energies.

A state may bring its own orbitals (`chem.attach_orbitals`), m <= 128 orthonormal combinations of the basis functions.
With P the projector on Fock states of these orbitals, psi = P psi and <psi|H|psi> = <psi|P H P|psi>, and P H P is the
same Hamiltonian with the integrals over the m orbitals: the energy is exact for the instance's full basis. That is
what opens the instances above 128 orbitals.

## Decision

- One state is measured twice with independent sampler seeds, each with a fixed sample budget. The
  entry verifies when both measurements qualify (every gate passes or only warns) and agree within
  2.5 sigma_combined; the entry's energy is their inverse-variance mean (`op_verify.py combine`).
- Every entry is listed. One that does not verify carries its problems as flags and takes no
  record mark. No error bar is asked of the entrant: the verifier measures its own.
- The target is QMBL's state-of-the-art variational energy (the exact energy where one exists), never
  an extrapolation or a projection. An entry more than 2 sigma_combined below it is a new record
  (QMBL's tie rule, `RULES.md` §6).
- Below an exact energy: bug. Below a projected or extrapolated number: allowed and listed, with a
  second measurement with a different sampler and local-energy implementation before any public claim
  (v1.12: `op_verify.py score --second`, combined with a first measurement; `claim_ready` in the entry).

## Scorecard

One JSON per measurement: instance, state hash, sampler and seeds, energy and sigma (total and per site),
variance and V-score in QMBL's convention, every gate value with pass/warn/fail, the three sigma
estimates, R-hat, ESS, IAT, acceptance, tail indices, margin and z against the record, the share of the
gap to the best reference closed, wall time and device.
