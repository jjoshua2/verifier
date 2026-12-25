# Molecular lower-bound certificate (draft for issue #12)

This is the independent, offline verifier half of
[verifier#12](https://github.com/quantum-many-body-leaderboard/verifier/issues/12).
It neither lists nor accepts a scored lower bound and does not change the
variational verifier. It is separate from the lattice lower-check PR
[verifier#11](https://github.com/quantum-many-body-leaderboard/verifier/pull/11).
Pending a maintainer decision about the unified entry point, v1 has a
standalone data-only entry point:

    python -m qrec_verify.molecule_lower \
      --instance-file /trusted/catalogue/data/Molecule/NAME.json \
      --certificate /submission/certificate.json

**The grading host, not the submission, chooses the official instance file.**
The checker recomputes the Git blob SHA-1 and SHA-256 from the exact supplied
bytes, compares both to the certificate, and validates the model, basis,
charge, fixed spin populations and actual Cartesian geometry. A hash alone
does not authenticate an arbitrary file as a catalogue member; the host
must obtain it from its trusted pinned catalogue. No network, author program,
pickle, result CSV, embedded proof status or author-provided external path
is used. Unknown proof fields, unsupported Hamiltonians and malformed
or failed arithmetic checks return a nonzero exit status and JSON
`verified:false`. Checks are explicit exceptions (also active under `-O`).

## Narrow data format

See the three pinned official test instances and matching certificates under
`tests/data/molecule_lower_*`. Certificate fields:

- `proof_type`: `molecule-united-atom-v1`
- `instance_id`: exact official ID
- `source_sha`: Git blob hash of official instance bytes
- `source_sha256`: SHA-256 of those same bytes
- `unit`: `hartree-total` (not per-electron; includes nuclear repulsion)
- `lower_total`: claimed exact rational string, e.g. `"-17/2"`
- `atom`: one declarative witness, with `Z`, `N`, `spin` = [N_up,N_dn],
  `k`=5, `method`="single", "multi" or "angular", `q` (rational
  multiplier string for single, array otherwise), `levels` with exactly
  ten triples [l,j,endpoint]. Single also supplies `kappa`, multi supplies
  `nodes` as list of [weight, mean], and angular supplies `k0` and
  `angular_nodes`. All scalar witness numerics are finite exact rational
  strings (bounded integer length). No stored atomic floor, comparator
  energy or negative-inertia count is required or accepted.
  
Accepted scope: open-boundary, nonrelativistic all-electron
`Molecule` instances with total nuclear charge/electron count 1–18
and basis "none" or the four all-electron Gaussian basis labels appearing
in the audited package. Unknown model parameters, ECP, frozen-core,
other variants or bases are refused. Five exact hydrogenic radial states
per l and up to eight quadrature intervals are the supported v1 limits.
The Bohr coordinates are the official decimal literals; all arithmetic
for their squared distances and inverse-distance floors is rational.
For R-labelled or geometry-hash-labelled IDs the checker verifies those
redundant conventions too. Named geometries rely on trusted catalogue
coordinates. The computed sum includes each unordered nuclear pair
once. A Gaussian-basis restriction cannot lower the continuum infimum.
An external host resource limit is still recommended for untrusted inputs.

## The trusted mathematical argument

Credit: original continuum atomic witnesses
[jjoshua2/open-problems@21f1ca18](https://github.com/jjoshua2/open-problems/tree/21f1ca185f631f03ba897679a5faa4ff527fecf6/research/certified-atom-continuum),
molecular composition
[062eb319](https://github.com/jjoshua2/open-problems/tree/062eb319e6a77574bde680c197199c8fd28125a3/research/certified-molecule-united-atom),
and independent Claude audit
[b25366eb](https://github.com/jjoshua2/open-problems/tree/b25366eb69a04e03a100f5740d471c12792bbf9f/research/audit-molecule-united-atom).
The recurrence and inverse-distance checking are adapted from that
Apache-2.0 audit; this standalone checker uses stdlib exact Fractions and
a separately written symmetric congruence count with zero-pivot support
(no new grading dependencies). The test instance JSON files come from the
Apache-2.0 QMBL catalogue at commit
[8f93cdc5](https://github.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard/tree/8f93cdc52874c5da118c520485f6ce9b5d2eda16).

Let total Z=sum nuclear charges. Without the nuclear term the molecular
Coulomb form is the weighted average of translated atomic forms with
nuclear charge Z and the same N-electron and fixed-spin domain. Weights
Z_A/Z are positive and sum to one. Translations preserve antisymmetry,
kinetic energy and electron repulsion. Each atomic attraction weight
becomes exactly Z_A. Adding a verified atomic floor and a separately
down-rounded nuclear floor therefore bounds the actual molecular energy.

The atomic certificate starts from r_ij<=r_i+r_j=s. The single term
1/s>= e_low*t*exp(-ts) follows from max_x x exp(-x)=1/e and a rational
lower e_low<e. Multi terms use the convex exponential and disjoint
intervals of the exact Laplace representation of 1/s. Angular terms use
1/r_ij >= 1/s + (r_i r_j+x_i·x_j)/s^3 by the tangent of (1-y)^(-1/2)
and apply the positive Laplace quadrature over t²/2. The checker proves
each interval mean and weight, including exact cube roots for angular
partitions. Completing scalar and spatial-vector sum squares gives
a nonnegative radial one-electron V plus a rational constant C.
Nonnegativity is guaranteed by q>=1/2 (also r exp(-tr)<=1/(et)).
  
For l=0,1,2,3, the verifier constructs the first five exact radial
hydrogenic eigenfunctions, using their differential-equation polynomial
recurrence and analytic factorial integrals. Their orthogonal overlaps
and V,V² matrices are exact rationals. On the complement the
one-electron operator is at least the next hydrogenic level
q0=-Z²/[2(l+k+1)²] since V>=0. For an endpoint λ above its bare
hydrogenic floor the checker requires λ<q0 and proves the exact negative
inertia bound on the finite Schur matrix

    A − λS − (W − V S^(-1) V)/(q0−λ)

with A=S times the diagonal bare energies plus V, W the V² matrix.
The number of negative eigenvalues cannot exceed the index j.
All other angular/principal levels are bounded by their bare floors,
including the omitted n>=5 levels at -Z²/50. Pauli filling treats the
(2l+1) multiplicity separately for up/down, adds C, and then the computed
nuclear floor. If a certificate comes from a lower-spin proposal, its
same radial potential and endpoints must be refilled in the **actual**
target sector; the checker does not use a spin-lowering hypothesis.

Analytic prerequisites: standard hydrogen spectrum, Hardy/Kato form
bounds and density of compactly supported smooth functions in the
Coulomb form domain, antisymmetric filling and Schur-complement min-max.
The supplied independent audit gives the derivation; its Lean project
formally verifies the molecular transfer conditional on atomic floors.
It does **not** formalize the atomic spectrum or all analytic premises.
This checker is an explicitly human-reviewable analytic theorem plus
exact arithmetic replay, not a Lean proof of the entire continuum problem.
It does not compare against an extrapolated numerical energy.

## Tests

    python -m unittest discover -s tests -p test_molecule_lower.py -v

The tests exercise the actual standalone CLI with three pinned
representative official instances, including a borrowed-spin angular
witness refilled in the target fixed sector, and corruption rejection under
normal Python and `python -O`. The raw registration claims may be weaker
than the recomputed bound, and the checker reports both distinct values.
This approach also makes a 213-instance replay against trusted offline
catalogue files possible without consulting the registry during grading.


For an offline replay of the full historical set, obtain the exact public
`united_atom_proofs.tar.gz` and `atomic_bundle.tar.gz` from the two pinned
research commits above, and the official catalogue data directory at
8f93cdc5. Run:

    PYTHONPATH=. python tests/xcheck_molecule_lower.py \
      /path/united_atom_proofs.tar.gz /path/atomic_bundle.tar.gz /trusted/catalogue/data

The cross-check hash-pins both archives, reads only declarative JSON,
reproduces the 18 original atomic-sector records, and calls the standalone
verifier on every one of the 213 actual instance files. It intentionally
does not execute or import the original submitted proof code.
