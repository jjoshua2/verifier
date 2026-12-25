# Certified lower bounds

    python op_verify.py lower-check --instance-file F --certificate C.json [--out result.json]
    python op_verify.py lower-bind  --instance-file F [--proof-type lattice-cluster]

`lower-check` decides whether a certificate proves `E_lower <= E0` for the ground-state energy E0 of one QMBL
instance. It needs numpy and scipy only. It answers the verification half of
[proposal #43](https://github.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard/issues/43). Whether and how
QMBL lists such bounds is for its maintainers: nothing here changes a score, a target, a record, `combine` or RULES.md.

## A lower bound is not a variational energy

| | variational energy | certified lower bound |
|---|---|---|
| statement | E0 <= E | E_lower <= E0 |
| why it holds | any state's energy lies above E0 | a proof about all states of the sector |
| what is submitted | a state | a proof, as data |
| what the verifier does | measures the energy; statistical error bar (MPS: none) | checks the proof; no sampling, no error bar |
| if the submission is poor | a higher energy, still true | a lower bound, still true, or a refusal |
| better means | lower | higher |

The two together enclose E0. A lower bound is never an energy that a state reached, so it must not be ranked with
variational energies or be entered as `exact`, `projected` or `extrapolated`.

## Trust model

What is trusted: the instance file the maintainer passes, this repository's code, Python's integers and fractions,
numpy's and scipy's integer operations, and that numpy's binary64 matrix product adds up the ordinary products (this is
also tested on every block, modulo a prime, without BLAS). What is not trusted: anything in the certificate.

- **Data only.** A certificate is JSON. It names a proof type; the checker for it is in `qrec_verify/lower/` and was
  reviewed there. Nothing from a submission is imported, executed or unpickled, and a result file, a log or an exit
  status from the author has no place in the format.
- **Bound to one problem.** `problem` repeats the instance's id, model, lattice, boundary, size, couplings, particle and
  spin sector and units, with a SHA-256 over all of them. The checker recomputes it from the instance file. A copy of the
  instance in `instances/` must agree too. The proof also carries the hash of the Hamiltonian, term by term, as this
  verifier builds it, so a later change of a lattice convention invalidates old certificates instead of reinterpreting
  them. Rows and notes of the instance file are not part of the hash.
- **Exact numbers.** Integers and "p/q" strings; floats are refused in a certificate. The instance's decimals are read
  as the decimals written.
- **The claim is checked, not adopted.** The verifier computes the bound that the proof gives and compares.
- **Fail closed.** Unknown schema, proof type, model, parameter, field or term; missing or duplicate keys; an exception;
  lack of memory: all leave `verified` false.

## Format

`lower-bind` prints everything except `claim` and the proof's data.

```json
{"schema": "qmbl-lower-certificate/1",
 "problem": {"instance_id": "J1J2/square_16_P_0.5", "model": "J1J2", "lattice": "square", "boundary": "P",
             "n_sites": "16", "params": {"J2": "1/2"}, "sector": {"sz": "all"},
             "units": {"energy_total": "...", "per_site_divisor": "64"}, "sha256": "..."},
 "claim": {"energy_total": "-4229/125", "energy_per_site": "-4229/8000"},
 "proof": {"type": "lattice-cluster", "hamiltonian_sha256": "...", "clusters": ["..."]},
 "about": {"free": "text, such as authors and sources; the verifier ignores it"}}
```

Energies are in QMBL's storage units (`units`): Pauli totals for spin models, with S.S per site = total / 4N. Total and
per-site value must be the same energy.

## Result

One JSON object, `"schema": "qmbl-lower-result/1"`. Use `verified`, never the exit status alone (0 verified, 1 refused).
It has the `code` and `reason`, the claim and the proved bound (exact strings, and floats rounded down), the hashes of
the instance file, the problem, the certificate and every source file the verdict rests on, what the checker proved
(`evidence`) and the distance to the instance's rows (`comparison`).

| code | meaning |
|---|---|
| `verified` | the claim follows |
| `malformed`, `unsupported_schema`, `unsupported_proof_type`, `unsupported_problem` | cannot be read, or no checker for it |
| `problem_mismatch` | made for another instance, geometry, sector or Hamiltonian |
| `units_mismatch` | units, divisor, or total and per-site value disagree |
| `invalid_witness` | a condition of the proof fails |
| `not_positive` | positivity is not established. Too little slack gives this too: lower the claim slightly |
| `claim_not_proved` | the proof is about a lower number than the claim |
| `conflicts_with_known_energy` | the instance lists an unflagged exact or variational energy below the bound: one of the two is wrong |
| `resource_limit`, `internal_error` | not decided |

## Proof type `lattice-cluster`

Heisenberg, J1-J2 and Shastry-Sutherland on every lattice that `hamiltonians.spin_lattice` builds, and Hubbard with
t, U, V1, V2 on square and rectangular lattices with periodic, antiperiodic or open axes.

This is P. W. Anderson's cluster bound (Phys. Rev. 83, 1260 (1951)) with weights and cancelling operators. Take
operators K_p on small open clusters, weights w_p > 0, and maps e of each cluster into the lattice, such that

    sum_p w_p sum_e K_p(e) = H + r N        (as operators; r = 0 for spins)
    K_p >= c_p                              (on every state of the cluster)

Then `E0 >= sum_p w_p (number of maps) c_p - r N`. The certificate lists the terms of K_p, c_p, w_p and every map. K_p may
contain operators that are not in H, as long as they cancel in the sum; those are what make the bound better.

1. **The identity** is checked entry by entry in rational arithmetic against the Hamiltonian built from the verifier's
   own bond lists. The maps are explicit, so nothing is assumed about translations or symmetry.
2. **Positivity.** All particle numbers of the cluster are covered. The terms are spin scalars, so the sector of
   smallest |S^z| contains every eigenvalue. The certificate may state symmetries of the cluster (commuting
   involutions); the checker verifies on the matrix that they are symmetries and that the blocks are complete. A block B
   is proved positive by an integer R with B S^2 - R R^T (row-wise scales S) strictly diagonally dominant. The checker
   finds R itself, from a floating-point Cholesky factor. A bad factor fails; it cannot pass.

The full argument, with the definition of every term, is in the docstrings of `lattice_cluster.py` and `positivity.py`.

```json
{"n_sites": 9, "weight": "1/6", "lower": "-30193/2000",
 "terms": [["hop", 0, 1, "63797/100000"], ["docc", 0, "248041/100000"], ["n", 0, "10623/100000"]],
 "symmetries": [[6, 7, 8, 3, 4, 5, 0, 1, 2]],
 "maps": [[0, 1, 2, 8, 9, 10, 16, 17, 18]]}
```

The checker sets no time limit; a caller who runs strangers' certificates should. Limits: 18 spins or 9 fermion sites per cluster, blocks of dimension 8192. A smallest eigenvalue closer to c_p than
about 1e-8 times the block's dimension, relative to the diagonal of K_p - c_p, cannot be resolved.

### Examples (`certificates/lower/`, written by `make_examples.py`)

| instance | proved per site | check | |
|---|---:|---:|---|
| `J1J2/square_16_P_0.5` | -0.528625 | 1 s | calibration: the exact energy is -0.5286202 |
| `Heisenberg/pyrochlore-2x2x3_48_P` | -0.59942 | 1 s | open instance; best variational -0.5028 |
| `Hubbard/square_64_P_28_8` | -0.9585921 | 37 s | open instance; best variational in the shipped file -0.7532 |
| `Hubbard/rectangular-8x16_128_P_56_8` | -0.9585921 | 36 s | the same cluster on another lattice |

Times on 4 CPU cores. These show the path on real proofs; stronger bounds for these instances are known (see the
[registry](https://github.com/jjoshua2/open-problems/blob/research-index/CERTIFIED_LOWER_BOUNDS.md)) and need other checkers.

## Limitations

- "Verified" means that this code accepts the proof. It is a small reviewed program, not a formally verified one.
- The bound is for the Hamiltonian this verifier builds. A wrong bond list would affect lower and variational energies
  alike; `tests/test_physics.py` checks those lists against exact energies.
- The verifier does not know whether an instance file is the official one unless it ships a copy; the caller must take it
  from QMBL.
- Hubbard with t2 (t') is refused until the sign convention noted in `hamiltonians.py` is confirmed. t-J and the
  transverse-field Ising model have no checker yet.
- A bound for the infinite lattice, a finite-temperature free energy, or an enclosure of a trial state's energy is not a
  lower bound for an instance, and no proof type here accepts one.

## Adding a checker

A proof type is a module in `qrec_verify/lower/` and one entry of `registry.CHECKERS`: a version, what its last inequality
rests on, the models it supports, and four functions.

    describe(inst) -> (sector, units)                    for the problem block
    bind(inst) -> {field: value}                         further fields the proof must repeat (its Hamiltonian's hash)
    check(inst, proof, claim) -> (proved total, evidence)      exact Fraction; raises Rejected(code, reason)
    supports(inst) -> bool

`inst` has exact fractions for decimals. The schema, the binding, the claim, the result and the refusals are common code.
A new checker should come with: the theorem in its docstring, its own construction of the Hamiltonian from the instance,
no assumption taken from the certificate without a check, a true certificate, false ones for each condition, and a
comparison with an exactly known energy.

Proofs that exist and would need one checker each, roughly in order of size (none is implemented here):

- **t-J clusters**: `lattice-cluster` with a three-state site and its terms.
- **Continuum hydrogen and Pauli-exclusion bounds**: rational data checked with outward-rounded (directed) interval
  arithmetic; `arithmetic` in the registry says so, and an interval that straddles the claim is a refusal.
- **The electron gas**: positive-definite pair-potential and momentum-space certificates, with the cell, twist and Madelung
  constant bound by the checker's own hash in place of the lattice Hamiltonian's.
- **Sums of squares and reduced density matrices**: a block-diagonal Gram matrix; `positivity.py` can be reused.
- **Formal proofs** (Lean and the like): the checker would run a pinned proof kernel on the submitted proof term, and
  itself write the statement to be proved from the instance. An author's statement of the theorem, or a log that says it
  compiled, is not evidence.
