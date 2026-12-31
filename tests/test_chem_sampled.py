"""Sampled states above 128 orbitals: local energies with random excitations (qrec_verify/chem_sampled.py).

    python -m pytest tests/test_chem_sampled.py
"""
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("pyscf")
jax.config.update("jax_enable_x64", True)
import flax.linen as nn  # noqa: E402
from qrec_verify import chem, chem_large as CL, chem_sampled as CS, hamiltonians as Hm, instance as I  # noqa: E402


class Rough(nn.Module):
    """Any function without a symmetry: a sum of orbital terms, pair terms and a sign that changes."""
    n: int

    @nn.compact
    def __call__(self, x):
        r = np.random.default_rng(1)
        a, B, c = r.normal(size=self.n) * 0.3, r.normal(size=(self.n, self.n)) * 0.1, r.normal(size=self.n)
        x = x.astype(float)
        return x @ a + jnp.einsum("bi,ij,bj->b", x, B, x) + 1j * jnp.pi * (jnp.sin(3 * (x @ c)) > 0)


def small(monkeypatch, n_up, n_dn, element="B", basis="6-311g"):
    monkeypatch.setattr(chem, "MAX_ORBITALS", 1)
    d = json.loads((I.INSTANCES / "Atom" / "B_q0_s1_sto3g.json").read_text())
    Z = {"Li": 3, "Be": 4, "B": 5}[element]
    d.update(instance_id="test/atom", n_electrons=n_up + n_dn, rows=[])
    d["params"].update(element=element, Z=Z, charge=Z - n_up - n_dn, N_up=n_up, N_dn=n_dn, basis=basis)
    system = Hm.build(d)
    assert system.hamiltonian.factorised
    return d, system


def some(system, k, seed=0):
    n, nd, nu = system.hamiltonian.ints["n_orb"], system.meta["n_dn"], system.meta["n_up"]
    r, x = np.random.default_rng(seed), np.zeros((k, 2 * n))
    for row in x:
        row[r.choice(n, nd, replace=False)] = 1
        row[n + r.choice(n, nu, replace=False)] = 1
    return x


def exact(system, model, x):
    ints, out = system.hamiltonian.ints, []
    for row in x:
        ys, ms = CL.connected(row, ints["h"], ints["Lp"], ints["e_nuc"])
        lp = np.asarray(model.apply({}, jnp.asarray(np.concatenate([row[None], ys]))))
        out.append(np.sum(ms * np.exp(lp[1:] - lp[0])))
    return np.array(out)


@pytest.mark.parametrize("n_up,n_dn,second,singles", [(3, 2, False, 1024), (3, 2, True, 40), (2, 2, True, 1024), (1, 0, False, 1024),
                                                     (1, 0, False, 8), (1, 1, False, 20), (3, 0, True, 1024), (0, 2, False, 1024)])
def test_the_average_over_the_draws_is_the_local_energy(monkeypatch, n_up, n_dn, second, singles):
    d, system = small(monkeypatch, n_up, n_dn)
    model, x = Rough(2 * system.n_sites), some(system, 3)
    want = exact(system, model, x)
    kernel, got = CS.LocalEnergy(system, model, seed=0, second=second, doubles=1024, singles=singles,
                                   occupation=None if singles == 1024 else np.random.default_rng(5).random((2, system.n_sites)) ** 4), []
    for kernel.seed in range(40):
        got.append(kernel({}, x))
    got = np.array(got)
    err = got.std(0, ddof=1) / np.sqrt(len(got))
    assert np.all(np.abs(got.mean(0) - want) <= 4.5 * err + 1e-9), (got.mean(0) - want, err)
    if n_up + n_dn > 1 or kernel.drawn_singles:
        assert np.all(err > 0) and np.all(err < (0.1 if singles == 1024 else 0.3) * np.maximum(1, np.abs(want)))          # occupations that do not fit add noise and no bias
    else:
        assert np.allclose(got, want, rtol=1e-10)


@pytest.mark.parametrize("second", [False, True])
def test_plain_loops_agree_and_errors_are_seen(monkeypatch, second):
    d, system = small(monkeypatch, 3, 2)
    model, x = Rough(2 * system.n_sites), some(system, 2, seed=4)
    k = CS.LocalEnergy(system, model, seed=9, second=second, doubles=64, singles=30 if second else 1024,
                       occupation=np.random.default_rng(6).random((2, system.n_sites)) if second else None)
    assert bool(k.drawn_singles) == second
    e = k({}, x)
    assert CS.kernel_check(k, {}, x, 1e-9, ek=e)["pass"]
    assert CS.kernel_check(k, {}, x[1:], 1e-9, ek=e[1:], at=[1])["pass"]
    assert not np.any(k({}, x) == e)                                          # the same block again: new draws
    k.calls = 0
    assert np.array_equal(k({}, x), e)                                        # the same call of the same score: the same ones
    assert not CS.kernel_check(k, {}, x, 1e-9, ek=e + np.array([0, 1e-4]))["pass"]
    with pytest.raises(ValueError, match="other configurations"):
        CS.kernel_check(k, {}, x[1:], 1e-9, ek=e[1:], at=[0])
    assert not CS.kernel_check(k, {}, x, 1e-9, ek=e * np.nan)["pass"]
    assert not np.allclose(CS.LocalEnergy(system, model, seed=10, second=second, doubles=64)({}, x), e)
    assert not np.allclose(CS.LocalEnergy(system, model, seed=9, second=not second, doubles=64)({}, x), e)


def test_a_full_score_above_the_limit(monkeypatch):
    """Beryllium in 6-311G, 13 functions, with the limit set below that: a CI vector of one configuration
    with all its singles and doubles, whose energy is known.    It has an amplitude on hundreds of configurations, and both measurements agree with the energy."""
    from qrec_verify import research as R, score as SC
    d, system = small(monkeypatch, 2, 2, "Be")
    model, energy = cisd(system)
    for second in (False, True):
        card = SC.evaluate(d, model, {"params": {}}, seed=5, second=second, min_samples=2 ** 14, system=system, log=lambda *_: None)
        assert abs(card["energy_total"] - energy) < 4.5 * card["sigma_total"] < 0.01, (card["energy_total"], energy)
        assert card["qualified"] and all(c["pass"] and c["n"] > 0 for c in card["kernel_checks"])
        assert card["sampled_doubles"]["singles_drawn"] is False and "right on average" in card["local_energy"]
        assert "occupation" in card["sampler"] and ("near" in card["sampler"]) == second
        want = CS.standard(second, 4)
        assert all(card["sampled_doubles"][k] == v for k, v in want.items())
        assert CS.evidence_problem(d, card, {}) is None


def cisd(system):
    """(module, energy) of the lowest state among one configuration, the one of lowest diagonal energy in the verifier's orbitals, and all
    its single and double excitations. Diagonalised here with chem_large.connected."""
    ints, n = system.hamiltonian.ints, system.n_sites
    nd, nu = system.meta["n_dn"], system.meta["n_up"]
    from itertools import combinations
    strings = [np.array([[k in c for k in range(n)] for c in combinations(range(n), k)], np.int8) for k in (nd, nu)]
    every = np.array([np.concatenate([a, b]) for a in strings[0] for b in strings[1]])
    order = np.argsort([system.hamiltonian.diagonal(x) for x in every], kind="stable")
    ref = every[order[0]]
    space, _ = CL.connected(ref, ints["h"], ints["Lp"], ints["e_nuc"])
    code = {x.tobytes(): k for k, x in enumerate(space)}
    H = np.zeros((len(space),) * 2)
    for k, x in enumerate(space):
        for y, m in zip(*CL.connected(x, ints["h"], ints["Lp"], ints["e_nuc"])):
            j = code.get(y.astype(np.int8).tobytes())
            if j is not None:
                H[j, k] = m
    e, v = np.linalg.eigh(H)
    bits = 1 << np.arange(2 * n, dtype=np.int64)
    keys = space.astype(np.int64) @ bits
    s = np.argsort(keys)
    keys, vec = jnp.asarray(keys[s]), jnp.asarray(v[s, 0])

    class Vector(nn.Module):
        @nn.compact
        def __call__(self, x):
            c = (x > 0.5).astype(jnp.int64) @ jnp.asarray(bits)
            k = jnp.minimum(jnp.searchsorted(keys, c), len(keys) - 1)
            a = jnp.where(keys[k] == c, vec[k], 0.0)
            return jnp.log(jnp.maximum(jnp.abs(a), 1e-30)) + 1j * jnp.pi * (a < 0)
    return Vector(), float(e[0])


def test_a_configuration_that_comes_back_gets_new_draws(monkeypatch):
    """Fixed draws for each configuration would never average out over a chain that returns to it: then the error bar is wrong."""
    d, system = small(monkeypatch, 2, 2, "Be")
    model, x = Rough(2 * system.n_sites), some(system, 1)
    want = exact(system, model, x)[0]
    kernel = CS.LocalEnergy(system, model, seed=1, doubles=64)
    e = np.concatenate([kernel({}, np.repeat(x, 500, 0)) for k in range(4)])          # four blocks that are the same row by row
    assert len(np.unique(e)) == len(e) and abs(e.mean() - want) < 4.5 * e.std() / np.sqrt(len(e))


def test_the_number_type_needs_no_integrals(monkeypatch):
    """The state's own process asks for it."""
    from qrec_verify import score as SC
    d, system = small(monkeypatch, 2, 2, "Be")
    want = SC.default_sampler(system, d).dtype
    monkeypatch.setattr(CL, "factorised", lambda *a, **k: pytest.fail("built the integrals"))
    assert SC.sample_dtype(d) == want


@pytest.mark.parametrize("second", [False, True])
def test_the_guided_sampler_visits_the_state(monkeypatch, second):
    """The mean occupations of a rough state on 6 orbitals against the sum over all configurations, for chances q that don't fit it."""
    import netket as nk
    from itertools import combinations
    n, up, dn = 6, 2, 1
    hi = nk.hilbert.SpinOrbitalFermions(n, s=1 / 2, n_fermions_per_spin=(dn, up))
    model = Rough(2 * n)
    every = np.array([[k in a or k - n in b for k in range(2 * n)] for a in combinations(range(n), dn) for b in combinations(range(n), up)], float)
    p = np.exp(2 * np.real(np.asarray(model.apply({}, jnp.asarray(every)))))
    want = p @ every / p.sum()
    q = CS.chances(np.random.default_rng(3).random((2, n)) ** 3, second)
    assert np.allclose(q.sum(1), 1) and q.min() > 0
    for count in (1, 2):
        rule = nk.sampler.rules.MultipleRules([CS.guided_rule(q, count), CS.guided_rule(q, 1)], [0.7, 0.3])
        vs = nk.vqs.MCState(nk.sampler.MetropolisSampler(hi, rule, n_chains=512, sweep_size=12), model, variables={"params": {}},
                            n_samples=512 * 128, n_discard_per_chain=32, seed=4)
        x = np.asarray(vs.samples).reshape(512, 128, -1)
        err = x.mean(1).std(0) / np.sqrt(512)
        assert np.all(np.abs(x.mean((0, 1)) - want) < 4.5 * err + 1e-12)


def test_one_electron_has_no_pairs_to_draw(monkeypatch):
    d, system = small(monkeypatch, 1, 0)
    report = CS.LocalEnergy(system, Rough(2 * system.n_sites), seed=1).report()
    assert report["doubles"] == 0 and all(report[k] == v for k, v in CS.standard(False, 1).items())
    assert CS.standard(False, 2)["doubles"] == CS.DOUBLES


def test_the_audit_asks_for_the_draws_and_their_checks(monkeypatch):
    from qrec_verify import score as SC
    d, system = small(monkeypatch, 2, 2, "Be")
    check = dict({"pass": True}, n=2, max_rel=1e-15, rtol=1e-7, estimator=CS.CHECKED, when="block 0")
    good = dict(variant="first", sampled_doubles=CS.report(False, 4, system.n_sites), kernel_checks=[check, dict(check, when="block 1")],
                local_energy=CS.LocalEnergy.description)
    assert CS.evidence_problem(d, good, {"framework": "jax"}) is None
    for bad in (dict(sampled_doubles=None), dict(sampled_doubles=dict(good["sampled_doubles"], doubles=16)),
                *(dict(sampled_doubles={k: v for k, v in dict(good["sampled_doubles"], **x).items() if v is not None}) for x in
                  (dict(singles_drawn=True), dict(singles_drawn=None), dict(singles_drawn=0), dict(configurations_per_sample=1), dict(configurations_per_sample=None))), dict(variant="second"), dict(kernel_checks=[]), dict(local_energy=None),
                *(dict(kernel_checks=[check, {k: v for k, v in dict(check, **x).items() if v is not None}]) for x in
                  (dict(n=0), dict(n=1), dict(n=True), dict(n=None), dict(estimator=None), dict(max_rel=1e-3), dict(max_rel=float("nan")), dict(max_rel=None)))):
        assert CS.evidence_problem(d, dict(good, **bad), {"framework": "jax"}), bad
    blank = dict(good, kernel_checks=[{"pass": True, "when": "block 0"}], local_energy=SC.SUBMITTED)
    del blank["sampled_doubles"]
    other = dict(blank, variant="second", local_energy=SC.DET_KERNEL)
    kernel = {"framework": "jax", "kernel_sha256": "0" * 64}
    assert CS.evidence_problem(d, blank, {"framework": "jax"})
    det = {"framework": "det"}
    first_det = dict(blank, local_energy=SC.DET_KERNEL)
    assert CS.evidence_problem(d, first_det, det) is None and CS.evidence_problem(d, other, det) is None
    assert CS.evidence_problem(d, blank, det) and CS.evidence_problem(d, first_det, kernel)
    assert CS.evidence_problem(d, blank, kernel) is None and CS.evidence_problem(d, other, kernel)
    second = dict(good, variant="second", sampled_doubles=CS.report(True, 4, system.n_sites))
    assert CS.evidence_problem(d, second, kernel) is None
    # a drawn score whose marker is gone does not become another route by renaming it
    bare = {k: v for k, v in good.items() if k != "sampled_doubles"}
    frame = {"n": 4, "sha256": "0" * 64}
    for card, meta in ((bare, {"framework": "det"}), (bare, kernel), (dict(bare, orbitals=frame), {"framework": "jax", "orbitals_sha256": "0" * 64})):
        assert CS.evidence_problem(d, card, meta)
        assert CS.evidence_problem(d, dict(card, local_energy=SC.SUBMITTED), meta)                                # the checks still say so
        assert CS.evidence_problem(d, dict(card, kernel_checks=blank["kernel_checks"]), meta)                       # the description does
    for odd in (True, "yes", "0" * 63, 1, ["0" * 64]):
        assert CS.evidence_problem(d, blank, {"framework": "jax", "kernel_sha256": odd}), odd
    assert CS.evidence_problem(d, good, {"framework": "det"})
    assert CS.evidence_problem(dict(instance_id="x", model="Heisenberg", params={}), good, {"framework": "jax"})      # another model
    monkeypatch.setattr("qrec_verify.chem.MAX_ORBITALS", 128)
    assert CS.evidence_problem(d, blank, {"framework": "jax"}) is None and CS.evidence_problem(d, good, {"framework": "jax"})


def test_a_call_takes_as_many_samples_as_fit_in_one_batch(monkeypatch):
    d, system = small(monkeypatch, 2, 2, "Be")
    kernel = CS.LocalEnergy(system, Rough(2 * system.n_sites), seed=1)
    assert CS.ROWS == 1 << 15 and CS.CHECKS == 2
    sizes, plan = [], kernel._plan
    kernel._plan = lambda t, x, keys: (sizes.append(len(x)), plan(t, x, keys))[1]
    kernel({}, some(system, 40))
    per = CS.ROWS // kernel.rows
    assert per > 1 and sizes == [per] * -(-40 // per)


@pytest.mark.parametrize("second", [False, True])
def test_the_state_never_gets_more_than_the_chunk_a_caller_asks_for(monkeypatch, second):
    d, system = small(monkeypatch, 3, 2)
    model, sizes = Rough(2 * system.n_sites), []

    class Seen:
        def apply(self, variables, x):
            sizes.append(len(x))
            return model.apply(variables, x)
    x = some(system, 5)
    want = CS.LocalEnergy(system, model, seed=4, second=second, doubles=64)({}, x)
    k = CS.LocalEnergy(system, Seen(), seed=4, second=second, doubles=64, chunk_size=50)
    e = k({}, x)
    assert k.rows > 50 and np.allclose(e, want, rtol=1e-12, atol=0)
    assert CS.kernel_check(k, {}, x, 1e-9, ek=e)["pass"] and max(sizes) == 50
