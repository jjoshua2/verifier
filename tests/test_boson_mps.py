"""Matrix product states with phonons or bosons (qrec_verify/mps_bosons.py): energies and second moments against the exact
diagonalisation of ed_bosons.py, exact ground states, wrong conventions, the cutoff, files that must fail, and a full pair.

    python -m pytest tests/test_boson_mps.py
"""
import json
import math
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import ed_bosons as ED  # noqa: E402
from adapters.mps_numpy import write_mps  # noqa: E402
from qrec_verify import bosons as BO, instance as I, mps as MPS, mps_blocks as B, mps_bosons as MB, research as R  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALL = sorted(p for m in BO.MODELS for p in (I.INSTANCES / m).glob("*.json"))
QUIET = dict(log=lambda *a: None)

# instance, highest number of phonons on a site of the random states
SMALL = [("Holstein/chain_3_P_f1_w1_g1.2", 3), ("Holstein/chain_4_A_f2_w1_g0.8", 2), ("Holstein/chain_4_O_f3_w2_g1", 2),
         ("Holstein/chain_3_P_e2_w2_g1", 2), ("HubbardHolstein/chain_4_A_e4_U3_w2_g1", 1), ("HubbardHolstein/chain_3_O_e3_U4_w1_g0.5", 2),
         ("HubbardHolstein/chain_3_A_e3_U-2_w1_g0.5", 2), ("BoseHubbard/chain_5_P_b5_U3", 5), ("BoseHubbard/square_9_P_b4_U8.5", 4),
         ("BoseHubbard/chain_4_O_b6_U1", 6)]


def layout(inst, basis, order, top):
    """(site order of the file, local dimensions) for the lattice sites in `order`; -split puts the phonons of
    every four sites in reverse order between the electrons."""
    de = MB.ELECTRONS[basis]
    if not MB.is_split(basis):
        return list(order), [de * (top + 1)] * len(order)
    L = inst["n_sites"]
    out = [x for a in range(0, L, 4) for i, j in zip(order[a:a + 4], order[a:a + 4][::-1]) for x in (int(i), L + int(j))]
    return out, [de if i < L else top + 1 for i in out]


def local_index(inst, basis, order, rows):
    """Chain configurations of the rows and the sign of the state's amplitude, by sorting creation operators one pair at a time.
    Shares nothing with mps_bosons.RowMap."""
    L, de = inst["n_sites"], MB.ELECTRONS[basis]
    blocks = {1: 0, 2: 1, 4: 2}[de]
    idx, sign = np.empty((len(rows), len(order)), int), np.ones(len(rows))
    for r, x in enumerate(np.asarray(rows).tolist()):
        chain = []                                                   # columns of the row, in the chain's order of the modes
        for k, i in enumerate(order):
            site, holds_electrons = i % L, blocks and i < L
            n = [x[b * L + site] for b in range(blocks)]             # (down, up) or (n,)
            e = 0 if not holds_electrons else n[0] if blocks == 1 else n[1] + 2 * n[0]
            m = 0 if MB.is_split(basis) and i < L else x[blocks * L + site]
            idx[r, k] = e + (1 if MB.is_split(basis) else de) * m
            if holds_electrons:
                chain += [b * L + site for b in reversed(range(blocks)) if n[b]]
        for a in range(len(chain)):                                  # bubble sort, one sign per exchange
            for b in range(len(chain) - 1 - a):
                if chain[b] > chain[b + 1]:
                    chain[b], chain[b + 1] = chain[b + 1], chain[b]
                    sign[r] *= -1
    return idx, sign


def random_state(inst, basis, order, dims, copies, rng, dtype=float):
    """Random MPS in the instance's sector: every bond state carries the numbers of the part to its left."""
    names = MB.targets(inst)
    q = [[tuple(int(round(o[s, s])) for o in ops) for s in range(d)]
         for ops, d in zip(MB.charge_operators(MB.sites(basis, order, dims), names), dims)]
    goal, zero = tuple(names.values()), (0,) * len(names)
    left, right = [{zero}], [{goal}]
    for local in q:
        left.append({tuple(a + b for a, b in zip(c, s)) for c in left[-1] for s in local})
    for local in reversed(q):
        right.append({tuple(a - b for a, b in zip(c, s)) for c in right[-1] for s in local})
    bonds = [sorted(a & b) * (1 if k in (0, len(q)) else copies) for k, (a, b) in enumerate(zip(left, right[::-1]))]
    out = []
    for k, local in enumerate(q):
        A = rng.normal(size=(len(bonds[k]), len(local), len(bonds[k + 1])))
        if dtype is complex:
            A = A + 1j * rng.normal(size=A.shape)
        out.append(A * np.array([[[tuple(x + y for x, y in zip(a, s)) == b for b in bonds[k + 1]] for s in local]
                                 for a in bonds[k]]))
    return out


def from_vector(psi, dims):
    """MPS of a dense vector by successive decompositions, nothing discarded but zeros."""
    out, rest = [], np.asarray(psi).reshape(1, -1)
    for d in dims[:-1]:
        u, s, v = np.linalg.svd(rest.reshape(len(rest) * d, -1), full_matrices=False)
        keep = s > 1e-15 * s[0]
        out.append(u[:, keep].reshape(len(rest), d, -1))
        rest = s[keep, None] * v[keep]
    return out + [rest.reshape(len(rest), dims[-1], 1)]


def moments(inst, basis, order, ts, top):
    """<H> and <H^2> of the state from the exact diagonalisation's matrix, which has room for one more boson than the state."""
    rows, H = ED.matrix(inst, None if basis == "boson" else top * inst["n_sites"] + 1)
    idx, sign = local_index(inst, basis, order, rows)
    fits = np.all(idx < [t.shape[1] for t in ts], axis=1)
    psi = np.zeros(len(rows), complex)
    psi[fits] = MPS.amplitudes(ts, idx[fits]) * sign[fits]
    phi, norm = H @ psi, np.vdot(psi, psi).real
    return np.vdot(psi, phi).real / norm, np.vdot(phi, phi).real / norm


def evaluate(tmp_path, inst, basis, order, ts, name="s.h5", energy=None, n_samples=512, seed=1, **kw):
    path = write_mps(str(tmp_path / name), ts, order, basis, energy=energy, instance_id=inst["instance_id"])
    return MPS.evaluate(inst, path, seed=seed, n_samples=n_samples, **QUIET, **kw)


def status(card):
    return {g["name"]: g["status"] for g in card["gates"]}


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("spec,top", SMALL)
def test_moments_of_random_states(tmp_path, spec, top, dtype):
    """Any order of the chain, both layouts, by blocks and dense: <H>, <H^2> and the samples."""
    inst, rng = BO.small_instance(spec), np.random.default_rng(len(spec) + top)
    L = inst["n_sites"]
    for basis in MB.bases_for(inst):
        for sites in (np.arange(L), rng.permutation(L)):
            order, dims = layout(inst, basis, sites, top)
            ts = random_state(inst, basis, order, dims, 2, rng, dtype)
            e, e2 = moments(inst, basis, order, ts, top)
            card = evaluate(tmp_path, inst, basis, order, ts, energy=e)
            assert set(status(card).values()) == {"pass"}, status(card)
            assert abs(card["energy_total"] - e) < 1e-10 * max(1, abs(e))
            assert abs(card["variance_total"] + e * e - e2) < 1e-9 * max(1, e2)
            assert card["cost"]["charges"] and card["boson_cutoff_max"] == top
            state = MPS.load(str(tmp_path / "s.h5"), inst)
            mpo = MPS.mpo_for(inst, state)
            for layers, want in ((1, e), (2, e2)):
                assert abs(MPS.contract(state, mpo, layers)["value"] - want) < 1e-9 * max(1, abs(want))


@pytest.mark.parametrize("spec,top", SMALL)
def test_exact_ground_states(tmp_path, spec, top):
    """The exact ground state within the state's own cutoff as an MPS: its energy, and samples with next to no spread."""
    inst = BO.small_instance(spec)
    basis = MB.bases_for(inst)[-1]
    order, dims = layout(inst, basis, np.arange(inst["n_sites"])[::-1], top)
    rows, H = ED.matrix(inst, None if basis == "boson" else top * inst["n_sites"])
    idx, sign = local_index(inst, basis, order, rows)
    fits = np.flatnonzero(np.all(idx < dims, axis=1))
    e, v = np.linalg.eigh(H[fits][:, fits].toarray())
    psi = np.zeros(dims)
    psi[tuple(idx[fits].T)] = v[:, 0] * sign[fits]
    ts = from_vector(psi, dims)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MPS, "free_gb", lambda: 4.0)  # do not bill two full 2 GB buffers on tiny states
        card = evaluate(tmp_path, inst, basis, order, ts, energy=e[0])
    assert abs(card["energy_total"] - e[0]) < 1e-10 * max(1, abs(e[0])) and card["qualified"]
    assert card["variance_total"] > -1e-9
    assert card["sampling"]["sample_variance_total"] == 0 and abs(card["sampling"]["mean_total"] - e[0]) < 1e-11 * max(1, abs(e[0]))
    if basis == "boson":                                             # no cutoff: a true eigenstate
        assert card["variance_total"] < 1e-9
    else:                                                            # the weight of the step over the cutoff
        assert card["variance_total"] > 1e-7


@pytest.mark.parametrize("spec,energy,top", [
    ("Holstein/chain_4_P_f1_w0.5_g1", -2.834349023519, 13), ("Holstein/chain_6_P_f1_w1_g1", -2.471477664238, 7)])
def test_certified_energies(tmp_path, spec, energy, top):
    """States of listed instances reach the certified ground-state energies of the research index and never pass them."""
    inst = I.load(spec)
    L = inst["n_sites"]
    order, dims = layout(inst, "fermion-phonon", np.arange(L), top)
    rows, _, _, v = ED.ground(inst, top)
    idx, sign = local_index(inst, "fermion-phonon", order, rows)
    psi = np.zeros(dims)
    psi[tuple(idx.T)] = v * sign
    card = evaluate(tmp_path, inst, "fermion-phonon", order, from_vector(psi, dims))
    assert card["qualified"] and energy - 1e-11 < card["energy_total"] < energy + 2e-3
    assert 0 < card["variance_total"] < 0.02


def product(vectors):
    return [np.asarray(v, float).reshape(1, -1, 1) for v in vectors]


def test_low_cutoff_cannot_hide(tmp_path):
    """One electron spread over the chain, every oscillator at its site shifted by 6 and cut at 2: most of the weight sits at the
    cutoff. The energy is that of the cut state, above the exact one, and <H^2> counts the step over the cutoff. With H cut as
    well the variance would be too small."""
    inst, top, a = BO.small_instance("Holstein/chain_4_P_f1_w1_g1"), 2, 6.0
    amp = np.array([(-a) ** m / math.sqrt(math.factorial(m)) for m in range(top + 1)])
    here, away = np.zeros((2, 2 * (top + 1))), np.zeros(2 * (top + 1))
    here[0, 1::2], away[0] = amp, 1.0                                # electron with its cloud, or nothing
    A = np.zeros((2, 2 * (top + 1), 2))
    A[0, :, 0] = A[1, :, 1] = away
    A[0, :, 1] = here[0]
    ts = [A[:1], A, A, A[:, :, 1:]]
    order = list(range(4))
    weight = amp ** 2 / np.sum(amp ** 2)
    m = np.arange(top + 1)
    e = -2 * weight[0] + float(weight @ m + 2 * np.sum(np.sqrt(weight[1:] * weight[:-1] * m[1:]) * -1))
    card = evaluate(tmp_path, inst, "fermion-phonon", order, ts, energy=e)
    assert card["qualified"] and abs(card["energy_total"] - e) < 1e-12 and e > ED.ground(inst, 14)[2]
    _, e2 = moments(inst, "fermion-phonon", order, ts, top)
    assert abs(card["variance_total"] - (e2 - e * e)) < 1e-10
    cut = MB.build_mpo(inst, "fermion-phonon", order, MB.sites("fermion-phonon", order, [2 * (top + 1)] * 4))
    low = MPS.contract(ts, MPS.MPO(cut), layers=2)["value"] - e * e
    assert card["variance_total"] - low == pytest.approx((top + 1) * weight[top], rel=1e-10)          # g^2 (M + 1) of the weight at M


@pytest.mark.parametrize("spec,top", [("HubbardHolstein/chain_3_A_e3_U4_w1_g0.5", 2), ("Holstein/chain_4_A_f2_w1_g0.8", 2),
                                      ("BoseHubbard/chain_4_O_b6_U1", 6)])
def test_files_that_must_fail(tmp_path, spec, top):
    inst, rng = BO.small_instance(spec), np.random.default_rng(4)
    L = inst["n_sites"]
    basis = MB.bases_for(inst)[-1]
    order, dims = layout(inst, basis, np.arange(L), top)
    ts = random_state(inst, basis, order, dims, 2, rng)
    e, _ = moments(inst, basis, order, ts, top)

    def refused(gate, *a, **kw):
        card = evaluate(tmp_path, inst, *a, **kw)
        assert not card["qualified"] and status(card)[gate] == "fail", (gate, status(card))
        return card
    assert evaluate(tmp_path, inst, basis, order, ts, energy=e)["qualified"]
    refused("stated energy", basis, order, ts, energy=e - 1e-3)                            # a claim it does not reach
    turned = [order[(k + (2 if MB.is_split(basis) else 1)) % len(order)] for k in range(len(order))]
    if inst["boundary"] != "P" and basis != "fermion-phonon-split":
        refused("stated energy", basis, turned, ts, energy=e)                              # another site order
    # another number of particles, a state without a definite number, and one of the right mean only
    other = dict(inst, params=dict(inst["params"], **{k: v - 1 for k, v in inst["params"].items() if k in ("N", "N_up", "N_b")}))
    refused("sector", basis, order, random_state(other, basis, order, dims, 2, rng))
    loose = [rng.normal(size=(1 if k == 0 else 3, d, 1 if k == len(dims) - 1 else 3)) for k, d in enumerate(dims)]
    refused("sector", basis, order, loose)
    nan = [t.copy() for t in ts]
    nan[1][0, 0, 0] = np.nan
    assert not evaluate_or_error(tmp_path, inst, basis, order, nan)
    zero = [t * 0 for t in ts]
    assert not evaluate_or_error(tmp_path, inst, basis, order, zero)
    # files that do not fit the instance
    refused("format", "electron" if basis != "boson" else "spin-half", list(range(L)),
            [np.ones((1, 4 if basis != "boson" else 2, 1))] * L)
    refused("format", basis, order[:-2], ts[:-3] + [ts[-3][:, :, :1]]) if not MB.is_split(basis) else None
    wide = 129
    big = product([np.eye(1, d if MB.is_split(basis) and i < L else wide)[0] for i, d in zip(order, dims)])
    refused("format", basis, order, big)


def evaluate_or_error(tmp_path, inst, basis, order, ts):
    """Whether a broken state is accepted. An exception ends the command without a card, which no pair accepts."""
    try:
        return evaluate(tmp_path, inst, basis, order, ts)["qualified"]
    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
        return False


def test_wrong_fermion_signs(tmp_path):
    """|up+down> with the other sign: another state, seen through its stated energy. write_mps converts it."""
    inst, rng = BO.small_instance("HubbardHolstein/chain_4_A_e4_U3_w2_g1"), np.random.default_rng(8)
    for basis in MB.bases_for(inst):
        order, dims = layout(inst, basis, np.arange(4), 1)
        ts = random_state(inst, basis, order, dims, 2, rng)
        e, _ = moments(inst, basis, order, ts, 1)
        other = [t.copy() for t in ts]
        for i, t in zip(order, other):
            if i < 4:
                t[:, 3::4] *= -1
        card = evaluate(tmp_path, inst, basis, order, other, energy=e)
        assert status(card)["stated energy"] == "fail" and status(card)["sampling"] == "pass"
        path = write_mps(str(tmp_path / "c.h5"), other, order, basis, energy=e, double_sign=-1)
        assert MPS.evaluate(inst, path, **QUIET)["qualified"]


def test_sampling_sees_a_wrong_operator(tmp_path, monkeypatch):
    """The samples use the compiled operator: an error in the matrix product operator or in the signs shows as disagreement."""
    inst, rng = BO.small_instance("HubbardHolstein/chain_4_A_e4_U3_w2_g1"), np.random.default_rng(2)
    order, dims = layout(inst, "electron-phonon", np.arange(4), 1)
    ts = random_state(inst, "electron-phonon", order, dims, 2, rng)
    assert status(evaluate(tmp_path, inst, "electron-phonon", order, ts, n_samples=4096))["sampling"] == "pass"
    good = MB.build_mpo
    wrong = dict(inst, params=dict(inst["params"], g=0.5))
    monkeypatch.setattr(MB, "build_mpo", lambda i, *a: good(wrong, *a))
    assert status(evaluate(tmp_path, inst, "electron-phonon", order, ts, n_samples=4096))["sampling"] == "fail"
    monkeypatch.setattr(MB, "build_mpo", good)
    signs = MB.RowMap.to_chain
    monkeypatch.setattr(MB.RowMap, "to_chain", lambda self, x: (signs(self, x)[0], np.ones(len(x))))
    assert status(evaluate(tmp_path, inst, "electron-phonon", order, ts, n_samples=4096))["sampling"] == "fail"


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.stem)
def test_every_instance(path):
    """A product state on the instance itself, energy by a sum over the sites. Phonons: electrons at fixed sites, every
    oscillator in a cut coherent state. Bosons: fixed numbers. Hopping has no expectation value in either."""
    inst, rng = json.loads(path.read_text()), np.random.default_rng(3)
    L, p = inst["n_sites"], BO.params(inst)
    basis = MB.bases_for(inst)[-1]
    sites = np.concatenate([rng.permutation(np.arange(a, min(a + 4, L))) for a in range(0, L, 4)])      # any order of all sites
    order, dims = layout(inst, basis, sites, 4)                                                        # would need a huge operator
    if basis == "boson":
        n = np.bincount(rng.permutation(np.arange(p["n_b"]) % L), minlength=L)
        n[:2] += [1, -1]
        ts, want = product([np.eye(5)[n[i]] for i in order]), 0.5 * p["U"] * np.sum(n * (n - 1.0))
    else:
        de = MB.ELECTRONS[basis]
        dn = rng.permutation(np.arange(L) < p["n_dn"]).astype(int)
        up = rng.permutation(np.arange(L) < (p["n_up"] or 0)).astype(int)
        occ, m, want, ts = dn + up, np.arange(5), p["U"] * np.sum(dn * up), []
        cloud = np.array([[(-p["g"] * k / p["w"]) ** j / math.sqrt(math.factorial(j)) if k or j == 0 else 0.0 for j in m] for k in range(3)])
        cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
        x = 2 * np.sum(cloud[:, 1:] * cloud[:, :-1] * np.sqrt(m[1:]), axis=1)
        want = want + np.sum(p["w"] * (cloud ** 2 @ m)[occ] + p["g"] * occ * x[occ])
        ts = product([np.eye(de)[(up[i] + 2 * dn[i]) if de == 4 else dn[i]] if i < L else cloud[occ[i - L]] for i in order])
    W = MB.build_mpo(inst, basis, order, MB.sites(basis, order, dims))
    plan = B.Plan(ts.__getitem__, len(ts), W, MB.charge_groups(basis, order, dims), need_charge=True)
    assert plan.names and abs(B.contract(plan)["value"] - want) < 1e-10 * max(1, abs(want))
    low = BO.floor(inst)["energy"]
    assert want > low


def test_operator_memory(tmp_path):
    """The widest layout at 504 sites, 516 local states each: one tensor takes 213 MB, all of them more than 100 GB. Only the
    distinct ones are ever in memory, and an operator that does not fit is refused before it is made."""
    import tracemalloc
    inst = I.load("HubbardHolstein/chain_504_A_e504_U1_w5_g4")
    L, order = inst["n_sites"], list(range(inst["n_sites"]))
    ts = product([np.eye(4 * 128)[1 if i % 2 else 2] for i in order])
    path = write_mps(str(tmp_path / "wide.h5"), ts, order, "electron-phonon", energy=0.0)
    state = MPS.load(path, inst)
    tracemalloc.start()
    try:
        mpo = MPS.mpo_for(inst, state)
        W = mpo.W
        assert W[1].nbytes < 8 * 100 * 516 ** 2 == W[2].nbytes and W[2] is W[L // 2]
        assert mpo.gb < 0.6 and tracemalloc.get_traced_memory()[1] < 1e9 * mpo.gb + 3e7        # and lists, and a moment
        del W, mpo
        tracemalloc.reset_peak()
        card = MPS.evaluate(inst, path, n_samples=0, limits={"max_gb": 0.2}, **QUIET)
        assert status(card)["size"] == "fail" and not card["qualified"] and "operator" in card["gates"][-1]["detail"]
        assert tracemalloc.get_traced_memory()[1] < 0.4e9
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("split", [False, True])
def test_memory_limit_counts_every_operator(split):
    """Another cutoff on every site: local operators, on-site terms, both matrix product operators and what is needed for a moment stay
    within the limit, or the operator is refused before it crosses it."""
    import tracemalloc
    from types import SimpleNamespace
    inst = I.load("Holstein/chain_16_P_e4_w1_g1")
    L, basis = inst["n_sites"], "electron-phonon" + "-split" * split
    order = list(range(2 * L)) if split else list(range(L))
    dims = [4] * L + [2 + i for i in range(L)] if split else [4 * (2 + i) for i in range(L)]
    state, made, full = SimpleNamespace(basis=basis, order=order, local_dims=dims), [], MPS.mpo_for(
        inst, SimpleNamespace(basis=basis, order=order, local_dims=dims)).gb
    MPS.mpo_for(inst, SimpleNamespace(basis=basis, order=order, local_dims=[4 if split and d == 4 else 8 for d in dims]))    # imports
    for limit in full * np.array([1e-3, 0.01, 0.03, 0.1, 0.3, 0.7, 0.99, 1.1]):
        tracemalloc.start()
        try:
            made.append(MPS.mpo_for(inst, state, limit).gb <= limit)
        except MB.OperatorTooLarge:
            made.append(False)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 1e9 * limit + 2e5, (limit, peak)                     # 0.2 MB for the lists of terms
    assert made == [False] * 7 + [True]


@pytest.mark.parametrize("spec,basis,wide", [("Holstein/chain_16_P_e4_w1_g1", "electron-phonon", lambda i: 4 * (2 + i)),
                                             ("Holstein/chain_16_P_e4_w1_g1", "electron-phonon-split", lambda i: 2 + i),
                                             ("BoseHubbard/chain_8_P_b8_U4", "boson", lambda i: 9)])
def test_memory_of_the_second_moment(tmp_path, spec, basis, wide):
    """The memory for the square of the operator is judged before it is made: the estimate is above what it takes, and a limit below it
    leaves the variance out and allocates nothing."""
    import tracemalloc
    inst = BO.small_instance(spec) if "Bose" in spec else I.load(spec)
    L, p, split = inst["n_sites"], BO.params(inst), MB.is_split(basis)
    order = [x for i in range(L) for x in ((i, L + i) if split else (i,))]
    dims = [4 if split and i < L else wide(i % L) for i in order]
    el = [(i % L < (p.get("n_up") or 0)) + 2 * (i % L < p.get("n_dn", 0)) for i in order]
    ts = product([np.eye(d)[1 if basis == "boson" else 0 if split and i >= L else e] for i, d, e in zip(order, dims, el)])
    path = write_mps(str(tmp_path / "s.h5"), ts, order, basis)
    state = MPS.load(path, inst)
    plan = B.Plan(state.tensor, len(order), MPS.mpo_for(inst, state).W, MB.charge_groups(basis, order, state.local_dims), need_charge=True)
    tracemalloc.start()
    plan.squared()
    peak = tracemalloc.get_traced_memory()[1] / 1e9
    tracemalloc.stop()
    assert peak < plan.square_gb() < 6 * peak
    held = MPS.mpo_for(inst, state).gb + plan.entries_gb() + plan.stored_gb()         # what stays in memory next to it
    need = held + plan.square_gb()
    card = MPS.evaluate(inst, path, n_samples=0, **QUIET)
    assert card["variance_total"] > 0 and card["cost"]["gb_square_operator"] == need
    made = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(B, "_square", lambda W: made.append(1))
        for limits, how in (({"max_gb_variance": 0.9 * need}, "auto"), ({"max_gb": 0.9 * need}, "auto"), ({"max_gb": 0.9 * need}, "yes"),
                            ({"max_gb": need - 0.1 * held}, "yes")):
            low = MPS.evaluate(inst, path, n_samples=0, limits=limits, variance=how, **QUIET)
            assert low["energy_total"] in (None, card["energy_total"]) and low["variance_total" if low["qualified"] else "energy_total"] is None
            if low["qualified"]:
                assert "operator of <H^2>" in low["variance_skipped"]
    assert not made


@pytest.mark.parametrize("fast", [True, False])
def test_second_moment_keeps_the_hard_limit(tmp_path, monkeypatch, fast):
    """The energy and the square of the operator fit, contracting <H^2> does not: no setting computes it past max_gb."""
    inst = BO.small_instance("Holstein/chain_8_P_f4_w1_g1")
    order, dims = layout(inst, "fermion-phonon", np.arange(8), 2)
    ts = random_state(inst, "fermion-phonon", order, dims, 24, np.random.default_rng(1))
    path = write_mps(str(tmp_path / "s.h5"), ts, order, "fermion-phonon")
    full = MPS.evaluate(inst, path, n_samples=0, variance="yes", fast=True, **QUIET)
    c = full["cost"]
    limit = 0.97 * c["gb_variance"]
    assert limit > max(c["gb_energy"], c["gb_square_operator"]) and full["variance_total"] > 0
    contract = B.contract
    monkeypatch.setattr(B, "contract", lambda plan, **kw: contract(plan, **kw) if plan.layers == 1 else pytest.fail("contracted"))
    for how in ("yes", "auto"):
        card = MPS.evaluate(inst, path, n_samples=0, limits={"max_gb": limit}, variance=how, fast=fast, **QUIET)
        assert card["qualified"] and card["energy_total"] == full["energy_total"]
        assert card["variance_total"] is None and "<H^2> needs" in card["variance_skipped"]


def test_blocks_of_the_state_within_the_limit(tmp_path, monkeypatch):
    """A state whose blocks do not fit is refused while it is read. The sector gate reads no second copy."""
    inst = BO.small_instance("Holstein/chain_8_P_f4_w1_g1")
    order, dims = layout(inst, "fermion-phonon", np.arange(8), 2)
    ts = random_state(inst, "fermion-phonon", order, dims, 48, np.random.default_rng(1))
    path = write_mps(str(tmp_path / "s.h5"), ts, order, "fermion-phonon")
    state, reads = MPS.load(path, inst), []
    mpo = MPS.mpo_for(inst, state)
    stored = B.Plan(state.tensor, 8, mpo.W, MB.charge_groups("fermion-phonon", order, state.local_dims), need_charge=True).stored_gb()
    read = MPS.MPSFile.tensor
    monkeypatch.setattr(MPS.MPSFile, "tensor", lambda self, k: reads.append(k) or read(self, k))
    card = MPS.evaluate(inst, path, n_samples=0, limits={"max_gb": mpo.gb + 0.5 * stored}, **QUIET)
    assert status(card)["size"] == "fail" and card["energy_total"] is None and "reading the state" in card["gates"][-1]["detail"]
    assert len(set(reads)) < 8
    reads.clear()
    card = MPS.evaluate(inst, path, n_samples=0, **QUIET)
    assert card["qualified"] and card["variance_total"] > 0 and sorted(reads) == list(range(8))


@pytest.mark.parametrize("fill", [0, 1])
def test_reading_a_tensor_within_the_limit(tmp_path, fill):
    """A tensor of 100 MB, nearly nothing on disk if it is empty: refused before it is read, or with room for it but not for the
    indices of its numbers, before those are made. The peak stays below the limit."""
    import tracemalloc
    import h5py
    inst = BO.small_instance("Holstein/chain_4_P_f2_w1_g1")
    path, chi, d = str(tmp_path / "s.h5"), 1400, 6
    ts = [np.ones((1, d, 2)), np.ones((2, d, chi)), np.ones((1, 1, 1)), np.ones((chi, d, 1))]
    write_mps(path, [t if k != 2 else np.zeros((chi, d, chi)) for k, t in enumerate(ts)], range(4), "fermion-phonon")
    with h5py.File(path, "a") as f:
        del f["tensors"]["2"]
        f["tensors"].create_dataset("2", shape=(chi, d, chi), dtype="f8", fillvalue=float(fill), chunks=(100, d, 100), compression="gzip")
    card = MPS.evaluate(inst, path, n_samples=0, limits={"max_gb": 1e-4}, **QUIET)                    # imports
    for limit in (0.1, 0.35):
        tracemalloc.start()
        card = MPS.evaluate(inst, path, n_samples=0, limits={"max_gb": limit}, **QUIET)
        peak = tracemalloc.get_traced_memory()[1] / 1e9
        tracemalloc.stop()
        assert status(card)["size"] == "fail" and card["energy_total"] is None and peak < limit, (limit, peak)


@pytest.mark.parametrize("cap", [0.004, 0.0075, 0.008, 0.012, 0.02])
def test_wide_bonds_with_one_number_within_the_limit(cap):
    """Bonds of 30,000 next to bonds of 1, one boson, one number a tensor: here the charges of the bonds are what takes memory."""
    import tracemalloc
    inst, n, chi = BO.small_instance("BoseHubbard/chain_20_P_b1_U1"), 20, [1] + [30000, 1] * 10
    state = MPS.MPSFile("", "", "boson", n, np.arange(n), chi, "float64", stored_dims=[2] * n, pads=MB.pads("boson", np.arange(n)))
    W, groups = MPS.mpo_for(inst, state).W, MB.charge_groups("boson", np.arange(n), state.local_dims)

    def tensor(k):
        a = np.zeros((chi[k], 2, chi[k + 1]))
        a[0, int(k == 3), 0] = 1.0
        return state._ready(a, k)
    B.Plan(tensor, n, W, groups, need_charge=True)                         # imports
    tracemalloc.start()
    try:
        made = bool(B.Plan(tensor, n, W, groups, need_charge=True, room=cap, dense=state.read_gb).names)
    except MemoryError:
        made = False
    peak = tracemalloc.get_traced_memory()[1] / 1e9
    tracemalloc.stop()
    assert peak < cap + 2e-4 and made == (cap > 0.01), (cap, peak, made)


@pytest.mark.parametrize("fill", ["nothing", "charges", "all"])
def test_neighbouring_wide_tensors_within_the_limit(tmp_path, fill):
    """One wide tensor after another: the one before is gone when the next is read. Whatever the limit, the peak of reading stays below
    it, or the state is refused."""
    import tracemalloc
    inst, chi, d = BO.small_instance("Holstein/chain_6_P_f3_w1_g1"), 160, 6
    ts, rng = [], np.random.default_rng(4)
    q = [np.zeros(1, int)] + [rng.permutation(np.arange(chi) % 4) for _ in range(5)] + [np.array([3])]
    for a, b in zip(q, q[1:]):
        t = rng.normal(size=(len(a), d, len(b)))
        if fill != "all":
            t *= a[:, None, None] + (np.arange(d) % 2)[None, :, None] == b[None, None]
        if fill == "nothing":
            t *= rng.random(t.shape) < 0.002
        ts.append(t)
    path = write_mps(str(tmp_path / "s.h5"), ts, range(6), "fermion-phonon")
    state = MPS.load(path, inst)
    mpo, groups = MPS.mpo_for(inst, state), MB.charge_groups("fermion-phonon", range(6), state.local_dims)

    def read(**kw):
        tracemalloc.start()
        try:
            return B.Plan(state.tensor, 6, mpo.W, groups, need_charge=True, **kw), tracemalloc.get_traced_memory()[1] / 1e9
        except MemoryError:
            return None, tracemalloc.get_traced_memory()[1] / 1e9
        finally:
            tracemalloc.stop()
    top = read()[1]
    made = []
    for f in (0.2, 0.5, 0.8, 0.9, 1.0, 1.1, 1.3, 1.6, 2.0, 3.0):
        plan, peak = read(room=f * top, dense=state.read_gb)
        assert peak < f * top + 2e-4, (f, peak, top)                       # 0.2 MB for lists
        made.append(plan is not None)
    assert made == sorted(made) and not made[0] and made[-1]


@pytest.mark.parametrize("spec,signs,energy", [("BoseHubbard/chain_4_A_b1_U0", 1, -2 ** 0.5), ("BoseHubbard/chain_4_P_b1_U0", 1, -2.0),
                                               ("BoseHubbard/chain_4_A_b1_U0", -1, 2 ** 0.5)])
def test_one_boson_on_a_ring(tmp_path, spec, signs, energy):
    """Closed form: the levels of one boson on a ring of 4 are -2 cos k, with k = pi / 4 lowest on the antiperiodic one."""
    inst, k = BO.small_instance(spec), np.pi / 4 if "_A_" in spec else 0.0
    order = [2, 0, 3, 1]
    c = [np.sqrt(0.5) * np.cos(k * i) * signs ** i if k else 0.5 for i in range(4)]        # sites 0..3, and -c on site 4 = 0 of the A ring
    ts = [np.array([[[1.0, 0.0], [0.0, c[i]]], [[0.0, 1.0], [0.0, 0.0]]]) for i in order]     # nobody yet, or the boson placed
    ts[0], ts[-1] = ts[0][:1], ts[-1][:, :, 1:]
    path = write_mps(str(tmp_path / "s.h5"), ts, order, "boson")
    card = MPS.evaluate(inst, path, n_samples=512, **QUIET)
    assert abs(card["energy_total"] - energy) < 1e-12 and abs(card["variance_total"]) < 1e-12 and card["qualified"]
    s = card["sampling"]                                                   # the sampled code has the same sign: no spread at all
    assert status(card)["sampling"] == "pass" and abs(s["mean_total"] - energy) < 1e-12 and s["stderr_total"] < 1e-12


def test_instance_count():
    assert len(ALL) == 80


def test_two_layouts_of_one_state(tmp_path):
    """Merging the two tensors of every site gives the other layout: same energy, variance and norm."""
    inst, rng = BO.small_instance("HubbardHolstein/chain_4_A_e4_U3_w2_g1"), np.random.default_rng(6)
    order = [x for i in (2, 0, 3, 1) for x in (i, 4 + i)]
    ts = random_state(inst, "electron-phonon-split", order, [4, 3] * 4, 2, rng)
    whole = [np.einsum("asb,bmc->amsc", a, b).reshape(a.shape[0], -1, b.shape[2]) for a, b in zip(ts[::2], ts[1::2])]
    a = evaluate(tmp_path, inst, "electron-phonon-split", order, ts)
    b = evaluate(tmp_path, inst, "electron-phonon", order[::2], whole)
    for key in ("energy_total", "variance_total", "log_norm"):
        assert abs(a[key] - b[key]) < 1e-10 * max(1, abs(a[key]))


def test_tenpy_writer(tmp_path):
    """A state of TeNPy's own sites, with its own energy for the same terms."""
    tenpy = pytest.importorskip("tenpy")
    from tenpy.networks.mps import MPS as TenpyMPS
    from tenpy.networks.site import BosonSite, SpinHalfFermionSite, set_common_charges
    from adapters.mps_tenpy import write_tenpy
    inst = BO.small_instance("HubbardHolstein/chain_4_O_e4_U3_w2_g1")
    f, b = SpinHalfFermionSite("N", "Sz"), BosonSite(3, conserve=None)
    set_common_charges([f, b], "independent")
    psi = TenpyMPS.from_product_state([f, b] * 4, ["up", "0", "full", "2", "empty", "1", "down", "0"], bc="finite")
    psi.canonical_form()
    rng = np.random.default_rng(0)
    from tenpy.algorithms.tebd import RandomUnitaryEvolution
    state = np.random.get_state()
    np.random.seed(int(rng.integers(1 << 30)))
    try:
        RandomUnitaryEvolution(psi, {"N_steps": 6, "trunc_params": {"chi_max": 40}}).run()
    finally:
        np.random.set_state(state)
    psi.norm = 1.0
    e = sum(2.0 * (psi.expectation_value("N", [2 * i + 1])[0] + 0) + 3.0 * psi.expectation_value("NuNd", [2 * i])[0]
            + 1.0 * np.real(psi.expectation_value_term([("Ntot", 2 * i), ("B", 2 * i + 1)]) * 2) for i in range(4))
    for i in range(3):
        for s in "ud":
            e -= 2 * np.real(psi.expectation_value_term([(f"Cd{s}", 2 * i), (f"C{s}", 2 * i + 2)]))
    path = write_tenpy(str(tmp_path / "t.h5"), psi, [i for i in range(4) for _ in "ab"], energy=float(np.real(e)),
                       instance_id=inst["instance_id"])
    card = MPS.evaluate(inst, path, **QUIET)
    assert set(status(card).values()) == {"pass"}, card["gates"]
    assert card["local_basis"] == "electron-phonon-split" and card["producer"].startswith("TeNPy")


def test_pair_probe_and_evidence(tmp_path):
    """run_pair.py on a listed instance passes; the same pair without samples or without the lower bound is no evidence."""
    import subprocess
    import sys
    inst = I.load("Holstein/chain_6_P_f1_w1_g1")
    order, dims = layout(inst, "fermion-phonon", np.arange(6), 4)
    rows, _, e, v = ED.ground(inst, 4)
    idx, sign = local_index(inst, "fermion-phonon", order, rows)
    psi = np.zeros(dims)
    psi[tuple(idx.T)] = v * sign
    write_mps(str(tmp_path / "s.h5"), from_vector(psi, dims), order, "fermion-phonon", energy=e)
    path = str(I.INSTANCES / "Holstein" / "chain_6_P_f1_w1_g1.json")

    def run(*cmd):
        return subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    r = run("op_verify.py", "probe", "--instance-file", path, "--mps", str(tmp_path / "s.h5"), "--seed", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    r = run("run_pair.py", "--instance-file", path, "--mps", str(tmp_path / "s.h5"), "--dir", str(tmp_path / "pair"))
    assert r.returncode == 0, r.stdout + r.stderr
    entry = json.loads((tmp_path / "pair" / "summary.json").read_text())
    assert entry["passed"] is True
    cards = [json.loads(p.read_text()) for p in sorted((tmp_path / "pair").glob("*.json")) if '"kind": "mps"' in p.read_text()]
    assert len(cards) == 2 and all(R.audit_card(inst, c, "A") == [] for c in cards)
    c = cards[0]
    assert not R.full_budget(inst, dict(c, sampling=dict(c["sampling"], n_samples=100), n_samples=100))
    for name in ("sampling", "floor"):
        assert R.audit_card(inst, dict(c, gates=[g for g in c["gates"] if g["name"] != name]), "A")
    n = inst["n_sites"]
    for bad in (dict(boson_cutoffs=None), dict(boson_cutoffs=[128] * n, boson_cutoff_min=128, boson_cutoff_max=128),
                dict(boson_cutoffs=c["boson_cutoffs"][:-1]), dict(boson_cutoff_min=-1), dict(boson_cutoff_max=999),
                dict(boson_cutoffs=[float(v) for v in c["boson_cutoffs"]]), dict(boson_cutoffs=[True] * n, boson_cutoff_min=1, boson_cutoff_max=1)):
        assert any("bosons on the sites" in e for e in R.audit_card(inst, dict(c, **bad), "A")), bad


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("left,right", [(30, 2), (2, 30)])
def test_dense_chunk_and_cost_use_both_mpo_bonds(layers, left, right):
    cl, cr, d = 5, 9, 3
    column = 3 * 16 * cl * d * 30 ** layers
    chunk, peak = MPS._dense_work(cl, cr, left, right, d, 16, 2 * column, layers)
    assert chunk == 2 and peak > 2 * column
    assert MPS._dense_work(cl, cr, left, right, d, 16, 0, layers) == (1, peak - column)
    assert MPS._dense_work(cl, cr, left, right, d, 16, 2e9, layers) == (cr, peak + (cr - 2) * column)
    cost = MPS.cost_estimate([cl, cr], [left, right], d, 16, 2 * column)
    assert cost["gb_energy" if layers == 1 else "gb_variance"] == peak / 1e9


def test_mps_respects_the_container_memory_limit(monkeypatch):
    from qrec_verify import rowbatch
    monkeypatch.setattr(rowbatch, "free_memory", lambda: 400_000_000)
    assert MPS.free_gb() == .4
