"""Phonons and bosons (qrec_verify/bosons.py) against an exact diagonalisation that shares only the bond list and the
parameters with it: Jordan-Wigner and oscillator matrices, multiplied out by Kronecker products. Needs NetKet:

    python -m pytest tests/test_bosons.py
"""

import json
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import eigsh

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import op_verify  # noqa: E402
from qrec_verify import bosons as B, external as EX, hamiltonians as Hm, instance as I, score as SC  # noqa: E402

# instance, largest number of bosons on a site in the exact diagonalisation
CASES = [("Holstein/chain_3_P_f1_w1_g1.2", 6), ("Holstein/chain_4_P_f2_w1_g0.8", 3),
         ("Holstein/chain_4_A_f2_w1_g0.8", 3), ("Holstein/chain_3_P_e2_w2_g1", 4),
         ("HubbardHolstein/chain_4_A_e4_U3_w2_g1", 2), ("HubbardHolstein/chain_3_O_e3_U4_w1_g0.5", 4),
         ("BoseHubbard/chain_5_P_b5_U3", 5), ("BoseHubbard/chain_4_A_b3_U2", 3), ("BoseHubbard/square_9_P_b2_U8.5", 2)]


def instance(iid: str) -> dict:
    """The instance that QMBL's id describes, without rows."""
    model, lat, n, b, kind, count, rest = re.fullmatch(r"(\w+)/(\w+?)_(\d+)_([PAO])_([feb])(\d+)((?:_[Uwg][\d.]+)+)",
                                                       iid).groups()
    k = int(count)
    fill = {"b": dict(N_b=k), "f": dict(spinless=True, N=k), "e": dict(spinless=False, N_up=(k + 1) // 2, N_dn=k // 2)}
    return dict(instance_id=iid, model=model, lattice=lat, n_sites=int(n), boundary=b, rows=[],
                params=dict(t=1, **{c: float(v) for c, v in re.findall(r"_([Uwg])([\d.]+)", rest)}, **fill[kind]))


def chain_of(ops):
    out = sparse.identity(1, format="csr")
    for m in ops:
        out = sparse.kron(out, m, format="csr")
    return out


def modes(count, a, string):
    """One annihilator per mode, with `string` on the modes before it."""
    one = sparse.identity(a.shape[0])
    return [chain_of([string] * k + [a] + [one] * (count - k - 1)) for k in range(count)]


def exact(inst, top):
    """(rows, index of each row in the product space, sparse H): the instance's sector, at most `top` bosons a site."""
    p, n, bs = B.params(inst), inst["n_sites"], B.bonds(inst)
    b = sparse.diags([np.sqrt(np.arange(1.0, top + 1))], [1], format="csr")
    b = modes(n, b, sparse.identity(top + 1))
    occupations = np.indices((top + 1,) * n).reshape(n, -1).T
    if inst["model"] == "BoseHubbard":
        H = sum(-s * (b[i].T @ b[j] + b[j].T @ b[i]) for i, j, s in bs)
        H = H + sparse.diags(0.5 * p["U"] * (occupations * (occupations - 1)).sum(axis=1))
        keep = np.flatnonzero(occupations.sum(axis=1) == p["n_b"])
        return occupations[keep], keep, sparse.csr_matrix(H)[keep][:, keep]
    counts = [c for c in (p["n_dn"], p["n_up"]) if c is not None]
    c = modes(n * len(counts), sparse.csr_matrix([[0.0, 1.0], [0.0, 0.0]]), sparse.diags([1.0, -1.0]))
    el = np.indices((2,) * len(c)).reshape(len(c), -1).T
    T = sum(-s * (c[k + i].T @ c[k + j] + c[k + j].T @ c[k + i]) for k in range(0, len(c), n) for i, j, s in bs)
    keep = np.flatnonzero(np.all(el.reshape(len(el), -1, n).sum(axis=2) == counts, axis=1))
    el, T = el[keep], sparse.csr_matrix(T)[keep][:, keep]
    occ = el.reshape(len(el), -1, n).sum(axis=1)
    H = sparse.kron(T + sparse.diags(p["U"] * np.sum(occ == 2, axis=1)), sparse.identity(len(occupations)))
    H = H + sparse.kron(sparse.identity(len(el)), sparse.diags(p["w"] * occupations.sum(axis=1)))
    H = H + sum(p["g"] * sparse.kron(sparse.diags(occ[:, i].astype(float)), b[i] + b[i].T) for i in range(n))
    size = len(occupations)
    return (np.concatenate([np.repeat(el, size, axis=0), np.tile(occupations, (len(el), 1))], axis=1),
            (keep[:, None] * size + np.arange(size)).ravel(), sparse.csr_matrix(H))


def ground(H):
    e, v = np.linalg.eigh(H.toarray()) if H.shape[0] < 500 else eigsh(H, k=1, which="SA", tol=1e-12)
    return float(e[0]), v[:, 0]


def table(inst, rows, index, psi, top):
    """A flax state with the amplitudes psi on the rows and 0 elsewhere."""
    base = np.where(np.arange(rows.shape[1]) < rows.shape[1] - inst["n_sites"], 2, top + 1)
    place = jnp.asarray(np.append(np.cumprod(base[::-1])[::-1][1:], 1))
    full = np.zeros(math.prod(base.tolist()))
    full[index] = psi
    full = jnp.asarray(full)

    def log_psi(p, x):
        x = x.astype(int)
        v = jnp.where(jnp.all(x < jnp.asarray(base), axis=-1), full[jnp.minimum(x @ place, len(full) - 1)], 0.0)
        return jnp.log(jnp.abs(v)) + 1j * jnp.pi * (v < 0)
    return EX._jax_module()(apply_fn=log_psi), {"params": {"tree": {}}}


def score(inst, state, second, n=16384):
    return SC.evaluate(inst, *state, seed=3, second=second, min_samples=n, max_hours=0.5, log=lambda *a: None)


@pytest.mark.parametrize("iid,top", CASES)
def test_operator_is_the_exact_matrix(iid, top):
    inst = instance(iid)
    rows, index, H = exact(inst, top)
    at = {tuple(r): k for k, r in enumerate(rows.tolist())}
    xp, mels = (np.asarray(v) for v in Hm.build(inst).hamiltonian.get_conn_padded(rows.astype(np.int8)))
    i, j, v, outside = [], [], [], 0
    for k in range(len(rows)):
        for y, m in zip(xp[k].tolist(), mels[k]):
            if m and tuple(y) in at:
                i, j, v = i + [k], j + [at[tuple(y)]], v + [m]
            elif m:                                             # one phonon more than the exact space holds
                assert max(y) == top + 1
    assert abs(sparse.csr_matrix((v, (i, j)), shape=H.shape) - H).max() < 1e-12
    assert B.floor(inst) < ground(H)[0] and B.known_state(inst)["pass"]


@pytest.mark.parametrize("iid,top,listed,tol", [("Holstein/chain_6_P_f1_w1_g1", 5, -2.4714776642, 1e-4),
                                                ("Holstein/chain_4_P_e4_w4_g2", 6, -10.292, 2e-3)])
def test_listed_energies(iid, top, listed, tol):
    """Conventions and units: two energies on QMBL's rows, a one-electron ED and a DMRG, approached from above."""
    assert 0 <= ground(exact(instance(iid), top)[2])[0] - listed < tol


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("iid,top", CASES)
def test_both_samplers(iid, top, second):
    """The ground state has zero variance; another state's energy is known by summation."""
    inst = instance(iid)
    rows, index, H = exact(inst, top)
    e0, v = ground(H)
    card = score(inst, table(inst, rows, index, v, top), second, 8192)
    assert card["qualified"] and abs(card["energy_total"] - e0) < 1e-7
    assert card["max_occupation"] == B.MAX_OCC and card["physics_gates"][0]["pass"]
    psi = v * np.exp(0.3 * np.random.default_rng(5).normal(size=len(v)) - 0.03 * rows.sum(axis=1) * rows[:, -1])
    e = float(psi @ (H @ psi) / (psi @ psi))
    card = score(inst, table(inst, rows, index, psi, top), second, 32768)
    assert e > e0 + 1e-3 and abs(card["energy_total"] - e) < 4.5 * card["sigma_total"] < 0.2


@pytest.mark.parametrize("second", [False, True])
def test_cutoff_cannot_lower_the_energy(monkeypatch, second):
    """One electron spread over the ring, its site's oscillator shifted by a = 6: much weight above a cutoff of 2.
    Sampling below the cutoff but counting psi(m + 1) above it gives `naive`, below the ground state. The verifier
    measures the cut state."""
    inst, top, a, n = instance("Holstein/chain_4_P_f1_w1_g1"), 2, 6.0, 4
    m = np.arange(top + 1)
    weight = a ** (2 * m) / np.array([math.factorial(k) for k in m])
    weight /= weight.sum()
    naive = -2 * weight[0] + float(np.sum(weight * (m - m / a - a)))
    cut = naive + weight[top] * a
    e0 = ground(exact(inst, 6)[2])[0]
    assert naive < e0 - 0.2 and cut > e0

    def log_psi(p, x):
        e, k = x[:, :n].astype(float), x[:, n:].astype(float)
        on = jnp.sum(e * k, axis=1)
        lp = on * jnp.log(a) - 0.5 * jax.scipy.special.gammaln(k + 1).sum(axis=1) + 1j * jnp.pi * on
        return jnp.where(jnp.sum((1 - e) * k, axis=1) > 0, -jnp.inf, lp)

    def fresh():                                                # MAX_OCC is compiled into the operator and the sampler
        B._OPERATOR.clear()
        jax.clear_caches()
    monkeypatch.setattr(B, "MAX_OCC", top)
    fresh()
    try:
        card = score(inst, (EX._jax_module()(apply_fn=log_psi), {"params": {"tree": {}}}), second, 32768)
    finally:
        fresh()
    assert abs(card["energy_total"] - cut) < 4.5 * card["sigma_total"] and card["energy_total"] > e0


@pytest.mark.parametrize("iid", ["Holstein/chain_60_O_e4_w1_g1", "HubbardHolstein/chain_504_A_e504_U2_w5_g3.16228",
                                 "BoseHubbard/square_400_P_b400_U16.8", "Holstein/chain_6_P_f3_w1_g0"])
def test_full_size(iid):
    inst = instance(iid)
    assert B.known_state(inst)["pass"] and I.per_site_divisor(inst) == inst["n_sites"]
    assert I.expected_dof(inst) == int(re.search(r"_[feb](\d+)", iid)[1])


def test_almost_full_sites():
    """One boson short of 127 on all three sites, psi = 1 on the three rows. Most random starts would not fit a byte."""
    inst = instance("BoseHubbard/chain_3_O_b380_U1")
    state = EX._jax_module()(apply_fn=lambda p, x: jnp.zeros(len(x), complex)), {"params": {"tree": {}}}
    for second in (False, True):
        card = score(inst, state, second, 8192)
        want = 127 * 126 + 126 * 125 / 2 - 127 * 4 / 3
        assert card["qualified"] and abs(card["energy_total"] - want) < 4.5 * card["sigma_total"] < 10


def test_energy_below_the_floor_fails(monkeypatch):
    inst = instance("BoseHubbard/chain_4_O_b2_U1")
    rows, index, H = exact(inst, 2)
    e0, v = ground(H)
    monkeypatch.setattr(B, "floor", lambda inst: e0 + 0.1)
    card = score(inst, table(inst, rows, index, v, 2), False, 8192)
    assert card["status"] == "fail" and not card["qualified"]


@pytest.mark.parametrize("change", [dict(boundary="PA"), dict(lattice="square"), dict(params=dict(t=2)),
                                    dict(params=dict(V=2)), dict(params=dict(w=0)), dict(params=dict(N=7)),
                                    dict(params=dict(spinless=False))])
def test_other_hamiltonians_are_refused(change):
    inst = instance("Holstein/chain_6_P_f1_w1_g1")
    with pytest.raises(ValueError):
        Hm.build(dict(inst, **dict(change, params=dict(inst["params"], **change.get("params", {})))))


def test_command_line(tmp_path):
    """Two bosons on three sites, psi = 1 on every row: E = <H> = sum of all elements / number of rows."""
    inst = instance("BoseHubbard/chain_3_P_b2_U1")
    H = exact(inst, 2)[2]
    f, state = tmp_path / "instance.json", tmp_path / "state.py"
    f.write_text(json.dumps(inst))
    state.write_text("import numpy as np\n\n\ndef ones(*_):\n    return lambda x: np.zeros(len(x), complex)\n")
    cards = [str(tmp_path / f"{k}.json") for k in (1, 2)]
    assert op_verify.main(["neel-check", "--instance-file", str(f)]) == 0
    for k, more in ((1, []), (2, ["--second"])):
        assert op_verify.main(["score", "--instance-file", str(f), "--state", f"python:{state}:ones", "--seed", str(k),
                               "--min-samples", "16384", "--out", cards[k - 1], *more]) == 0
    assert op_verify.main(["combine", "--instance-file", str(f), *cards, "--out", str(tmp_path / "pair.json")]) == 0
    pair = json.loads((tmp_path / "pair.json").read_text())
    assert pair["second_sampler"] and abs(pair["energy_total"] - H.sum() / H.shape[0]) < 4 * pair["sigma_total"]
