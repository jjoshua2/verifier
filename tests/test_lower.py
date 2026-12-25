"""Certified lower bounds (qrec_verify/lower, LOWER_BOUNDS.md): exact small systems, and certificates that must fail.

    python -m pytest tests/test_lower.py                 (about a minute; numpy, scipy and pytest)
    QMBL_LOWER_FULL=1 python -m pytest tests/test_lower.py    (adds the open Hubbard examples, about 30 s each)
"""

import copy
import itertools
import json
import os
import pathlib
import subprocess
import sys
from fractions import Fraction as F

import numpy as np
import pytest
from scipy.sparse import csr_matrix, identity, kron
from scipy.sparse.linalg import eigsh

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qrec_verify import lower as LB  # noqa: E402
from qrec_verify.lower import certificate as C, lattice_cluster as LC, registry  # noqa: E402
from qrec_verify.lower.positivity import positive_definite  # noqa: E402

EXAMPLES = ROOT / "certificates" / "lower"


def instance(iid) -> bytes:
    return (ROOT / "instances" / f"{iid}.json").read_bytes()


def example(iid) -> dict:
    return json.loads((EXAMPLES / f"{iid.replace('/', '_')}.json").read_text())


def run(raw, cert) -> dict:
    r = LB.verify(raw, cert if isinstance(cert, bytes) else json.dumps(cert).encode())
    assert r["verified"] == (r["code"] == "verified") == (r["reason"] is None)
    json.loads(LB.to_json(r))
    return r


def refused(raw, cert, code) -> str:
    r = run(raw, cert)
    assert not r["verified"] and r["code"] == code, (r["code"], r["reason"])
    return r["reason"]


def certify(raw, clusters, total) -> dict:
    """A certificate bound to `raw` by the verifier's own binding, as an author (or an attacker) would write it."""
    cert = LB.binding(raw, "lattice-cluster")
    div = F(cert["problem"]["units"]["per_site_divisor"])
    cert["claim"] = {"energy_total": str(total), "energy_per_site": str(total / div)}
    cert["proof"]["clusters"] = clusters
    return cert


def made_up(lattice, n, boundary, Nf, U, model="Hubbard") -> bytes:
    return json.dumps({"instance_id": f"{model}/{lattice}_{n}_{boundary}_{Nf}_{U}", "model": model, "lattice": lattice,
                       "n_sites": n, "boundary": boundary, "params": {"Nf": Nf, "U": U}, "rows": []}).encode()


# ---- independent operators: Jordan-Wigner matrices on the full Fock space ----------------------------------------------

def fock(n):
    """c[(site, spin)] on 2 n orbitals, as Kronecker products; nothing of qrec_verify is used."""
    z, a = csr_matrix(np.diag([1.0, -1.0])), csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    out = {}
    for q in range(2 * n):
        m = identity(1, format="csr")
        for k in range(2 * n):
            m = kron(m, z if k < q else a if k == q else identity(2), format="csr")
        out[(q % n, q // n)] = m
    return out


def fock_term(c, kind, i, j=None):
    num = lambda k, s: c[k, s].T @ c[k, s]  # noqa: E731
    if kind == "n":
        return num(i, 0) + num(i, 1)
    if kind == "docc":
        return num(i, 0) @ num(i, 1)
    if kind == "nn":
        return fock_term(c, "n", i) @ fock_term(c, "n", j)
    if kind == "hop":
        h = sum(c[i, s].T @ c[j, s] for s in (0, 1))
        return -(h + h.T)
    if kind == "pair":
        p = lambda k: c[k, 1] @ c[k, 0]  # noqa: E731
        return p(i).T @ p(j) + p(j).T @ p(i)
    sp = lambda k: c[k, 0].T @ c[k, 1]  # noqa: E731
    sz = lambda k: num(k, 0) - num(k, 1)  # noqa: E731
    return 2 * (sp(i) @ sp(j).T + sp(j) @ sp(i).T) + sz(i) @ sz(j)


def in_sector(c, op, n, n_up, n_dn):
    up = sum(c[k, 0].T @ c[k, 0] for k in range(n)).diagonal()
    dn = sum(c[k, 1].T @ c[k, 1] for k in range(n)).diagonal()
    keep = np.flatnonzero((up == n_up) & (dn == n_dn))
    return op.tocsr()[keep][:, keep]


def hubbard_e0(n, bonds, U, n_up, n_dn):
    c = fock(n)
    H = sum(s * fock_term(c, "hop", i, j) for i, j, s in bonds) + U * sum(fock_term(c, "docc", i) for i in range(n))
    H = in_sector(c, H, n, n_up, n_dn)
    return np.linalg.eigvalsh(H.toarray())[0] if H.shape[0] < 1000 else eigsh(H, k=1, which="SA", tol=1e-10)[0][0]


@pytest.mark.parametrize("kind", LC.TERMS["fermion"])
def test_fermion_terms_match_jordan_wigner(kind):
    """Every term's spectrum with a generic background, in every sector, and its integer matrix entries."""
    n, c = 4, fock(4)
    rng = np.random.default_rng(5)
    bg = {("hop", 0, 1): 3, ("hop", 1, 2): -5, ("hop", 2, 3): 2, ("hop", 0, 3): 7, ("docc", 0): 4, ("n", 2): -3}
    sites = [(1, 3), (0, 2), (0, 1)] if LC.TERMS["fermion"][kind] == 2 else [(1,), (3,)]
    terms = dict(bg)
    for s in sites:
        terms[(kind, *s)] = terms.get((kind, *s), 0) + int(rng.integers(3, 9))
    op = sum(v * fock_term(c, *t) for t, v in terms.items())
    for N in range(2 * n + 1):
        S = LC.FermionSector(n, N)
        own = LC.sector_matrix(S, terms, 11).toarray()
        ref = in_sector(c, op, n, (N + 1) // 2, N // 2).toarray() - 11 * np.eye(S.dim)
        assert np.allclose(np.linalg.eigvalsh(own.astype(float)), np.linalg.eigvalsh(ref), atol=1e-9)
        # every multiplet shows up at the smallest |S^z|: no other sector goes lower
        low = np.linalg.eigvalsh(own.astype(float))[0]
        for up in range(max(0, N - n), min(n, N) + 1):
            assert np.linalg.eigvalsh(in_sector(c, op, n, up, N - up).toarray())[0] - 11 >= low - 1e-9


def test_symmetry_blocks_are_the_whole_sector():
    """On a 2 x 3 cluster the blocks' eigenvalues are, together, the sector's; a wrong symmetry is refused."""
    n = 6
    terms = {("hop", i, j): 2 for i, j in ((0, 1), (1, 2), (3, 4), (4, 5))}
    terms.update({("hop", i, i + 3): 3 for i in range(3)})
    terms.update({("docc", i): 9 for i in range(n)})
    perms = [(3, 4, 5, 0, 1, 2), (2, 1, 0, 5, 4, 3)]
    for N in (3, 6, 7):
        S = LC.FermionSector(n, N)
        M = LC.sector_matrix(S, terms, 0)
        got = []
        for _, B in LC.blocks(S, M, perms):
            norm = np.array([1.0] * len(B))
            assert np.array_equal(B, B.T)
            got.append((B, norm))
        assert sum(len(B) for B, _ in got) == S.dim
        # V is orthogonal, not normalised: compare through the blocks of the identity
        one = LC.sector_matrix(S, {}, -1)
        ev = []
        for (B, _), (_, G) in zip(got, LC.blocks(S, one, perms)):
            g = 1 / np.sqrt(np.diagonal(G))
            ev += list(np.linalg.eigvalsh(B * g[:, None] * g[None, :]))
        assert np.allclose(sorted(ev), np.linalg.eigvalsh(M.toarray().astype(float)), atol=1e-8)
        with pytest.raises(LB.Rejected, match="commute"):
            list(LC.blocks(S, M, [(1, 0, 2, 3, 4, 5)]))
        with pytest.raises(LB.Rejected, match="square"):
            list(LC.blocks(S, M, [(1, 2, 0, 4, 5, 3)]))
    # two involutions that commute with M but not with each other
    square = {("ss", i, j): 1 for i, j in ((0, 1), (1, 2), (2, 3), (0, 3))}
    S = LC.SpinSector(4)
    with pytest.raises(LB.Rejected, match="commute with each other|split"):
        list(LC.blocks(S, LC.sector_matrix(S, square, -20), [(0, 3, 2, 1), (1, 0, 3, 2)]))


# ---- positivity --------------------------------------------------------------------------------------------------------

def exactly_positive(B) -> bool:
    A = [[F(int(x)) for x in r] for r in B]
    for k in range(len(A)):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, len(A)):
            f = A[i][k] / A[k][k]
            A[i] = [x - f * y for x, y in zip(A[i], A[k])]
    return True


def test_positivity_against_exact_elimination():
    rng = np.random.default_rng(1)
    proved = 0
    for trial in range(150):
        n = int(rng.integers(1, 14))
        G = rng.integers(-9, 10, size=(n, n + int(rng.integers(0, 3))))
        B = (G @ G.T - int(rng.integers(0, 40)) * np.eye(n, dtype=np.int64)).astype(np.int64)
        ok, _ = positive_definite(B)
        assert not ok or exactly_positive(B)
        proved += ok
        if exactly_positive(B) and np.linalg.eigvalsh(B.astype(float))[0] > 1e-3:
            assert ok
    assert 30 < proved < 150


def test_positivity_refuses():
    assert positive_definite(np.array([[1]]))[0]
    for B in ([[0]], [[-1]], [[1, 1], [1, 1]], [[1, 2], [2, 1]], [[2, 1], [0, 2]], [[2 ** 53]],
              [[1, 2 ** 62], [2 ** 62, 1]], [[1, -2 ** 63], [-2 ** 63, 1]]):
        assert not positive_definite(np.array(B, dtype=np.int64))[0], B
    with pytest.raises(ValueError):
        positive_definite(np.eye(2))
    # a large matrix that is positive but for one direction, by 1 part in 10^6
    rng = np.random.default_rng(2)
    v = rng.integers(-3, 4, size=300)
    v[0] = 1
    B = (int(v @ v) * np.eye(300, dtype=np.int64) - np.outer(v, v)) * 1000          # singular
    assert not positive_definite(B)[0]
    assert positive_definite(B + 10 * np.eye(300, dtype=np.int64))[0]
    assert not positive_definite(B - np.eye(300, dtype=np.int64))[0]


# ---- true certificates ---------------------------------------------------------------------------------------------------

def test_whole_cell_reaches_the_exact_energy():
    """J1J2/square_16_P_0.5: the bound is below QMBL's exact energy by 1e-5 of it."""
    r = run(instance("J1J2/square_16_P_0.5"), example("J1J2/square_16_P_0.5"))
    assert r["verified"]
    exact, low = r["comparison"]["exact_total"], F(r["proved"]["energy_total"])
    assert low < exact and exact - float(low) < 4e-4
    assert F(r["claim"]["energy_total_float"]) <= F(r["claim"]["energy_total"])
    assert r["claim"]["energy_per_site"] == "-4229/8000"            # S.S: total / (4 N)


def kagome12(lower):
    raw = instance("Heisenberg/kagome-2x2_12_P")
    _, H = LC.hamiltonian(C.read_instance(raw))
    cl = {"n_sites": 12, "weight": 1, "lower": lower, "terms": [[*t, str(v)] for t, v in H.items()],
          "maps": [list(range(12))]}
    return raw, cl


def test_kagome_12_and_the_smallest_overclaim():
    """Without symmetries; E0 = -21.7795009: a bound 1e-3 below is proved, one 1e-4 above is not."""
    raw, cl = kagome12("-43561/2000")
    assert run(raw, certify(raw, [cl], F(-43561, 2000)))["verified"]
    raw, cl = kagome12("-217794/10000")
    assert "positive" in refused(raw, certify(raw, [cl], F(-217794, 10000)), "not_positive")


def test_open_pyrochlore_example():
    """The star of five tetrahedra, on an instance with no exact energy: -29971/50000 per site (proof PY16)."""
    r = run(instance("Heisenberg/pyrochlore-2x2x3_48_P"), example("Heisenberg/pyrochlore-2x2x3_48_P"))
    assert r["verified"] and r["proved"]["energy_per_site"] == "-29971/50000"
    assert r["comparison"]["gap_to_lowest_per_site"] > 0


@pytest.mark.skipif(not os.environ.get("QMBL_LOWER_FULL"), reason="30 s each; set QMBL_LOWER_FULL=1")
@pytest.mark.parametrize("iid", ["Hubbard/square_64_P_28_8", "Hubbard/rectangular-8x16_128_P_56_8"])
def test_open_hubbard_examples(iid):
    r = run(instance(iid), example(iid))
    assert r["verified"] and r["proved"]["energy_per_site"] == "-2300621/2400000"


def ladder(raw, bonds, n, Nf, U, mu):
    """The whole cell as one cluster with a chemical potential: bound = min_N (E(N) - mu N) + mu 2 Nf."""
    es = []
    for N in range(2 * n + 1):
        es.append(hubbard_e0(n, bonds, U, (N + 1) // 2, N // 2) - mu * N)
    c = F(int(np.floor((min(es) - 2e-4) * 10 ** 5)), 10 ** 5)
    cl = {"n_sites": n, "weight": 1, "lower": str(c), "maps": [list(range(n))],
          "terms": [["hop", i, j, s] for i, j, s in bonds] + [["docc", i, U] for i in range(n)]
          + [["n", i, str(-mu)] for i in range(n)]}
    return certify(raw, [cl], c + mu * 2 * Nf)


OPEN_2X3 = [(0, 1, 1), (1, 2, 1), (3, 4, 1), (4, 5, 1), (0, 3, 1), (1, 4, 1), (2, 5, 1)]


@pytest.mark.parametrize("boundary, bonds", [
    ("O", OPEN_2X3),
    ("OP", OPEN_2X3 + [(0, 2, 1), (3, 5, 1)]),
    ("OA", OPEN_2X3 + [(0, 2, -1), (3, 5, -1)])])
def test_small_hubbard_cells(boundary, bonds):
    """Half-filled 2 x 3 cells, open, periodic and antiperiodic: within 1e-3 of the independent exact energy."""
    raw = made_up("rectangular-2x3", 6, boundary, 3, 8)
    cert = ladder(raw, bonds, 6, 3, 8, F(4))
    r = run(raw, cert)
    e0 = hubbard_e0(6, bonds, 8, 3, 3)
    assert r["verified"], r["reason"]
    assert 0 < e0 - float(F(r["proved"]["energy_total"])) < 1e-3
    # the same proof is no proof for another boundary
    other = made_up("rectangular-2x3", 6, "OA" if boundary != "OA" else "OP", 3, 8)
    refused(other, cert, "problem_mismatch")
    cert2 = certify(other, cert["proof"]["clusters"], F(cert["claim"]["energy_total"]))
    assert "hop" in refused(other, cert2, "invalid_witness")


def test_clusters_across_an_antiperiodic_seam():
    """2 x 4, y antiperiodic: open 2 x 3 clusters at the four y, with a sign on the sites past the seam."""
    raw = made_up("rectangular-2x4", 8, "OA", 4, 8)
    maps = [[x * 4 + (y + d) % 4 for x in range(2) for d in range(3)] for y in range(4)]
    signs = [[-1 if y + d >= 4 else 1 for x in range(2) for d in range(3)] for y in range(4)]
    terms = [["hop", i, j, "1/2"] for i, j in ((0, 1), (1, 2), (3, 4), (4, 5))]
    terms += [["hop", i, i + 3, "1/3"] for i in range(3)]
    terms += [["docc", i, "8/3"] for i in range(6)] + [["n", i, "-4/3"] for i in range(6)]
    cl = {"n_sites": 6, "weight": 1, "lower": "-10", "terms": terms, "maps": maps, "signs": signs,
          "symmetries": [[3, 4, 5, 0, 1, 2], [2, 1, 0, 5, 4, 3]]}
    r = run(raw, certify(raw, [cl], F(-40 + 32)))
    assert r["verified"], r["reason"]
    bonds = [(x * 4 + y, x * 4 + y + 1, 1) for x in (0, 1) for y in range(3)] + [(0, 3, -1), (4, 7, -1)] + \
        [(y, y + 4, 1) for y in range(4)]
    assert -8 < hubbard_e0(8, bonds, 8, 4, 4)
    plain = {k: v for k, v in cl.items() if k != "signs"}
    refused(raw, certify(raw, [plain], F(-8)), "invalid_witness")


# ---- false certificates ----------------------------------------------------------------------------------------------------

J, PY, HB = "J1J2/square_16_P_0.5", "Heisenberg/pyrochlore-2x2x3_48_P", "Hubbard/square_64_P_28_8"


def test_wrong_geometry():
    hub, py = example(HB), example(PY)
    # unchanged certificate, other lattices
    refused(instance("Hubbard/rectangular-4x16_64_P_28_8"), hub, "problem_mismatch")
    refused(instance("Heisenberg/pyrochlore-2x2x4_64_P"), py, "problem_mismatch")
    refused(instance(J), py, "problem_mismatch")
    refused(instance("J1J2/square_16_P_0.2"), example(J), "problem_mismatch")
    # bound afresh to the other lattice: 64 sites, 56 electrons, U = 8, but 4 x 16
    raw = instance("Hubbard/rectangular-4x16_64_P_28_8")
    refused(raw, certify(raw, hub["proof"]["clusters"], F(hub["claim"]["energy_total"])), "invalid_witness")
    raw = instance("J1J2/square_16_P_0.2")
    ex = example(J)
    refused(raw, certify(raw, ex["proof"]["clusters"], F(ex["claim"]["energy_total"])), "invalid_witness")
    # the problem block alone rewritten, the Hamiltonian's hash left
    c2 = copy.deepcopy(ex)
    c2["problem"] = LB.binding(raw, "lattice-cluster")["problem"]
    refused(raw, c2, "problem_mismatch")


def test_altered_instance_file():
    inst = json.loads(instance(J))
    for change in ({"boundary": "O"}, {"params": {"J2": 0.50001}}, {"n_sites": 25}):
        raw = json.dumps({**inst, **change}).encode()
        assert "verifier's copy" in refused(raw, example(J), "problem_mismatch")
    refused(json.dumps({**inst, "twist": [0, 0.5]}).encode(), example(J), "unsupported_problem")
    # rows, notes and the way a number is written are not the problem
    raw = json.dumps({**inst, "rows": [], "n_sites": 16, "coverage": []}).replace("0.5}", "5e-1}").encode()
    assert run(raw, example(J))["verified"]


def test_wrong_sector():
    hub = example(HB)
    c = copy.deepcopy(hub)
    c["problem"]["sector"] = {"n_up": "29", "n_dn": "27"}
    assert "sector" in refused(instance(HB), c, "problem_mismatch")
    # the same clusters bound to other fillings prove another number: the chemical potential enters with N
    inst = json.loads(instance(HB))
    for Nf in (24, 27):
        raw = json.dumps({**inst, "instance_id": f"Hubbard/made_up_{Nf}", "params": {"Nf": Nf, "U": 8}}).encode()
        refused(raw, hub, "problem_mismatch")
        refused(raw, certify(raw, hub["proof"]["clusters"], F(hub["claim"]["energy_total"])), "claim_not_proved")


def test_altered_witness():
    raw, base = instance(PY), example(PY)
    cl = base["proof"]["clusters"][0]

    def with_(**kw):
        c = copy.deepcopy(base)
        c["proof"]["clusters"][0].update(kw)
        return c

    t = copy.deepcopy(cl["terms"])
    t[0][-1] = "300001/100000"
    refused(raw, with_(terms=t), "invalid_witness")
    refused(raw, with_(terms=t[1:]), "invalid_witness")
    refused(raw, with_(maps=cl["maps"][1:]), "invalid_witness")
    refused(raw, with_(maps=[cl["maps"][0]] + cl["maps"][:-1]), "invalid_witness")
    m = copy.deepcopy(cl["maps"])
    m[3][5], m[3][8] = m[3][8], m[3][5]
    refused(raw, with_(maps=m), "invalid_witness")
    m = copy.deepcopy(cl["maps"])
    m[0][1] = m[0][0]                                            # a map that is not injective
    refused(raw, with_(maps=m), "invalid_witness")
    m[0][1] = -1
    refused(raw, with_(maps=m), "invalid_witness")
    refused(raw, with_(weight="-1/7"), "invalid_witness")
    refused(raw, with_(weight="1/6"), "invalid_witness")
    refused(raw, with_(symmetries=[[1, 0] + list(range(2, 16))]), "invalid_witness")
    refused(raw, with_(signs=[[1] * 16] * len(cl["maps"])), "invalid_witness")
    refused(raw, with_(terms=cl["terms"] + [["ssss", 0, 1, 2, 3, 1]]), "invalid_witness")
    refused(raw, with_(terms=cl["terms"] + [cl["terms"][0]]), "invalid_witness")
    refused(raw, with_(result="PROVED"), "malformed")
    # terms that cancel nowhere: a negative operator hidden on one site pair of one map
    c = copy.deepcopy(base)
    c["proof"]["clusters"].append({"n_sites": 2, "weight": 1, "lower": "3", "terms": [["ss", 0, 1, "-3"]],
                                   "maps": [[0, 1]]})
    refused(raw, c, "invalid_witness")


def test_dishonest_bound():
    raw, base = instance(J), example(J)
    c = copy.deepcopy(base)
    c["claim"] = {"energy_total": "-33", "energy_per_site": "-33/64"}
    refused(raw, c, "claim_not_proved")
    c["proof"]["clusters"][0]["lower"] = "-33"                   # above E0 = -33.8317: the matrix has a negative eigenvalue
    refused(raw, c, "not_positive")
    c["proof"]["clusters"][0]["lower"] = "-33831/1000"            # by 7e-4
    c["claim"] = {"energy_total": "-33831/1000", "energy_per_site": str(F(-33831, 64000))}
    refused(raw, c, "not_positive")
    c = copy.deepcopy(base)                                      # a weaker claim than the proof is a true one
    c["claim"] = {"energy_total": "-40", "energy_per_site": "-5/8"}
    r = run(raw, c)
    assert r["verified"] and F(r["proved"]["energy_total"]) > F(r["claim"]["energy_total"]) == -40


def test_empty_clusters_prove_nothing():
    raw = instance(J)
    refused(raw, certify(raw, [], F(-1)), "malformed")
    refused(raw, certify(raw, [{"n_sites": 1, "weight": 1, "lower": 0, "terms": [], "maps": []}], F(0)),
            "invalid_witness")


def test_unsupported_checker_and_schema():
    raw, base = instance(J), example(J)
    for name in ("lean", "python:my_checker.py:check", "../../evil", ""):
        c = copy.deepcopy(base)
        c["proof"]["type"] = name
        assert "no checker" in refused(raw, c, "unsupported_proof_type")
    c = copy.deepcopy(base)
    c["schema"] = "qmbl-lower-certificate/2"
    refused(raw, c, "unsupported_schema")
    raw = json.dumps({"instance_id": "HEG3D/x", "model": "HEG3D", "lattice": "sc", "n_sites": 14, "boundary": "P",
                      "params": {"rs": 1}, "rows": []}).encode()
    refused(raw, base, "unsupported_problem")
    raw = json.dumps({**json.loads(instance(HB)), "instance_id": "Hubbard/tp", "params": {"Nf": 28, "U": 8, "t2": -0.2}})
    refused(raw.encode(), example(HB), "problem_mismatch")
    with pytest.raises(LB.Rejected, match="sign convention"):
        LB.binding(raw.encode(), "lattice-cluster")


def test_normalisation():
    raw, base = instance(J), example(J)
    E = F(base["claim"]["energy_total"])
    for total, site in ((E, E / 16), (E / 4, E / 64), (E, E)):     # Pauli per site, S.S total, no divisor
        c = copy.deepcopy(base)
        c["claim"] = {"energy_total": str(total), "energy_per_site": str(site)}
        refused(raw, c, "units_mismatch")
    c = copy.deepcopy(base)                                      # S.S throughout, consistent and four times too high
    c["claim"] = {"energy_total": str(E / 4), "energy_per_site": str(E / 256)}
    refused(raw, c, "claim_not_proved")
    c = copy.deepcopy(base)
    c["problem"]["units"]["per_site_divisor"] = "16"
    refused(raw, c, "units_mismatch")
    c = copy.deepcopy(base)                                      # clusters in S.S units
    c["proof"]["clusters"][0]["terms"] = [[k, i, j, str(F(v) / 4)] for k, i, j, v in base["proof"]["clusters"][0]["terms"]]
    refused(raw, c, "invalid_witness")


def test_malformed_files():
    raw, base = instance(J), example(J)
    text = json.dumps(base)
    for bad in (b"", b"[]", b"{", b"\xff\xfe", b"[" * 100000, text.replace('"-4229/125"', "-33.832").encode(),
                text.replace('"-4229/125"', "NaN").encode(), text.replace('"-4229/125"', '"-4229/0"').encode(),
                text.replace('"-4229/125"', '"1e3"').encode(), text.replace('"-4229/125"', "true").encode(),
                text.replace('"claim"', '"claim": {}, "claim"', 1).encode()):
        refused(raw, bad, "unsupported_schema" if bad == b"{}" else "malformed")
    for k in ("problem", "claim", "proof"):
        refused(raw, {a: b for a, b in base.items() if a != k}, "malformed")
    refused(raw, {**base, "verified": True}, "malformed")
    refused(raw, {**base, "problem": {**base["problem"], "note": "x"}}, "problem_mismatch")
    refused(b"{}", base, "malformed")
    c = copy.deepcopy(base)
    c["proof"]["clusters"][0]["n_sites"] = 40
    refused(raw, c, "resource_limit")


def test_a_bound_above_a_listed_energy_is_not_a_result():
    inst = json.loads(instance(J))
    inst["rows"].append({"energy": -35.0, "sigma": None, "bound_type": "variational", "method": "wrong units"})
    r = run(json.dumps(inst).encode(), example(J))
    assert r["code"] == "conflicts_with_known_energy" and r["comparison"]["conflicts"][0]["energy_total"] == -35.0
    inst["rows"][-1]["defect"] = "flagged"
    assert run(json.dumps(inst).encode(), example(J))["verified"]


def test_an_error_inside_a_checker_is_a_refusal(monkeypatch):
    def boom(*a):
        raise ZeroDivisionError("x")
    monkeypatch.setitem(registry.CHECKERS, "lattice-cluster",
                        registry.Checker("0", "", LC.supports, LC.describe, LC.bind, boom, ()))
    refused(instance(J), example(J), "internal_error")


def test_command_line(tmp_path):
    def cli(*a):
        return subprocess.run([sys.executable, str(ROOT / "op_verify.py"), *map(str, a)], capture_output=True, text=True)
    inst, cert = ROOT / "instances" / f"{J}.json", EXAMPLES / f"{J.replace('/', '_')}.json"
    p = cli("lower-check", "--instance-file", inst, "--certificate", cert, "--out", tmp_path / "r.json")
    assert p.returncode == 0 and json.loads(p.stdout) == json.loads((tmp_path / "r.json").read_text())
    assert json.loads(p.stdout)["verified"] is True
    p = cli("lower-check", "--instance-file", ROOT / "instances/J1J2/square_16_P_0.2.json", "--certificate", cert)
    assert p.returncode == 1 and json.loads(p.stdout)["code"] == "problem_mismatch"
    p = cli("lower-bind", "--instance-file", inst)
    assert p.returncode == 0 and json.loads(p.stdout)["problem"] == example(J)["problem"]
    assert cli("lower-bind", "--instance-file", inst, "--proof-type", "none").returncode == 1


def test_hamiltonian_table_against_netket():
    """The exact table that a certificate is held against is the operator that `score` samples."""
    pytest.importorskip("netket")
    from qrec_verify import hamiltonians as Hm
    for raw, sector in ((made_up("rectangular-3x3", 9, "PA", 2, 8), LC.FermionSector(9, 4)),
                        (instance("Heisenberg/kagome-2x2_12_P"), LC.SpinSector(12))):
        inst = C.read_instance(raw)
        _, H = LC.hamiltonian(inst)
        own = LC.sector_matrix(sector, {k: int(v) for k, v in H.items()}, 0).astype(float)
        ref = Hm.build(json.loads(raw)).hamiltonian.to_sparse()
        assert own.shape == ref.shape
        a, b = (np.linalg.eigvalsh(np.asarray(x.todense()).real) for x in (own, ref))
        assert np.allclose(a, b, atol=1e-9)


def test_every_example_is_bound_to_its_shipped_instance():
    files = sorted(EXAMPLES.glob("*.json"))
    assert len(files) == 4
    for f in files:
        cert = json.loads(f.read_text())
        own = LB.binding(instance(cert["problem"]["instance_id"]), cert["proof"]["type"])
        assert cert["problem"] == own["problem"]
        assert cert["proof"]["hamiltonian_sha256"] == own["proof"]["hamiltonian_sha256"]


def test_spin_term_is_the_pauli_product():
    s = [np.array(m, dtype=complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    pair = sum(np.kron(a, a) for a in s).real
    S = LC.SpinSector(2)
    assert np.array_equal(LC.sector_matrix(S, {("ss", 0, 1): 1}, 0).toarray(), pair[1:3, 1:3])
    assert set(itertools.chain(*LC.TERMS.values())) == {"ss", "hop", "nn", "pair", "docc", "n"}
