"""The Laplacian of an exported state from its second export, many directions at a time (isolate.SecondDerivatives).

    python -m pytest tests/test_shared_derivatives.py
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from qrec_verify import continuum as C, external as EX, instance as I, isolate as ISO, molecule as M, research as R  # noqa: E402

INST = dict(instance_id="HEG3D/sc_7_P_7_0_5", model="HEG3D", lattice="sc", boundary="P", n_sites=7, rows=[],
            params=dict(N_up=7, N_dn=0, rs=5.0, twist="Gamma"))
HEAD = '''
import jax, jax.numpy as jnp, numpy as np
L = (7 * 4 * np.pi / 3) ** (1 / 3) * 5.0
K = 2 * np.pi / L * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])

def single(v, x):
    r = x.reshape(7, 3)
    i, j = np.triu_indices(7, 1)
    s = jnp.sin(np.pi / L * (r[i] - r[j]))
    sign, la = jnp.linalg.slogdet(jnp.exp(1j * (r + 0.1 * jnp.sin(2 * np.pi / L * r)) @ K.T))
    u = v["a"] * jnp.exp(-(s * s).sum(-1)).sum()
    return jnp.log(sign) + la + SHAPE

def rows(v, x):BODY
    return jax.vmap(single, (None, 0))(v, x)

def build(inst):
    return rows
'''
DIES = "\n    if x.shape[0] == 1:\n        import os; os._exit(9)"
HANGS = "\n    if x.shape[0] == 1:\n        import time; time.sleep(600)"
SHAPES = {
    "real-factor": "u",
    "complex": "u * (1 + 0.3j) + 0.2j * jnp.sin(2 * np.pi / L * r).sum()",
    "own-rule": "wrong(u)",                                     # derivatives the state defines: both exports carry them
    "reverse-rule": "reverse(u)",
}
RULES = '''
@jax.custom_jvp
def wrong(u):
    return u
wrong.defjvp(lambda p, t: (p[0], 0.5 * t[0]))

@jax.custom_vjp
def reverse(u):
    return u
reverse.defvjp(lambda u: (u, None), lambda _, g: (g,))
'''


NEEDS_BATCH = "\n    assert x.shape[0] != 1, 'more than one row, please'"


def load(tmp_path, shape, monkeypatch, body="", **settings):
    for k, v in dict(dict(SHARED_FROM=1), **settings).items():
        monkeypatch.setattr(ISO, k, v)
    (tmp_path / "state.py").write_text(HEAD.replace("SHAPE", SHAPES[shape]).replace("BODY", body) + RULES)
    np.savez(tmp_path / "p.npz", a=np.array(-0.4))
    return EX.load_state(f"jax:{tmp_path / 'state.py'}:build", str(tmp_path / "p.npz"), INST)


def energies(st, method="revrev"):
    cell = C.cell_from_instance(INST)
    x = np.random.default_rng(3).uniform(size=(5, 21)) * cell.A[0, 0]
    return [np.asarray(a) for a in M.kinetic_parts_batched(C.logpsi_fn(st.model, st.variables), 21, method, C.fd_step(cell))(jnp.asarray(x))]


@pytest.mark.parametrize("shape", ["real-factor", "complex", "own-rule", "reverse-rule"])
def test_same_energies_as_reverse_over_reverse(tmp_path, shape, monkeypatch):
    fast = load(tmp_path, shape, monkeypatch)
    used = fast.info["shared_derivatives"]
    assert used["used"] and used["directions"] == ISO.DIRECTIONS and used["largest_difference"] < 1e-11, used
    plain = load(tmp_path, shape, monkeypatch, SHARED_DERIVATIVES=False)
    assert "shared_derivatives" not in plain.info and plain.model.fn.second is None
    a, b = energies(fast), energies(plain)
    for p, q in zip(a, b):
        np.testing.assert_allclose(p, q, rtol=1e-10, atol=1e-12)
    fd = energies(fast, "fdpsi")[0]
    gap = np.abs(np.real(a[0] - fd)).max()
    assert gap > 1e-3 if shape == "own-rule" else gap < 1e-5       # the finite differences of psi still see a false rule


@pytest.mark.parametrize("k", [4, 8, 21, 32])
def test_any_number_of_directions_at_a_time(tmp_path, k, monkeypatch):
    """21 coordinates in six, three, one and one parts"""
    st = load(tmp_path, "real-factor", monkeypatch, DIRECTIONS_SIZE=k * 21 ** 2)
    assert st.info["shared_derivatives"]["directions"] == st.model.fn.second.k == k
    lp = C.logpsi_fn(st.model, st.variables)
    x = jnp.asarray(ISO._configurations(INST, 21))
    a = M.kinetic_parts_batched(lp, 21, "revrev")(x)
    del lp.laplacian
    for p, q in zip(a, M.kinetic_parts_batched(lp, 21, "revrev")(x)):
        np.testing.assert_allclose(p, q, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("body,settings,why", [(DIES, {}, "child failed"), (HANGS, dict(DIRECTIONS_SECONDS=5), "no answer within 5 s"),
                                               ("", dict(MEMORY_SHARE=0.0), "GB for one configuration")])
def test_a_second_export_that_fails_never_costs_the_state(tmp_path, body, settings, why, monkeypatch):
    st = load(tmp_path, "real-factor", monkeypatch, body, **settings)
    used = st.info["shared_derivatives"]
    assert not used["used"] and why in used["why_not"] and st.model.fn.second is None
    assert np.isfinite(energies(st)[0]).all()


def test_states_it_does_not_fit_keep_the_first_export(tmp_path, monkeypatch):
    st = load(tmp_path, "real-factor", monkeypatch, NEEDS_BATCH)
    used = st.info["shared_derivatives"]
    assert not used["used"] and "more than one row" in used["why_not"] and st.model.fn.second is None
    assert np.isfinite(energies(st)[0]).all()
    small = load(tmp_path, "real-factor", monkeypatch, SHARED_FROM=22)
    assert "shared_derivatives" not in small.info and small.model.fn.second is None


def test_a_second_export_that_differs_is_not_used(tmp_path, monkeypatch):
    st = load(tmp_path, "real-factor", monkeypatch)
    second = st.model.fn.second
    along = second.along
    assert ISO.check_second(st.model.fn, st.variables, INST) < 1e-11
    faults = dict(sum=lambda v, x, t: (along(v, x, t)[0] * (1 + 1e-7), along(v, x, t)[1]),
                  last_place=lambda v, x, t: along(v, x, t.at[-1].multiply(1 + 1e-6)),
                  one_slope=lambda v, x, t: (along(v, x, t)[0], along(v, x, t)[1].at[5].multiply(1 + 1e-6)),
                  imaginary=lambda v, x, t: (along(v, x, t)[0] + 1e-6j, along(v, x, t)[1]),
                  nan=lambda v, x, t: (along(v, x, t)[0] * jnp.nan, along(v, x, t)[1]),
                  nan_slope=lambda v, x, t: (along(v, x, t)[0], along(v, x, t)[1].at[5].set(jnp.nan)))
    for name, fault in faults.items():
        monkeypatch.setattr(second, "along", fault)
        with pytest.raises(ValueError, match="not finite" if "nan" in name else "differs"):
            ISO.check_second(st.model.fn, st.variables, INST)
            pytest.fail(name)
    for k in (0, 33, True, "8", 5):                                 # not a number of directions, or not the one of the export
        with pytest.raises(ValueError):
            ISO.SecondDerivatives(bytes(second.buf), "cpu", 21, k, "state")


def test_no_scale_overflows_into_agreement():
    ones = np.ones(4, complex)
    assert ISO._apart(1.0, ones, 1.0, 1.0, ones) == 0
    for slope in (1e155, 1e300, 1e-200):                            # finite, but their squares are not or vanish
        assert ISO._apart(0.0, slope * ones, 0.0, 1.0, slope * ones) == 0
        assert ISO._apart(0.0, 0 * ones, 0.0, 1.0, slope * ones) == pytest.approx(1)
    for bad in (dict(g=-1e308 * ones, slope=1e308 * ones), dict(h=np.nan), dict(size=np.inf), dict(g=np.nan * ones), dict(want=np.inf)):
        with pytest.raises(ValueError, match="not finite"):
            ISO._apart(**dict(dict(h=0.0, g=ones, want=0.0, size=1.0, slope=ones), **bad))


NUCLEI = """
import jax, jax.numpy as jnp, numpy as np
R = jnp.asarray(CENTRES)
G = CELL

def single(v, x):
    r = x.reshape(-1, 3)
    d = r[:, None] - R
    q = jnp.sqrt((d ** 2).sum(-1)) if G is None else jnp.sqrt((jnp.sin(d @ jnp.asarray(G)) ** 2).sum(-1))
    i, j = np.triu_indices(len(r), 1)
    e = r[i] - r[j] if G is None else jnp.sin((r[i] - r[j]) @ jnp.asarray(G))
    return -v["a"] * q.sum() + 0.3 * jnp.log1p(jnp.sqrt((e ** 2).sum(-1))).sum() + 0.1j * (jnp.cos(q) ** 2).sum()

def build(inst):
    return lambda v, x: jax.vmap(single, (None, 0))(v, x)
"""


@pytest.mark.parametrize("kind", ["atom", "molecule", "solid"])
def test_states_with_nuclei(tmp_path, kind, monkeypatch):
    """Cusps at the nuclei: the comparison goes close to them, and the energies agree there"""
    from qrec_verify import atoms as A, solids as S
    monkeypatch.setattr(ISO, "SHARED_FROM", 1)
    if kind == "solid":
        inst = next(json.loads(p.read_text()) for m in I.SOLID_MODELS for p in sorted((I.INSTANCES / m).glob("*.json")))
        cell = S.solid_of(inst)
        nuclei, grid = cell.protons, np.pi * np.linalg.inv(cell.A)
    else:
        inst = A.small_instance("Be:2,2" if kind == "atom" else "Li-H:3.015")
        nuclei, grid = A.molecule_of(inst).atoms, None
    text = NUCLEI.replace("CENTRES", repr(np.asarray(nuclei).tolist())).replace("CELL", repr(None if grid is None else grid.tolist()))
    (tmp_path / "state.py").write_text(text)
    np.savez(tmp_path / "p.npz", a=np.array(0.9))
    st = EX.load_state(f"jax:{tmp_path / 'state.py'}:build", str(tmp_path / "p.npz"), inst)
    assert st.info["shared_derivatives"]["used"], st.info
    d = EX.n_dof(inst)
    x = jnp.asarray(ISO._configurations(inst, d))
    near = np.linalg.norm(np.asarray(x)[-1].reshape(-1, 1, 3) - np.asarray(nuclei), axis=-1).min(1)
    assert near.max() < 1.2 and (np.asarray(x) > 0).any() and (np.asarray(x) < 0).any()
    lp = C.logpsi_fn(st.model, st.variables)
    a = M.kinetic_parts_batched(lp, d, "revrev")(x)
    del lp.laplacian
    for p, q in zip(a, M.kinetic_parts_batched(lp, d, "revrev")(x)):
        np.testing.assert_allclose(p, q, rtol=1e-9, atol=1e-11)


def test_configurations_of_a_dot_lie_on_all_sides():
    x = ISO._configurations(dict(model="QDot2D", n_sites=20), 40).reshape(3, 20, 2)
    assert ((x > 0).any((0, 1)) & (x < 0).any((0, 1))).all() and np.abs(x[2]).max() < np.abs(x[0]).max() / 3


def test_the_plan_asks_only_for_what_runs(tmp_path, monkeypatch):
    """Without a child there is no second export, and the audit must not miss it"""
    from types import SimpleNamespace
    (tmp_path / "state.py").write_text("")
    args = SimpleNamespace(cmd="score", plain=False, state=f"jax:{tmp_path / 'state.py'}:build", params=None, kernel=None,
                           heg_burnin_refresh=False)
    inst = dict(INST, n_sites=60)
    for isolate, plain, want in (("1", False, True), ("1", True, False), ("0", False, None), ("0", True, None)):
        monkeypatch.setenv("QMBL_ISOLATE", isolate)
        args.plain = plain
        meta = R.provenance(inst, args)
        assert meta.get("shared_derivatives") is want
        info = dict(shared_derivatives=dict(used=True, directions=32, largest_difference=0.0)) if want else {}
        gates = [dict(name="kinetic_paths", detail="forward over reverse, 32 directions at a time vs x")] if want else []
        assert R.shared_derivatives_problem(inst, dict(research=meta, isolation=info, physics_gates=gates)) is None
    args.plain = False
    assert "shared_derivatives" not in R.provenance(INST, args)


def test_audit():
    inst = dict(INST, n_sites=60)
    ok = dict(used=True, directions=32, largest_difference=1e-12)
    card = lambda plan, used, framework="jax": dict(      # noqa: E731
        research=dict(framework=framework, **({} if plan is None else dict(shared_derivatives=plan))),
        isolation={} if used is None else dict(shared_derivatives=used), **named(used))
    route = "forward over reverse, 32 directions at a time"
    named = lambda used, energy=route, paths=route: {} if not used or not used.get("used") else dict(        # noqa: E731
        local_energy=f"kinetic by revrev ({energy})", physics_gates=[dict(name="kinetic_paths", detail=f"{paths} vs finite differences")])
    problem = lambda *a, inst=inst: R.shared_derivatives_problem(inst, card(*a))      # noqa: E731
    assert problem(True, ok) is problem(False, None) is problem(None, None) is problem(True, dict(used=False, why_not="x")) is None
    for plan, used in ((None, ok), (False, ok), (True, None), (True, dict(ok, directions=33)), (True, dict(ok, directions=16)), (True, dict(ok, directions=True)),
                       (True, dict(ok, largest_difference=1e-3)), (True, dict(ok, largest_difference=float("nan"))), (True, dict(used=False)),
                       (True, dict(used=False, why_not=None)), (True, {}), (1, ok)):
        assert problem(plan, used), (plan, used)
    assert problem(True, ok, "torch") and problem(True, ok, inst=INST)
    big, k = dict(INST, n_sites=181), ISO.directions_for(543)           # few at a time where the memory asks for it
    assert k == 16 and problem(True, ok, inst=big)
    assert R.shared_derivatives_problem(big, dict(card(True, dict(ok, directions=k)), local_energy="compiled", physics_gates=[
        dict(name="kinetic_paths", detail=route.replace("32", str(k)))])) is None
    # the routes the card names against the record
    old, few = "reverse-over-reverse Hessian trace", route.replace("32", "4")
    audit = lambda c, **names: R.shared_derivatives_problem(inst, dict(c, **named(ok, **names)))              # noqa: E731
    assert audit(card(True, ok)) is audit(card(True, ok), energy="finite differences of psi") is audit(card(False, None), energy=old, paths=old) is None
    for names in (dict(energy=few), dict(paths=few), dict(energy=few, paths=few), dict(paths=old), dict(energy=old, paths=old),
                  dict(energy=old), dict(paths=f"{route} vs {old}")):
        assert audit(card(True, ok), **names), names
    for c in (card(None, None), card(False, None), card(True, dict(used=False, why_not="x"))):
        assert audit(c) and audit(c, energy=old) and audit(c, paths=old)
    assert R.shared_derivatives_problem(inst, dict(card(True, ok), physics_gates=None))


def test_a_score_uses_it_and_says_so(tmp_path, monkeypatch):
    st = load(tmp_path, "real-factor", monkeypatch)
    kw = dict(seed=3, min_samples=1024, n_chains=32, n_burn=200, chunk=64, log=lambda *_: None)
    cards = []
    for state in (st, load(tmp_path, "real-factor", monkeypatch, SHARED_DERIVATIVES=False)):
        cards.append(C.evaluate(INST, state.model, state.variables, method="revrev", **kw))
    fast, plain = cards
    for key in ("energy_total", "sigma_total"):
        assert abs(fast[key] - plain[key]) < 1e-9 * max(1, abs(plain[key]))
    assert [(g["name"], g["pass"]) for g in fast["physics_gates"]] == [(g["name"], g["pass"]) for g in plain["physics_gates"]]
    assert "forward over reverse, 32 directions" in fast["local_energy"] and "reverse-over-reverse" in plain["local_energy"]
    assert all(R.shared_derivatives_problem(dict(INST, n_sites=60), dict(c, research=dict(framework="jax", shared_derivatives=on),
               isolation=st.info if on else {})) is None for c, on in ((fast, True), (plain, False)))
    assert "forward over reverse" in next(g["detail"] for g in fast["physics_gates"] if g["name"] == "kinetic_paths")
    json.dumps(st.info)
