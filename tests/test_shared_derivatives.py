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

from qrec_verify import continuum as C, external as EX, isolate as ISO, molecule as M  # noqa: E402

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


def test_states_it_does_not_fit_keep_the_first_export(tmp_path, monkeypatch):
    st = load(tmp_path, "real-factor", monkeypatch, NEEDS_BATCH)
    used = st.info["shared_derivatives"]
    assert not used["used"] and "more than one row" in used["why_not"] and st.model.fn.second is None
    assert np.isfinite(energies(st)[0]).all()
    small = load(tmp_path, "real-factor", monkeypatch, SHARED_FROM=22)
    assert "shared_derivatives" not in small.info and small.model.fn.second is None


def test_a_second_export_that_differs_is_not_used(tmp_path, monkeypatch):
    st = load(tmp_path, "real-factor", monkeypatch)
    along = st.model.fn.second.along
    monkeypatch.setattr(st.model.fn.second, "along", lambda *a: (along(*a)[0] * (1 + 1e-7), along(*a)[1]))
    with pytest.raises(ValueError, match="differs"):
        ISO.check_second(st.model.fn, st.variables, INST)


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
    json.dumps(st.info)
