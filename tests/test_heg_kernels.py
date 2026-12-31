"""Compiled HEG kernels: every state form against the packaged state, the same chains in both samplers, refusals, evidence."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from qrec_verify import continuum as C, external as EX, heg_kernels as HK, molecule as M, research as R, score as SC
from research_cards import card, describe_gas, exchanges

DATA = Path(__file__).parent / "data" / "heg_kernels"
needs_kernel = pytest.mark.skipif(HK.available() is not None, reason=str(HK.available()))


def instance(model, nu, nd, rs):
    lattice = "fcc" if model == "HEG3D" else "square"
    return dict(instance_id=f"{model}/{lattice}_{nu + nd}_P_{nu}_{nd}_{rs}", model=model, lattice=lattice, boundary="P",
                n_sites=nu + nd, params=dict(N_up=nu, N_dn=nd, rs=rs, twist="Gamma"), rows=[])


def capped3d(nu, nd, seed=0):
    r = np.random.default_rng(seed)
    waves = np.array([(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1), (1, 0, 1)], float)
    lc = 0.4 * (nu + nd) ** (1 / 3) * 10
    a = r.normal(size=(8, 8)) * 1e-4
    p = dict(u_same=r.normal(size=9) * 0.3, u_opp=r.normal(size=9) * 0.3, pc=r.normal(size=8) * 0.01,
             ps=r.normal(size=8) * 0.01 * bool(nd), eta_same=r.normal(size=8) * 0.1, eta_opp=r.normal(size=8) * 0.1,
             T=a + a.T, cap=np.array(2.0), m_up=waves[:(nu - 1) // 2], m_dn=waves[:max(nd - 1, 0) // 2])
    p["u_same"][:2] = 1, 3 - lc / 4
    p["u_opp"][:2] = 1, 3 - lc / 2
    return p


def pair2d(nu, nd, parts=(), layers=2, seed=0):
    r = np.random.default_rng(seed)
    K, As, Av, At, Mv, Mt, Mx, H, w = 6, 3, 4, 2, 3, 2, 2, 5, 3
    p = dict(u=r.normal(size=(2, K)) * 0.05, pw=r.normal(size=w) * 0.05, pwb=r.normal(size=w) * 0.02)
    for i in range(layers):
        nin = As + Mv + Mt + Mx + (H if i else 0)
        for k, s, a in (("ws", (2, K, As), .3), ("wv", (2, K, Av), .3), ("wt", (2, K, At), .3), ("eta", (2, K), .02),
                        ("P", (Mv, Av), .5), ("Q", (Mv, Av), .5), ("Pt", (Mt, At), .5), ("Qt", (Mt, At), .5),
                        ("X1", (Mx, Av), .5), ("X2", (Mx, Av), .5), ("X3", (Mx, At), .5), ("W", (H, nin), .2),
                        ("b", (H,), .5), ("uh", (H,), .05), ("cv", (Av, H), .02), ("ct", (Av, At), .02)):
            p[f"{k}{i}"] = r.normal(size=s) * a
        if i:
            p[f"u{i}"] = r.normal(size=(2, K)) * 0.05
    if "spin" in parts:
        p.update(sw=r.normal(size=w) * 0.05, swb=r.normal(size=w) * 0.02)
    if "pair" in parts:
        p.update({k: r.normal(size=K) * 0.02 for k in ("f0", "f2", "e0", "e2")})
    if "lifts" in parts:
        p["cl"] = r.normal(size=7) * 0.02
    if "law" in parts:
        p["cq"] = r.normal(size=(3, 4)) * 0.1
    return p


def fcc_waves(count):
    """The lowest waves of the fcc cell, one of each pair (integers for the cube with four lattice points)"""
    m = np.mgrid[-7:8, -7:8, -7:8].reshape(3, -1).T
    m = np.array([q for q in m if len(set(q % 2)) == 1 and tuple(q) > (0, 0, 0)])
    return m[np.argsort((m * m).sum(1), kind="stable")][:count // 2]


def rounds3d(nu, nd, parts=(), rounds=2, seed=0, scale=1.0):
    """The numbers of electrons that move in rounds, small and random. scale=0: bare determinants. The state chooses the waves
    of an open shell by itself for its law of lifts, so nu and nd are 1, 9 or 15 with "law"."""
    r, C, K = np.random.default_rng(seed), 1 + (nd > 0), 9
    G, T, L = 6 * C, 3 * C, (4 * (nu + nd) * 4 * np.pi / 3) ** (1 / 3)
    tri = G * (G + 1) // 2
    wave = np.zeros((C, max(nu, nd), 1, 6))
    for w, n in zip(wave, (nu, nd)):
        w[:n, 0, 4] = 1
        w[1:n:2, 0, :3] = w[2:n:2, 0, :3] = 2 * np.pi / L * fcc_waves(n)
        w[2:n:2, 0, 3] = -np.pi / 2
    p = dict(wave=wave, first=np.array(1), t=np.zeros(3), top=np.tile([2.0, 1.0], (rounds, 1)), c=r.normal(size=4) * 0.3 * scale,
             b=r.normal(size=4) * 0.1 * scale, reach=np.array(min(4.0, 0.95 * L / 8 ** 0.5)), f=np.zeros((rounds + 1, 0, 3)))
    for s in range(rounds):
        for k, size, a in (("u", (C, K), .3), ("h", (G,), .5), ("H", (tri,), .02), ("V", (tri,), .02), ("W", (T * (T + 1) // 2,), .02),
                           ("e", (G,), .02), ("E", (G, G), .01), ("B", (T, G), .01), ("C", (G, G), .01), ("A", (G, G), .01), ("L", (G, G), .01)):
            p[f"{k}{s}"] = r.normal(size=size) * a * scale
    if "spin" in parts:
        p.update(cs=r.normal(size=(2, 4)) * 0.2, bs=r.normal(size=(2, 4)) * 0.1)
    if "law" in parts:
        p["cq"] = r.normal(size=(3, 4)) * 0.3
    return p


FORMS = {
    "rounds3d-both-spins": ("HEG3D", 9, 9, lambda u, d: rounds3d(u, d)),
    "rounds3d-polarized": ("HEG3D", 15, 0, lambda u, d: rounds3d(u, d)),
    "rounds3d-one-down": ("HEG3D", 15, 1, lambda u, d: rounds3d(u, d, ("spin", "law"))),
    "rounds3d-three-rounds": ("HEG3D", 9, 1, lambda u, d: rounds3d(u, d, ("spin", "law"), rounds=3)),
    "rounds3d-everything": ("HEG3D", 15, 9, lambda u, d: rounds3d(u, d, ("spin", "law"))),
    "capped3d-both-spins": ("HEG3D", 7, 5, capped3d),
    "capped3d-one-down": ("HEG3D", 9, 1, capped3d),
    "capped3d-polarized": ("HEG3D", 13, 0, capped3d),
    "pair2d-backflow": ("HEG2D", 5, 5, lambda u, d: pair2d(u, d)),
    "pair2d-one-stage": ("HEG2D", 9, 5, lambda u, d: pair2d(u, d, layers=1)),
    "pair2d-polarized": ("HEG2D", 9, 0, lambda u, d: pair2d(u, d, layers=3)),
    "pair2d-spin-waves": ("HEG2D", 9, 5, lambda u, d: pair2d(u, d, ("spin",))),
    "pair2d-pair-motion": ("HEG2D", 5, 5, lambda u, d: pair2d(u, d, ("pair",))),
    "pair2d-lifts": ("HEG2D", 5, 5, lambda u, d: pair2d(u, d, ("pair", "lifts"))),
    "pair2d-lifts-unequal": ("HEG2D", 9, 5, lambda u, d: pair2d(u, d, ("spin", "pair", "lifts"))),
    "pair2d-law": ("HEG2D", 5, 5, lambda u, d: pair2d(u, d, ("pair", "law"))),
    "pair2d-everything": ("HEG2D", 9, 5, lambda u, d: pair2d(u, d, ("spin", "pair", "lifts", "law"), layers=3)),
}


def state(form, tmp_path, isolated=False):
    import jax
    jax.config.update("jax_enable_x64", True)
    model, nu, nd, make = FORMS[form]
    inst, p = instance(model, nu, nd, 10), make(nu, nd)
    source = DATA / (form.split("-")[0] + "_state.py")
    if isolated:                                # as op_verify.py loads a submitted state
        np.savez(tmp_path / "params.npz", **p)
        return inst, EX.load_state(f"jax:{source}:build", str(tmp_path / "params.npz"), inst)
    spec = importlib.util.spec_from_file_location(source.stem, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    f = module.build(inst)
    return inst, SimpleNamespace(model=SimpleNamespace(apply=lambda v, x: f(v, x)), variables=p)


@needs_kernel
@pytest.mark.parametrize("form", FORMS)
def test_kernel_equals_the_packaged_state(form, tmp_path):
    import jax
    import jax.numpy as jnp
    inst, st = state(form, tmp_path)
    k = HK.select(inst, st.variables)
    assert k.name == form.split("-")[0]
    cell = C.cell_from_instance(inst)
    x = (np.random.default_rng(3).uniform(size=(40, cell.n, cell.dim)) @ cell.A).reshape(40, -1)
    f = jax.jit(C.logpsi_fn(st.model, st.variables))
    parts = jax.jit(C.local_energy_parts_fn(st.model, st.variables, cell, C.Ewald.build(cell.A), "revrev"))
    # Keep off the zeros of psi and of the bare determinants, where rounding decides.
    extra = {"cq"} if k.name == "rounds3d" else {"f0", "f2", "e0", "e2", "cl", "cq"}
    bare = {a: b for a, b in st.variables.items() if a not in extra}
    la = np.minimum(np.real(f(jnp.asarray(x))), np.real(C.logpsi_fn(st.model, bare)(jnp.asarray(x))))
    x = x[np.argsort(la)[8:]]
    ref = np.asarray(f(jnp.asarray(x)))
    sign, la = k.logpsi(x)
    np.testing.assert_allclose(la, ref.real, atol=1e-9)
    assert np.array_equal(sign < 0, np.abs(ref.imag) > 1)
    assert set(sign) == {-1.0, 1.0}
    e = k.energy(x)
    for got, want in zip(e[:3], parts(jnp.asarray(x))):
        np.testing.assert_allclose(got, np.real(want), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(e[3], la, atol=1e-9)
    check = HK.Check(k, f, parts)
    assert check.amplitudes(x) and check.energies(x, 16) and check.report()["pass"]


@needs_kernel
@pytest.mark.parametrize("form", ["capped3d-both-spins", "pair2d-backflow", "pair2d-everything", "rounds3d-three-rounds"])
def test_displaced_amplitudes_give_the_kinetic_energy(form):
    """-lap(psi) / 2 psi from the kernel's own signed amplitudes at displaced electrons, without its forward Laplacian. The
    difference has to vanish with the step. Not as its fourth power: the radial functions are splines, and where an electron
    pair lies within a step of a knot or of the cutoff the error is of first order."""
    model, nu, nd, make = FORMS[form]
    k = HK.select(instance(model, nu, nd, 10), make(nu, nd))
    d = k.cell.n * k.cell.dim
    x = (np.random.default_rng(3).uniform(size=(40, k.cell.n, k.cell.dim)) @ k.cell.A).reshape(40, -1)
    x = x[np.argsort(k.logpsi(x)[1])[20:]]
    s0, l0 = k.logpsi(x)
    exact = k.energy(x)[1]

    def lap(h):
        y = x[:, None] + h * np.concatenate([np.eye(d), -np.eye(d)])
        s, la = k.logpsi(y.reshape(-1, d))
        return (s.reshape(20, -1) * s0[:, None] * np.exp(la.reshape(20, -1) - l0[:, None]) - 1).sum(1) / h ** 2

    def error(h):
        return np.median(np.abs(-(4 * lap(h) - lap(2 * h)) / 6 - exact))
    wide, middle, narrow = (error(f * C.fd_step(k.cell)) for f in (40, 10, 2.5))
    assert narrow < 1e-6, (wide, middle, narrow)
    assert narrow < middle / 3 or middle < 1e-6, (wide, middle, narrow)
    assert middle < wide / 3 or wide < 1e-6, (wide, middle, narrow)
    # and the same differences do not fit a kinetic energy that is off by a thousandth
    assert np.median(np.abs(1e-3 * exact)) > 10 * narrow


@pytest.mark.parametrize("moves", ["all", "one"])
def test_draws_are_the_samplers_own(moves):
    import jax
    import jax.numpy as jnp
    from qrec_verify.molecule import _displacement
    jax.config.update("jax_enable_x64", True)
    key, count, shape = jax.random.PRNGKey(5), 70, (4, 6 * 3)
    got = [np.concatenate(a) for a in zip(*HK.make_draws(4, 6, 3, moves)(key, count))]
    for t, kk in enumerate(jax.random.split(key, count)):
        k1, k2 = jax.random.split(kk)
        d = np.asarray(_displacement(k1, shape, 6, 3, moves))
        if moves == "one":
            mine = np.zeros((4, 6, 3))
            mine[np.arange(4), got[0][t]] = got[1][t]
            assert np.array_equal(mine.reshape(shape), d)
        else:
            assert np.array_equal(got[0][t], d)
        assert np.array_equal(got[-1][t], np.asarray(jnp.log(jax.random.uniform(k2, (4,)))))


@needs_kernel
@pytest.mark.parametrize("form", ["capped3d-both-spins", "pair2d-pair-motion", "rounds3d-three-rounds"])
@pytest.mark.parametrize("method,moves", [("revrev", "all"), ("fdpsi", "one")])
def test_same_chains_as_the_ordinary_run(form, method, moves, tmp_path):
    inst, st = state(form, tmp_path)
    cell = C.cell_from_instance(inst)
    n = cell.n if moves == "one" else 1
    opts = dict(seed=11, n_chains=16, n_burn=200 * n, thin=5 * n, block=8, method=method, moves=moves, min_samples=256,
                chunk=64, max_seconds=600, log=lambda *_: None, spin_swaps=True)
    a = C.collect(st.model, st.variables, cell, **opts)
    b = C.collect(st.model, st.variables, cell, **opts, kernel=HK.select(inst, st.variables))
    assert not a.get("incomplete") and not b.get("incomplete")
    assert (a["n_burn"], a["thin"], a["e_loc"].shape) == (b["n_burn"], b["thin"], b["e_loc"].shape)
    assert a["step"] == b["step"]
    assert np.array_equal(a["acc"], b["acc"])
    assert a["spin_swaps"] == b["spin_swaps"] and 0 < a["spin_swaps"]["all"]["accepted"]
    np.testing.assert_allclose(b["logabs"], a["logabs"], atol=1e-9)
    # the ordinary second measurement takes finite differences of psi
    np.testing.assert_allclose(b["e_loc"], a["e_loc"], rtol=1e-7 if method == "revrev" else 1e-3, atol=1e-7)
    np.testing.assert_allclose(b["t_grad"], a["t_grad"], rtol=1e-6 if method == "revrev" else 1e-3, atol=1e-6)
    report = b["kernel_check"].report()
    assert report["pass"] and report["rows"]["phase"] > 16


class Wrong:
    """A kernel with one planted fault"""

    def __init__(self, kernel, fault):
        self.k, self.fault, self.calls = kernel, fault, 0

    def __getattr__(self, name):
        return getattr(self.k, name)

    def logpsi(self, x):
        sign, la = self.k.logpsi(x)
        return (-sign if self.fault == "phase" else sign), la + (1e-5 if self.fault == "log_abs" else 0)

    def energy(self, x):
        self.calls += 1
        e, t, g, la = self.k.energy(x)
        if self.fault in ("t_lap", "late") and (self.fault == "t_lap" or self.calls > 1):
            e, t = e + 1e-4, t + 1e-4
        if self.fault == "potential":
            e = e + 1e-4
        if self.fault == "t_grad":
            g = g * (1 + 1e-4)
        if self.fault == "scored":
            la = la + np.where(np.arange(len(la)) % 50 == 7, 1e-5, 0)
        return e, t, g, la


@pytest.fixture(scope="module")
def small():
    """One small state with its reference functions, compiled once"""
    import jax
    inst, st = state("pair2d-one-stage", None)
    cell = C.cell_from_instance(inst)
    x = (np.random.default_rng(3).uniform(size=(16, cell.n, cell.dim)) @ cell.A).reshape(16, -1)
    return (inst, st, x, jax.jit(C.logpsi_fn(st.model, st.variables)),
            jax.jit(C.local_energy_parts_fn(st.model, st.variables, cell, C.Ewald.build(cell.A), "revrev")))


@needs_kernel
@pytest.mark.parametrize("fault,names", [("", set()), ("phase", {"phase"}), ("log_abs", {"log_abs"}), ("t_lap", {"energy", "t_lap"}),
                                         ("t_grad", {"t_grad"}), ("potential", {"energy"})])
def test_every_fault_is_seen(fault, names, small):
    inst, st, x, f, parts = small
    check = HK.Check(Wrong(HK.select(inst, st.variables), fault), f, parts)
    good = check.amplitudes(x) & check.energies(x, 16)
    assert good == (not names) == check.report()["pass"]
    assert {k for k, v in check.worst.items() if v > 1e-6} == names
    assert not names or check.problem.split(" differs from the packaged state")[0] in names


def same_run(a, b, *leave):
    """Two scorecards of the same samples, energies and gates"""
    leave = {"wall_s", "speedups", "heg_workers", "timing", *leave}
    assert a.keys() - leave == b.keys() - leave
    assert a["energy_total"] == b["energy_total"] and a["sigma_total"] == b["sigma_total"] and a["n_samples"] == b["n_samples"]
    assert [(g["name"], g.get("status"), g.get("pass"), g.get("value")) for g in a["gates"] + a["physics_gates"]] == [
        (g["name"], g.get("status"), g.get("pass"), g.get("value")) for g in b["gates"] + b["physics_gates"]]


@pytest.fixture(scope="module")
def plain_card(small):
    inst, st = small[:2]
    return C.evaluate(inst, st.model, st.variables, seed=1, log=lambda *_: None, **SHORT)


SHORT = dict(min_samples=2048, max_hours=1, n_burn=60, burn_paths=0, thin=5, block=8, chunk=64, method="revrev")


@needs_kernel
@pytest.mark.parametrize("fault,when", [("phase", "start"), ("late", "sampling")])
def test_a_wrong_kernel_leaves_the_ordinary_run(fault, when, small, plain_card):
    """Whenever the kernel is dropped, the run is the ordinary one with this seed, and the card says why."""
    inst, st = small[:2]
    said = []
    c = C.evaluate(inst, st.model, st.variables, seed=1, log=said.append, kernel=Wrong(HK.select(inst, st.variables), fault), **SHORT)
    same_run(c, plain_card)
    k = c["speedups"]["heg_kernel"]
    assert not k["used"] and "differs from the packaged state" in k["why_not"] and (when == "start") == ("seen after" not in k["why_not"])
    assert "heg_kernel" not in c and not R.accelerated(c) and any(k["why_not"] in line for line in said)


def test_a_state_without_a_kernel_runs_as_ever(tmp_path):
    inst, model = instance("HEG2D", 5, 0, 10), None
    model = C.slater_model(C.cell_from_instance(inst))
    said = []
    auto = C.evaluate(inst, model, {}, seed=2, kernel="auto", heg_workers="auto", log=said.append, **SHORT)
    same_run(auto, C.evaluate(inst, model, {}, seed=2, log=lambda *_: None, **SHORT))
    assert not auto["speedups"]["heg_kernel"]["used"] and auto["speedups"]["heg_kernel"]["why_not"]
    assert auto["speedups"]["heg_workers"] == auto["heg_workers"] >= 1 and any("no compiled kernel" in line for line in said)


def test_automatic_choice_gives_its_reason(small, monkeypatch):
    import jax
    inst, st = small[:2]
    assert HK.automatic(inst, st.variables)[1].startswith("with 14 electrons")
    monkeypatch.setattr(HK, "FEWEST", 14)
    assert "redraw" in HK.automatic(inst, st.variables, True)[1]
    if HK.available() is None:
        assert HK.automatic(inst, st.variables)[0].name == "pair2d"
    monkeypatch.setattr(HK, "available", lambda: "no such CPU")
    monkeypatch.setattr(HK, "_built", {})
    assert HK.automatic(inst, st.variables) == (None, "no such CPU")
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert "gpu" in HK.automatic(inst, st.variables)[1]


@needs_kernel
def test_recorded_energies_are_checked_at_the_end(tmp_path):
    """A fault in the energies that enter the average, away from the compared rows, fails the closing gate."""
    inst, st = state("pair2d-one-stage", tmp_path)

    class Late(Wrong):
        def energy(self, x):
            e, t, g, la = self.k.energy(x)
            if len(x) > 100:
                t = t + 1e-5 * np.abs(t)
            return e, t, g, la
    c = C.evaluate(inst, st.model, st.variables, seed=1, min_samples=4096, max_hours=1, n_burn=100, burn_paths=0, chunk=64,
                   method="revrev", kernel=Late(HK.select(inst, st.variables), ""), log=lambda *_: None)
    gate = next(g for g in c["physics_gates"] if g["name"] == "heg_kernel")
    assert not gate["pass"] and "recorded_t_lap" in gate["detail"] and c["status"] == "fail" and not c["qualified"]


def test_one_row_at_a_zero_is_spared_and_two_are_not():
    c = HK.Check(None, None, None)
    ok = np.zeros(256)
    assert c._note("t_lap", np.where(np.arange(256) < 2, 5e-4, ok), 1e-7, 1e-3) and c.spared == {"t_lap": 2}
    assert not HK.Check(None, None, None)._note("t_lap", np.where(np.arange(256) < 3, 5e-4, ok), 1e-7, 1e-3)
    assert not HK.Check(None, None, None)._note("t_lap", np.where(np.arange(256) < 1, 5e-3, ok), 1e-7, 1e-3)
    assert not HK.Check(None, None, None)._note("phase", np.where(np.arange(256) < 1, 1e-6, ok), 1e-7)
    assert not HK.Check(None, None, None)._note("t_lap", np.array([1e-6]), 1e-7, 1e-3)
    assert not HK.Check(None, None, None)._note("t_lap", np.array([np.nan, 0]), 1e-7, 1e-3)


@needs_kernel
def test_a_state_loaded_in_the_child_is_recognised(tmp_path):
    inst, st = state("capped3d-both-spins", tmp_path, isolated=True)
    k = HK.select(inst, st.variables)
    x = (np.random.default_rng(1).uniform(size=(4, 12, 3)) @ k.cell.A).reshape(4, -1)
    ref = np.asarray(C.logpsi_fn(st.model, st.variables)(x))
    np.testing.assert_allclose(k.logpsi(x)[1], ref.real, atol=1e-9)


@needs_kernel
@pytest.mark.parametrize("second", [False, True])
def test_card_is_labelled_accelerated(second, tmp_path):
    inst, st = state("capped3d-both-spins" if second else "pair2d-one-stage", tmp_path)
    kernel = HK.select(inst, st.variables)
    c = C.evaluate(inst, st.model, st.variables, seed=1, min_samples=4096, max_hours=1, burn_paths=0, chunk=64, second=second,
                   kernel=kernel, log=lambda *_: None)
    assert c["evidence"] == "accelerated" and kernel.name in c["evaluator"] and kernel.name in c["sampler"]
    k = c["heg_kernel"]
    assert k["name"] == kernel.name and k["sources_sha256"] == HK.digest(kernel.sources) == HK.own_digest(kernel.name) and "verifier_commit" in k
    assert k["form"] == kernel.form and k["check"]["pass"] and k["check"]["rows"]["recorded_t_lap"] > 0
    assert next(g for g in c["physics_gates"] if g["name"] == "heg_kernel")["pass"]
    assert c["speedups"] == {"heg_kernel": {"used": True, "why_not": None}, "heg_workers": 1}
    R.stamp(inst, c, {"speedups": "auto"})
    assert c["evidence"] == "screen"            # 4,096 samples are no full budget


def changed(p, **k):
    return dict(p, **{a: np.asarray(b, float) for a, b in k.items()})


def without(p, *names):
    return {k: v for k, v in p.items() if k not in names}


@pytest.mark.parametrize("inst,p,reason", [
    (instance("HEG3D", 7, 5, 10), dict(capped3d(7, 5), more=np.zeros(3)), "other names"),
    (instance("HEG3D", 7, 5, 10), without(capped3d(7, 5), "cap"), "other names"),
    (instance("HEG3D", 7, 5, 10), changed(capped3d(7, 5), u_same=np.zeros(8)), "other shapes"),
    (instance("HEG3D", 7, 5, 10), changed(capped3d(7, 5), cap=0.0), "positive"),
    (instance("HEG3D", 9, 5, 10), capped3d(7, 5), "do not fill"),
    (dict(instance("HEG3D", 7, 5, 10), lattice="cubic"), capped3d(7, 5), "fcc"),
    (instance("HEG2D", 5, 5, 10), dict(pair2d(5, 5), gk=np.zeros(3), site=np.zeros((5, 2))), "gk"),
    (instance("HEG2D", 5, 5, 10), dict(pair2d(5, 5, ("pair",)), ex=np.zeros(6)), "ex"),
    (instance("HEG2D", 5, 5, 10), without(pair2d(5, 5, ("pair",)), "e0"), "needs f0"),
    (instance("HEG2D", 5, 5, 10), without(pair2d(5, 5, ("pair", "law")), "f0", "f2", "e0", "e2"), "lifts need"),
    (instance("HEG2D", 5, 5, 10), changed(pair2d(5, 5), W1=np.zeros((5, 9))), "other shapes"),
    (instance("HEG2D", 7, 5, 10), pair2d(7, 5), "closed shells"),
    (instance("HEG2D", 5, 5, 10), {"w": np.zeros(3)}, "other names"),
    (instance("HEG3D", 9, 0, 10), dict(rounds3d(9, 0), lattice=np.eye(3)), "liquids only"),
    (instance("HEG3D", 9, 0, 10), dict(rounds3d(9, 0), J0=np.zeros(3)), "doesn't have: J0"),
    (instance("HEG3D", 9, 0, 10), changed(rounds3d(9, 0), H1=np.zeros(20)), "other shapes"),
    (instance("HEG3D", 9, 0, 10), changed(rounds3d(9, 0), first=2), "radial functions"),
    (instance("HEG3D", 9, 0, 10), changed(rounds3d(9, 0), reach=4.0), "radial functions"),
    (instance("HEG3D", 9, 0, 10), changed(rounds3d(9, 0), wave=1.01 * rounds3d(9, 0)["wave"]), "plane waves"),
    (instance("HEG3D", 9, 0, 10), rounds3d(9, 9), "other shapes|radial functions"),
    (instance("HEG3D", 9, 0, 10), dict(rounds3d(9, 0), cq=np.zeros((3, 4))), "lifts"),
])
def test_other_states_are_refused(inst, p, reason):
    with pytest.raises(HK.Unsupported, match=reason):
        HK.select(inst, p)


def test_twists_and_complex_numbers_are_refused():
    inst = instance("HEG2D", 5, 5, 10)
    inst["params"]["twist"] = [0.5, 0.5]
    with pytest.raises(HK.Unsupported, match="Gamma"):
        HK.select(inst, pair2d(5, 5))
    for bad in ({"u": np.ones(3) * 1j}, {"u": np.array([np.nan])}, {"a": {"b": np.ones(2)}, "c": np.ones(1)}):
        with pytest.raises(HK.Unsupported):
            HK.select(instance("HEG2D", 5, 5, 10), bad)


def accelerated_cards():
    inst = instance("HEG2D", 5, 5, 10)
    record = dict(name="pair2d", form="f", sources_sha256=HK.own_digest("pair2d"), verifier_commit="c",
                  check={"pass": True, "rows": {}, "worst": {k: 0.0 for k in HK.COMPARED},
                         "share_of_limit": {k: 0.0 for k in HK.COMPARED}, "spared": {}, "problem": None, "tolerances": dict(HK.TOL),
                         "loose": HK.LOOSE, "start_rtol": HK.START_RTOL})
    out = []
    for i, variant in enumerate(("first", "second")):
        c = card(inst, dict(energy_per_site=-0.1, sigma_per_site=.01, status="warn", seed=i, qualified=True, state_hash="x",
                            variant=variant))
        c["heg_kernel"] = copy.deepcopy(record)
        c["heg_kernel"]["check"]["rows"].update(
            log_abs=c["n_chains"] + SC.repeat_rows(c["n_steps"] // 32), phase=c["n_chains"] + SC.repeat_rows(c["n_steps"] // 32),
            energy=10, t_lap=10, t_grad=10, scored_log_abs=c["n_samples"], recorded_t_lap=256, recorded_potential=256)
        c["physics_gates"].append({"name": "heg_kernel", "pass": True})
        c.update(heg_workers=1, speedups={"heg_kernel": {"used": True, "why_not": None}, "heg_workers": 1})
        R.stamp(inst, c, dict(c["research"], speedups="auto", heg_workers="auto"))
        exchanges(c, inst["n_sites"])
        out.append(c)
    return inst, out


def test_the_numbers_of_the_comparison_have_to_fit_its_verdict():
    inst, (c, _) = accelerated_cards()
    check = c["heg_kernel"]["check"]
    rows = dict(check["rows"], energy=108, t_lap=108, t_grad=108)
    good = dict(check, rows=rows, spared=dict(energy=1, scored_log_abs=7), worst=dict(check["worst"], energy=5.0, scored_log_abs=9e-4, phase=5e-8),
                share_of_limit=dict(check["share_of_limit"], energy=0.99, scored_log_abs=0.9, phase=0.5))
    problem = lambda check: R.kernel_problem(inst, dict(c, heg_kernel=dict(c["heg_kernel"], check=check)))      # noqa: E731
    assert problem(check) is None and problem(good) is None
    for change in (dict(worst=dict(check["worst"], log_abs=1000.0)), dict(worst=dict(check["worst"], phase=2e-7)), dict(problem="x"),
                   dict(spared={}), dict(spared=dict(energy=2)), dict(spared=dict(log_abs=1)),
                   dict(worst=dict(good["worst"], scored_log_abs=0.0), share_of_limit=dict(good["share_of_limit"], scored_log_abs=0.0)),
                   dict(worst=dict(good["worst"], energy=0.0), share_of_limit=dict(good["share_of_limit"], energy=0.0)), dict(spared=dict(phase=1)), dict(spared=dict(recorded_potential=1)),
                   dict(share_of_limit=dict(good["share_of_limit"], scored_log_abs=0.0)), dict(rows=dict(rows, energy=200, t_lap=200, t_grad=200)),
                   dict(spared=dict(energy=0)), dict(spared=dict(another=1)), dict(spared=None),
                   dict(share_of_limit=dict(check["share_of_limit"], t_lap=1.01)), dict(share_of_limit={}), dict(share_of_limit=None),
                   dict(share_of_limit=dict(check["share_of_limit"], t_lap=float("nan"))), dict(tolerances=dict(HK.TOL, rtol=1.0)),
                   dict(loose=1.0), dict(start_rtol=1.0), dict(worst=dict(good["worst"], phase=1e-7)),
                   dict(share_of_limit=dict(good["share_of_limit"], phase=0.0)), dict(share_of_limit=dict(good["share_of_limit"], t_lap=0.5)),
                   dict(rows=dict(rows, log_abs=1, phase=1)), dict(rows=dict(rows, phase=rows["phase"] - 1)),
                   dict(rows=dict(rows, energy=1, t_lap=1, t_grad=1), spared={}), dict(rows=dict(rows, t_grad=10))):
        assert problem(dict(good, **change)), change
    for research in (None, [1], "x", 3):
        assert R.kernel_problem(inst, dict(c, research=research))
    assert SC.repeat_rows(16) == 864 and SC.repeat_rows(1) == 8     # 16 blocks of 32: the 992 rows on the cards of Open Problems #583


def test_the_audit_knows_the_sources_of_its_own_kernels():
    inst, (c, _) = accelerated_cards()
    assert R.kernel_problem(inst, c) is None and HK.own_digest("none") is None
    for change in (dict(sources_sha256="x"), dict(name="rounds3d"), dict(name="none")):
        assert R.kernel_problem(inst, dict(c, heg_kernel=dict(c["heg_kernel"], **change))), change


def test_a_gas_card_keeps_all_gates_of_its_statistics():
    inst, (c, _) = accelerated_cards()
    for name in ("chains", "acceptance", "modes", *R.SPREAD_GATES):
        assert R.gate_evidence(inst, dict(c, gates=[g for g in c["gates"] if g["name"] != name])), name
    from qrec_verify import stats
    # Keep every movement and spread diagnostic actually produced for a constant real energy.
    flat = np.full((c["n_chains"], c["n_steps"]), c["energy_total"])
    measured = stats.diagnose(flat, logabs=np.zeros_like(flat), acc=np.full((len(flat), 8), 0.5))
    few = measured.to_dict()["gates"]
    assert R.gate_evidence(inst, dict(c, gates=few)) and R.gate_evidence(inst, dict(c, gates=few, sigma_total=0.0))
    still = dict(c, gates=few, sigma_total=0., sigma_per_site=0., variance_total=0., values=measured.values)
    assert R.gate_evidence(inst, still) is None and R.gate_evidence(inst, dict(still, values=None))
    moving = dict(measured.values, logabs_spread=1., logabs_rhat=1.0)
    assert R.gate_evidence(inst, dict(still, values=moving))
    with_rhat = dict(still, values=moving, gates=[*few, dict(name="rhat", status="pass")])
    assert R.gate_evidence(inst, with_rhat) is None
    assert R.gate_evidence(inst, dict(with_rhat, values=dict(moving, logabs_rhat=1.2)))
    assert R.gate_evidence(inst, dict(still, values=c["values"])) and R.gate_evidence(inst, dict(still, values={}))
    for change in (dict(e_rhat=1.03), dict(logabs_rhat=1.2), dict(e_rhat=float("nan")), dict(ess_tail=10.0), dict(sigma_ratio_max_min=2.0),
                   dict(geweke_z=-3.7), dict(halves_z=4.0), dict(mser_cut_fraction=0.5), dict(alpha=2.5), dict(alpha=None),
                   dict(acceptance_mean=0.001), dict(chains_frozen_last_quarter=1), dict(acceptance_last_over_first=0.2), dict(mode_weight=0.3)):
        assert R.gate_evidence(inst, dict(c, values=dict(c["values"], **change))), change
    late = [dict(g, status="warn") if g["name"] == "acceptance" else g for g in c["gates"]]         # no move in the first quarter
    undefined = dict(c, gates=late, values=dict(c["values"], acceptance_last_over_first=None))
    named = {"/values/acceptance_last_over_first": "nan"}
    assert R.gate_evidence(inst, dict(undefined, nonfinite_fields=named)) is None and R.gate_evidence(inst, undefined)
    assert R.gate_evidence(inst, dict(undefined, gates=c["gates"], nonfinite_fields=named))
    assert R.gate_evidence(inst, dict(c, values=None)) and R.gate_evidence(inst, dict(c, values={}))


def test_the_report_keeps_the_share_of_each_limit():
    check = HK.Check(None, None, None)
    assert check._note("energy", np.array([3e-8, -5e-8]), 1e-7, 1e-3) and check.share["energy"] == pytest.approx(0.5)
    error = np.zeros(200)
    error[7] = 4e-4                                                 # one of a hundred may reach the looser limit
    assert check._note("energy", error, 1e-7, 1e-3) and check.spared == dict(energy=1) and check.share["energy"] == pytest.approx(0.5)
    error[8] = 9e-4
    assert check._note("energy", error, 1e-7, 1e-3) and check.share["energy"] == pytest.approx(0.9)
    assert not check._note("energy", np.array([2e-7]), 1e-7, 1e-3) and check.share["energy"] == pytest.approx(2)
    assert not check._note("phase", np.array([np.nan]), 1e-7) and check.report()["share_of_limit"]["phase"] == np.inf


def test_accelerated_pair_has_its_own_verdict():
    from op_verify import combine
    inst, (a, b) = accelerated_cards()
    assert a["evidence"] == b["evidence"] == "accelerated"
    r = combine(inst, a, b)
    assert r["accelerated_pair"] and r["evidence"] == "accelerated" and r["heg_kernel"]["name"] == "pair2d", r["problems"]
    assert not r["verified"] and not r["claim_ready"] and not r["new_record"]
    assert any("accelerated HEG" in e for e in R.audit(inst, a, b))      # never a standard pair
    standard = card(inst, dict(energy_per_site=-0.1, sigma_per_site=.01, status="warn", seed=7, qualified=True, state_hash="x",
                               variant="second"))
    mixed = combine(inst, a, standard)                      # another plan (--plain)
    assert not mixed["verified"] and not mixed["accelerated_pair"]


@needs_kernel
@pytest.mark.parametrize("form,samples", [("pair2d-pair-motion", 16384), ("rounds3d-three-rounds", 4096)])
def test_two_real_scores_make_a_pair(form, samples, tmp_path, monkeypatch):
    """Both measurements, their cards and the audit as a user runs them, with fewer samples. The second state has random numbers
    in it and hides weight in clusters, so its pair can't pass, but not because of the kernel"""
    import op_verify
    monkeypatch.setattr(C, "HEG", dict(C.HEG, n_chains=128, n_burn=500, min_samples=samples))
    monkeypatch.setattr(HK, "FEWEST", 1)
    inst, st = state(form, tmp_path)
    (tmp_path / "instance.json").write_text(json.dumps(inst))
    np.savez(tmp_path / "params.npz", **st.variables)
    source, cards = DATA / (form.split("-")[0] + "_state.py"), []
    for i, second in enumerate(([], ["--second"])):
        out = tmp_path / f"{i}.json"
        op_verify.main(["score", "--instance-file", str(tmp_path / "instance.json"), "--state", f"jax:{source}:build", "--params",
                        str(tmp_path / "params.npz"), "--seed", str(5 + i), "--out", str(out), *second])
        cards.append(json.loads(out.read_text()))
    a, b = cards
    for c in cards:
        assert c["evidence"] == "accelerated" and R.kernel_problem(inst, c) is None, c["heg_kernel"]
        assert c["heg_kernel"]["check"]["rows"]["scored_log_abs"] == c["n_samples"] == samples
        assert c["spin_swaps"]["all"]["accepted"] > 0 and R.spin_swaps_add_up(inst, c)
        for name, n in (("scored_log_abs", samples - 1), ("recorded_potential", 255), ("recorded_t_lap", 255), ("energy", 0)):
            wrong = copy.deepcopy(c)
            wrong["heg_kernel"]["check"]["rows"][name] = n
            assert R.kernel_problem(inst, wrong), name
    r = op_verify.combine(inst, a, b)
    assert not [p for p in r["problems"] if any(w in p for w in ("kernel", "packaged", "speed-up", "exchange", "spin-order"))], r["problems"]
    assert r["accelerated_pair"] or samples < 9999, r["problems"]
    assert r["protocol"] == [a["spin_swaps"]["protocol"]] * 2


def test_potential_energies_of_a_large_cell_fit():
    """One configuration at a time. All 256 at once would take 29 GB for the distances alone"""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    cell = C.make_cell(3, "fcc", 137, 137, 50.0)
    ewald, x = C.Ewald.build(cell.A), jnp.zeros((256, cell.n * 3))
    f = jax.jit(lambda y: jax.lax.map(ewald.energy_fn(cell.n), y)).lower(x).compile()
    assert f.memory_analysis().temp_size_in_bytes < 1e9
    y = (np.random.default_rng(1).uniform(size=(3, 274, 3)) @ cell.A).reshape(3, -1)
    np.testing.assert_allclose(C.potential_energies(ewald, 274, y), [ewald.energy_fn(274)(jnp.asarray(z)) for z in y], rtol=1e-12)


def fallen_back(c):
    c = copy.deepcopy(c)
    del c["heg_kernel"]
    describe_gas(c)
    c["physics_gates"] = [g for g in c["physics_gates"] if g["name"] != "heg_kernel"]
    c.update(heg_workers=4, speedups={"heg_kernel": {"used": False, "why_not": "r"}, "heg_workers": 4}, evidence="research")
    return c


def test_a_run_that_fell_back_still_makes_a_pair():
    from op_verify import combine
    inst, (a, b) = accelerated_cards()
    one = combine(inst, a, fallen_back(b))
    assert one["accelerated_pair"] and one["heg_kernel"]["name"] == "pair2d" and not one["verified"], one["problems"]
    both = combine(inst, fallen_back(a), fallen_back(b))
    assert both["verified"] and "accelerated_pair" not in both and both["evidence"] == "research only", both["problems"]


@pytest.mark.parametrize("change", [dict(heg_workers=2), dict(speedups=None), dict(evidence="accelerated"),
                                    dict(speedups={"heg_kernel": {"used": False, "why_not": None}, "heg_workers": 4}),
                                    dict(speedups={"heg_kernel": {"used": True, "why_not": None}, "heg_workers": 4})])
def test_the_card_must_say_what_was_used(change):
    inst, (a, b) = accelerated_cards()
    c = fallen_back(b)
    assert not R.audit_card(inst, c, "B", kernels=True)
    assert R.audit_card(inst, dict(c, **change), "B", kernels=True)
    c["research"] = dict(c["research"], speedups="off")
    assert R.audit_card(inst, c, "B", kernels=True)


@pytest.mark.parametrize("spoil", ["check", "row", "gate", "record", "other"])
def test_accelerated_pair_needs_the_comparison(spoil):
    from op_verify import combine
    inst, (a, b) = accelerated_cards()
    if spoil == "check":
        b["heg_kernel"]["check"]["pass"] = False
    elif spoil == "row":
        del b["heg_kernel"]["check"]["rows"]["recorded_t_lap"]
    elif spoil == "gate":
        b["physics_gates"] = [g for g in b["physics_gates"] if g["name"] != "heg_kernel"]
    elif spoil == "record":
        del b["heg_kernel"]
    else:
        b["heg_kernel"]["sources_sha256"] = "t"
    r = combine(inst, a, b)
    assert not r["accelerated_pair"] and not r["verified"] and r["problems"]


@pytest.mark.parametrize("more,plan,passed", [([], dict(speedups="auto", heg_workers="auto"), []),
                                              (["--plain"], dict(speedups="off"), ["--plain"]),
                                              (["--heg-workers", "3"], dict(speedups="auto", heg_workers=3), ["--heg-workers", "3"])])
def test_pair_plans_the_speedups(tmp_path, monkeypatch, more, plan, passed):
    import subprocess

    import run_pair
    path, code = tmp_path / "i.json", tmp_path / "s.py"
    path.write_text(json.dumps(instance("HEG2D", 5, 5, 10)))
    code.write_text("# test fixture")
    seen = []
    monkeypatch.setattr(subprocess, "call", lambda cmd, **k: seen.append(cmd) or -9)
    assert run_pair.main(["--instance-file", str(path), "--state", f"jax:{code}:build", "--dir", str(tmp_path / "p"), *more]) == 1
    meta = json.loads((tmp_path / "p" / "plan.json").read_text())["provenance"]
    assert {k: meta[k] for k in ("speedups", "heg_workers") if k in meta} == plan
    assert [w for w in seen[0] if w in ("--plain", "--heg-workers", "3")] == passed


def test_plain_and_workers_exclude_each_other(tmp_path):
    import run_pair
    path = tmp_path / "i.json"
    path.write_text(json.dumps(dict(model="HEG2D")))
    with pytest.raises(SystemExit, match="2"):
        run_pair.main(["--instance-file", str(path), "--state", "s", "--dir", str(tmp_path / "p"), "--plain", "--heg-workers", "2"])
    assert not (tmp_path / "p").exists()


def test_number_of_workers(small, monkeypatch):
    """One worker a core, no more than the block holds, and fewer where memory is short"""
    import os
    inst, st, x, _, parts = small
    n = x.shape[1]
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(6)), raising=False)
    f, most = M.auto_workers(parts, 4, n, 4096)
    assert 1 <= most <= 6 and M.auto_workers(parts, 4, n, 12)[1] <= 3 and M.auto_workers(parts, 4, n, 4) == (parts, 1)
    for a, b in zip(f(x[:4]), parts(x[:4])):
        np.testing.assert_array_equal(a, b)
    f(x[:3])                                                # a last, shorter chunk
    from qrec_verify import rowbatch
    for free in (1024, None):
        monkeypatch.setattr(rowbatch, "free_memory", lambda: free)
        assert M.auto_workers(parts, 4, n, 4096)[1] == 1


@pytest.mark.parametrize("count", [2, 8, 99])
def test_small_energy_sets_have_no_spare_row(count):
    c = HK.Check(None, None, None)
    t = np.zeros(count)
    t[0] = 1e-5
    assert not c.recorded(t, np.zeros_like(t))
    assert c.spared == {}


def test_nonfinite_reference_and_invalid_sign_fail():
    r = np.zeros(256)
    r[0] = np.inf
    assert not HK.Check(None, None, None).recorded(np.zeros_like(r), r)
    for sign in [np.nan, np.inf, 0., 2.]:
        k = SimpleNamespace(logpsi=lambda x: (np.array([sign]), np.zeros(1)))
        assert not HK.Check(k, None, None).amplitudes(None, reference=np.zeros(1))


@needs_kernel
@pytest.mark.parametrize("nu,nd", [(17, 9), (31, 0), (161, 23)])
def test_capped3d_pivoted_panels_and_remainders(nu, nd):
    # Zero correlation and backflow. Compare both determinants against LAPACK.
    inst = instance("HEG3D", nu, nd, 80)
    p = capped3d(7, 5)
    for key in p:
        if key != "cap":
            p[key] = np.zeros_like(p[key])
    m = np.mgrid[-4:5, -4:5, -4:5].reshape(3, -1).T
    m = np.array([q for q in m if tuple(q) > (0, 0, 0)])
    m = m[np.argsort((m*m).sum(1))]
    p.update(m_up=m[:nu//2], m_dn=m[:nd//2])
    k = HK.select(inst, p)
    frac = np.random.default_rng(31).random((8, nu+nd, 3))
    sign, lp = np.ones(8), np.zeros(8)
    for pos, waves in [(frac[:, :nu], p["m_up"]), (frac[:, nu:], p["m_dn"])]:
        if pos.shape[1]:
            a = (2*np.pi*pos)@waves.T
            sg, l = np.linalg.slogdet(np.concatenate([np.ones_like(pos[:, :, :1]), np.cos(a), np.sin(a)], axis=2))
            sign *= sg
            lp += l
    got, la = k.logpsi((frac@k.cell.A).reshape(len(frac), -1))
    np.testing.assert_array_equal(got, sign)
    np.testing.assert_allclose(la, lp, rtol=0, atol=1.e-8)


@needs_kernel
@pytest.mark.parametrize("nu,nd", [(27, 0), (59, 15), (65, 65), (181, 0), (137, 113)])
def test_rounds3d_determinants_against_lapack(nu, nd):
    """Without correlation and moves the state is the bare determinants: the kernel's own LU at many sizes."""
    k = HK.select(instance("HEG3D", nu, nd, 50), rounds3d(nu, nd, scale=0.0))
    L, rs = k.L, 50
    x = np.random.default_rng(5).random((8, nu + nd, 3)) @ k.cell.A
    sign, la = np.ones(8), np.zeros(8)
    for pos, w in ((x[:, :nu], fcc_waves(nu)), (x[:, nu:], fcc_waves(nd))):
        if pos.shape[1]:
            a = pos @ (2 * np.pi / (L * rs) * w).T
            m = np.ones((8, pos.shape[1], pos.shape[1]))
            m[:, :, 1::2], m[:, :, 2::2] = np.cos(a), np.sin(a)
            s, v = np.linalg.slogdet(m)
            sign, la = sign * s, la + v
    # what stays without fitted numbers: the contact term of pairs, the same for any even-handed rearrangement of the electrons
    def contact(x):
        d = x[:, :, None] - x[:, None]
        f = d @ np.linalg.inv(k.cell.A)
        shift = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3) @ k.cell.A
        d = (f - np.round(f)) @ k.cell.A
        r = np.sqrt((((d[..., None, :] - shift) ** 2).sum(-1)).min(-1)) / rs
        same = (np.arange(nu + nd)[:, None] < nu) == (np.arange(nu + nd) < nu)
        slope, size = rs * np.where(same, 1 / 4, 1 / 2), np.where(same, 2.4, 1.5) / np.sqrt(rs)
        u = -slope * size * np.exp(-r / size) * np.clip(1 - (r / k.rc) ** 2, 0, None) ** 3
        return (u * ~np.eye(nu + nd, dtype=bool)).sum((1, 2)) / 2
    got, value = k.logpsi(x.reshape(8, -1))
    np.testing.assert_array_equal(got, sign)
    np.testing.assert_allclose(value, la + contact(x), rtol=0, atol=1e-8)


@needs_kernel
@pytest.mark.parametrize("form", ["rounds3d-polarized", "rounds3d-everything"])
def test_rounds3d_on_crowded_and_displaced_electrons(form):
    """The two programs of the kernel agree away from ordinary positions too: clusters, all electrons in a corner, copies by the cell."""
    model, nu, nd, make_ = FORMS[form]
    k = HK.select(instance(model, nu, nd, 30), make_(nu, nd))
    r, n = np.random.default_rng(8), nu + nd
    x = r.random((40, n, 3)) @ k.cell.A
    x[10:20] *= 0.3
    x[20:30, :6] = x[20:30, :1] + 3.0 * r.normal(size=(10, 6, 3))
    s, la = k.logpsi(x.reshape(40, -1))
    e = k.energy(x.reshape(40, -1))
    np.testing.assert_allclose(e[3], la, rtol=1e-10, atol=1e-8)
    y = x + r.integers(-2, 3, size=(40, n, 3)) @ k.cell.A
    s2, l2 = k.logpsi(y.reshape(40, -1))
    np.testing.assert_allclose(l2, la, rtol=1e-10, atol=1e-7)
    assert np.array_equal(s, s2)
    one = [k.logpsi(v[None])[1][0] for v in x.reshape(40, -1)]
    assert np.array_equal(one, la)                                  # no memory of other rows


@pytest.mark.parametrize("n,dim,chains,count", [(113, 2, 7, 65), (184, 3, 128, 50)])
def test_selected_draws_match_dense_bits(n, dim, chains, count):
    import jax
    jax.config.update("jax_enable_x64", True)
    key = jax.random.PRNGKey(184031)
    a, b = [list(HK.make_draws(chains, n, dim, "one", sparse=use)(key, count))
            for use in (False, True)]
    assert len(a) == len(b)
    for old, new in zip(a, b):
        assert len(old) == len(new) == 3
        for x, y in zip(old, new):
            assert x.dtype == y.dtype and x.shape == y.shape
            assert x.tobytes() == y.tobytes()


def test_selected_coordinates_are_the_dense_endpoints():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    if jax.__version__ != "0.8.3" or not jax.config.jax_threefry_partitionable:
        pytest.skip("requires pinned partitionable JAX")
    i = jnp.array([0, 183, 0, 183])
    for seed in (0, 1, 9001):
        key = jax.random.key(seed, impl="threefry2x32")
        full = jax.random.normal(key, (len(i), 184, 3))
        actual = HK._selected_normal(key, i, 184, 3)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(full[jnp.arange(len(i)), i]))


def test_changed_coordinates_leave_the_dense_draws(monkeypatch, capsys):
    import jax
    jax.config.update("jax_enable_x64", True)
    if (jax.__version__ != "0.8.3" or jax.default_backend() != "cpu"
            or not jax.config.jax_threefry_partitionable
            or jax.config.jax_default_prng_impl != "threefry2x32"):
        pytest.skip("requires pinned partitionable CPU JAX")
    normal = HK._selected_normal
    monkeypatch.setattr(HK, "_selected_normal", lambda *args: normal(*args) + 0.001)
    draws, dense = HK.make_draws(4, 32, 2, "one"), HK.make_draws(4, 32, 2, "one", sparse=False)
    for seed in (5, 6):                                     # the call that finds out, and a later one
        for new, old in zip(draws(jax.random.PRNGKey(seed), 70), dense(jax.random.PRNGKey(seed), 70), strict=True):
            for a, b in zip(new, old, strict=True):
                assert a.tobytes() == b.tobytes()
    assert capsys.readouterr().out.count("differ from dense JAX") == 1


@needs_kernel
def test_one_bad_row_of_a_few_is_judged_by_a_hundred(small):
    """A lone row near a zero may not decide a run by itself: a hundred rows do, with one to spare."""
    inst, st, x, f, parts = small
    x = np.tile(x, (8, 1)) + 1e-3 * np.arange(128)[:, None]

    class Rows(Wrong):
        def energy(self, y):
            e, t, g, la = self.k.energy(y)
            hit = np.isin(y[:, 0], x[list(self.fault), 0])
            return e, t + 3e-4 * hit * np.maximum(1, np.abs(t)), g, la
    k = HK.select(inst, st.variables)
    for bad, good in (((), True), ((3,), True), ((3, 5), False)):
        c = HK.Check(Rows(k, bad), f, parts)
        assert c.energies_of(x, 8, 16) == c.report()["pass"] == good
        assert c.rows["t_lap"] == (100 if bad else 8) and c.spared == ({"t_lap": 1} if bad == (3,) else {})


@needs_kernel
def test_the_code_of_the_energies_is_compared_on_every_sample(small):
    """Its own log|psi| off by 1e-5 on one sample in fifty: only the comparison on all scored samples can see that."""
    inst, st = small[:2]
    cell = C.cell_from_instance(inst)
    r = C.collect(st.model, st.variables, cell, seed=1, n_chains=128, n_burn=60, thin=5, block=8, min_samples=1024, chunk=64,
                  max_seconds=600, method="revrev", kernel=Wrong(HK.select(inst, st.variables), "scored"), log=lambda *_: None)
    assert r["incomplete"] and r["stop"] == "kernel_mismatch" and "scored_log_abs" in r["kernel_check"]["problem"]


@needs_kernel
def test_potential_energies_are_compared_at_the_end(small, monkeypatch):
    inst, st = small[:2]
    good = C.evaluate(inst, st.model, st.variables, seed=1, kernel=HK.select(inst, st.variables), log=lambda *_: None, **SHORT)
    rows = good["heg_kernel"]["check"]["rows"]
    assert good["heg_kernel"]["check"]["pass"] and rows["recorded_potential"] == 256 and rows["scored_log_abs"] == good["n_samples"]
    late = Wrong(HK.select(inst, st.variables), "")
    late.energy = lambda x: (lambda e, t, g, la: (e + 1e-4 * (len(x) > 100), t, g, la))(*late.k.energy(x))
    bad = C.evaluate(inst, st.model, st.variables, seed=1, kernel=late, log=lambda *_: None, **SHORT)
    gate = next(g for g in bad["physics_gates"] if g["name"] == "heg_kernel")
    assert not gate["pass"] and "recorded_potential" in gate["detail"] and not bad["qualified"]


@needs_kernel
def test_builds_of_one_source_with_other_flags_are_kept_apart():
    source = HK.rounds3d.Rounds3D.sources[1:2]
    a, b, c = (HK.build(source, flags=f) for f in (HK.rounds3d.ENGINE, (*HK.rounds3d.ENGINE, "-DOTHER"), HK.rounds3d.ENGINE))
    assert a is c and a is not b


def test_numbers_of_an_unforeseen_form_leave_the_ordinary_code():
    inst = instance("HEG3D", 9, 9, 10)
    good = rounds3d(9, 9, ("spin", "law"))
    assert HK.rounds3d.refuse(inst, good) is None
    for change in (dict(u0=np.zeros(9)), dict(top=np.zeros((0, 2))), dict(c=np.array(1.0)), dict(b=np.zeros((2, 2))), dict(reach=np.zeros(3)),
                   dict(first=np.zeros(2)), dict(wave=np.zeros(3)), dict(wave=good["wave"] * 1e200), dict(wave=good["wave"] * 1000),
                   dict(cq=np.zeros((3, 4, 1)) + 1), dict(t=np.zeros(0)), dict(u1=np.zeros((2, 0)))):
        kernel, why = HK.automatic(inst, dict(good, **change))
        assert kernel is None and why, change.keys()


@needs_kernel
def test_an_open_shell_the_state_fills_in_another_way(tmp_path):
    """The law of lifts depends on which waves of an open shell are empty. The state chooses them itself, whatever its orbitals
    are. The kernel takes the orbitals, so here the two differ, and the comparison at the start has to stop it."""
    import jax
    FORMS["rounds3d-open-shell"] = ("HEG3D", 9, 5, lambda u, d: rounds3d(u, d, ("law",)))
    try:
        inst, st = state("rounds3d-open-shell", tmp_path)
    finally:
        del FORMS["rounds3d-open-shell"]
    k = HK.select(inst, st.variables)
    x = (np.random.default_rng(3).uniform(size=(16, 14, 3)) @ k.cell.A).reshape(16, -1)
    f = jax.jit(C.logpsi_fn(st.model, st.variables))
    assert not HK.Check(k, f, None).amplitudes(x)
