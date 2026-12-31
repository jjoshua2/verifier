"""The spin-order check (qrec_verify/heg_spins.py) on states whose settled spin order is known, and on states that must fail."""
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import run_pair  # noqa: E402
from op_verify import combine  # noqa: E402
from qrec_verify import continuum as CT, heg_spins as HS, research as R  # noqa: E402
from research_cards import evidence  # noqa: E402
from test_heg_kernels import accelerated_cards, fallen_back, instance  # noqa: E402

QUIET = dict(log=lambda s: None)
FIXED = dict(QUIET, step=0.2)    # bohr, about half of the moves of Sites accepted
SIDE = 4                                            # the electrons sit on 4 x 4 sites of the square cell
NEXT = np.array([[(a + 1) % SIDE * SIDE + b, a * SIDE + (b + 1) % SIDE] for a in range(SIDE) for b in range(SIDE)])


class Sites:
    """Electrons tied to the sites of a lattice with one electron each. coupling: every pair of like spins on next sites costs
    this much log|psi|. The spins of the settled state follow from the coupling alone, and moves never change them."""

    def __init__(self, coupling, pinned=0.0):
        self.cell = CT.make_cell(2, "square", 8, 8, 5.0)
        self.sites = jnp.asarray(np.stack(np.meshgrid(*[np.arange(SIDE) + 0.5] * 2, indexing="ij"), -1).reshape(-1, 2) / SIDE)
        self.spin = jnp.where(jnp.arange(16) < 8, 1.0, -1.0)
        self.coupling, self.pinned = coupling, pinned
        self.f = jax.jit(jax.vmap(self.one))

    def one(self, x):
        f = x.reshape(16, 2) @ jnp.linalg.inv(jnp.asarray(self.cell.A))
        d = f[:, None] - self.sites
        d = ((d - jnp.round(d)) ** 2).sum(-1) * SIDE ** 2
        on = jnp.argmin(d, 1)
        count = jnp.zeros(16).at[on].add(1.0)
        s = jnp.zeros(16).at[on].add(self.spin)
        bonds = (s[:, None] * s[NEXT]).sum()
        alternate = (s * (-1.0) ** (jnp.arange(16) // SIDE + jnp.arange(16) % SIDE)).sum()
        return jnp.where((count == 1).all(), -40 * d.min(1).sum() - 0.5 * self.coupling * bonds + self.pinned * alternate, -jnp.inf)

    def __call__(self, x):
        return np.asarray(self.f(jnp.asarray(x)))

    def samples(self, spins, seed, chains=128):
        """Electrons near their sites, the spins as given by spins(rng), an order of the sites, up electrons first"""
        rng = np.random.default_rng(seed)
        x = np.array([np.asarray(self.sites)[spins(rng)] for _ in range(chains)])
        # exp(2 log|psi|) of one electron is a Gaussian of variance 1 / 160 in units of the site distance
        x = x + rng.normal(size=x.shape) / 160 ** 0.5 / SIDE
        return (x @ self.cell.A).reshape(chains, 1, -1)

    def settled(self, seed, chains=128):
        """Exact samples of the spins: all 12,870 arrangements with their weights"""
        from itertools import combinations
        up = np.array(list(combinations(range(16), 8)))
        s = -np.ones((len(up), 16))
        np.put_along_axis(s, up, 1.0, 1)
        w = -self.coupling * (s[:, :, None] * s[:, NEXT]).sum((1, 2))
        w = np.exp(w - w.max())
        order = np.concatenate([up, np.argsort(s, 1, kind="stable")[:, :8]], 1)
        return self.samples(lambda rng: order[rng.choice(len(up), p=w / w.sum())], seed, chains)


def random_spins(rng):
    return rng.permutation(16)


def test_spin_order_counts_neighbours_and_long_waves():
    c = CT.make_cell(3, "fcc", 9, 7, 4.0)
    x = np.random.default_rng(2).random((5, 16, 3)) @ c.A
    got = HS.spin_order(c)(x.reshape(5, -1))
    images = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3) @ c.A
    spin = np.where(np.arange(16) < 9, 1, -1)
    for r, (near, wave) in zip(x, got):
        want = 0
        for i in range(16):
            for j in range(i):
                want -= spin[i] * spin[j] * (np.linalg.norm(r[i] - r[j] + images, axis=1).min() < 2 * c.rs)
        assert near == want
        b = 2 * np.pi * np.linalg.inv(c.A).T
        k = [m @ b for m in np.stack(np.meshgrid(*[[-2, -1, 0, 1, 2]] * 3, indexing="ij"), -1).reshape(-1, 3) if m.any()]
        low = min(np.linalg.norm(q) for q in k)
        s = [abs((spin * np.exp(1j * r @ q)).sum()) ** 2 / 16 for q in k if np.linalg.norm(q) < 1.0001 * low]
        assert len(s) == 8 and abs(wave - np.mean(s)) < 1e-9


@pytest.mark.parametrize("coupling", [0.0, 0.15, -0.3])
def test_settled_spins_pass_and_others_fail(coupling):
    """No moves of electrons can change the spins of these samples. Random spins are settled without a coupling, and only then."""
    state = Sites(coupling)
    good = HS.compare(state.cell, state, state.settled(3), seed=4, **FIXED)
    assert good["verdict"] == HS.SETTLED, good
    bad = HS.compare(state.cell, state, state.samples(random_spins, 3), seed=4, **FIXED)
    assert bad["verdict"] == (HS.UNSETTLED if coupling else HS.SETTLED), bad
    assert HS.gate(bad)["pass"] == (not coupling) and good["exchanged"] > 20
    if coupling:
        # opposite neighbours more often than by chance for a positive coupling. The copies end where the exact samples are.
        assert np.sign(bad["neighbours"]["t"]) == np.sign(coupling)
        gap = bad["neighbours"]["after"] - good["neighbours"]["recorded"]
        assert abs(gap) < 5 * np.hypot(bad["neighbours"]["standard_error"], good["neighbours"]["standard_error"])


def test_no_false_alarm_on_settled_samples(monkeypatch):
    """Fifty sets of exact samples: none fails, and the scores have the spread of Student's t."""
    monkeypatch.setattr(HS, "FEWEST", 80)
    monkeypatch.setattr(HS, "TRIES", 5)
    state = Sites(0.15)
    runs = [HS.compare(state.cell, state, state.settled(100 + s), seed=s, **FIXED) for s in range(50)]
    assert all(r["verdict"] == HS.SETTLED for r in runs), [r["worst_t"] for r in runs]
    t = np.array([[r[k]["t"] for k in ("neighbours", "log_psi")] for r in runs])
    assert 0.6 < t.std() < 1.4 and abs(t.mean()) < 0.5


def test_refused_exchanges_decide_nothing():
    """Spins held on the two halves of a chessboard: exchanges are refused, the check says so and doesn't pass."""
    state = Sites(0.0, pinned=20.0)
    chess = np.argsort((np.arange(16) // SIDE + np.arange(16) % SIDE) % 2, kind="stable")
    r = HS.compare(state.cell, state, state.samples(lambda rng: chess, 1), seed=1, **FIXED)
    assert r["verdict"] == HS.UNDECIDED and r["tried"] == HS.PARTS * HS.FEWEST and "are needed" in r["detail"]
    assert HS.gate(r)["status"] == "warn" and HS.gate(r)["pass"]


def test_the_compiled_code_is_compared_at_the_end():
    state = Sites(0.0)
    x = state.settled(3, chains=16)
    off = lambda y: state(y) + 1e-3
    with pytest.raises(ValueError, match="differs from the state"):
        HS.compare(state.cell, off, x, seed=1, reference=state, **FIXED)
    r = HS.compare(state.cell, state, x, seed=1, reference=state, energy=lambda y: np.full(16, 3.2), energies=np.full(16, 1.6), **FIXED)
    assert r["kernel_max_diff"] == 0 and r["energy_change_per_electron"] == dict(mean=pytest.approx(0.1), standard_error=pytest.approx(0), hartree=True)


def test_a_failing_kernel_leaves_the_check_to_the_state(monkeypatch):
    calls = []

    def check(cell, ser, *, seed, moves, log, fast=None, energy=None):
        calls.append(fast is not None)
        return HS.unavailable("differs", log) if fast else dict(verdict=HS.UNSETTLED, detail="moved")
    monkeypatch.setattr(HS, "after_score", check)
    r = CT._spin_order(SimpleNamespace(n=12, n_up=6), {}, 7, "all", print, SimpleNamespace(logpsi=None, energy=None))
    assert calls == [True, False] and r["kernel_fallback"] == "differs" and not HS.gate(r)["pass"]


SHORT = dict(seed=3, min_samples=4096, crowding=False, **QUIET)


def test_every_score_runs_it_without_changing_the_measurement(monkeypatch):
    inst = instance("HEG2D", 5, 5, 5)
    model = CT.slater_model(CT.cell_from_instance(inst))
    on = CT.evaluate(inst, model, {}, **SHORT)
    assert on["heg_spin_order"]["verdict"] == HS.SETTLED, on["heg_spin_order"]
    assert on["physics_gates"][-1]["name"] == "spin_order" and on["physics_gates"][-1]["status"] == "pass"
    monkeypatch.setattr(HS, "after_score", lambda *a, **k: dict(verdict=HS.UNSETTLED, detail="moved"))
    off = CT.evaluate(inst, model, {}, **SHORT)
    for key in ("energy_total", "sigma_total", "gates", "values", "n_samples", "n_burn", "step_bohr", "state_hash"):
        assert repr(on[key]) == repr(off[key]), key
    assert on["physics_gates"][:-1] == off["physics_gates"][:-1]
    assert off["status"] == "fail" and off["qualified"] is False and "spin_order" in run_pair.failed_checks(off)
    assert run_pair.crowded_starts(off, "heg_spin_order") == dict(verdict=HS.UNSETTLED, detail="moved")


def test_one_spin_has_nothing_to_settle():
    inst = instance("HEG2D", 5, 0, 5)
    c = CT.evaluate(inst, CT.slater_model(CT.cell_from_instance(inst)), {}, **SHORT)
    assert c["heg_spin_order"]["verdict"] == HS.ONE_SPIN and c["physics_gates"][-1]["status"] == "pass"


@pytest.mark.parametrize("verdict", [HS.SETTLED, HS.BORDERLINE, HS.UNDECIDED])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_pair_audit(verdict):
    inst, cards = accelerated_cards()
    for c in cards:
        evidence(inst, c, "heg_spin_order", verdict)
    a, b = cards
    assert combine(inst, a, b)["accelerated_pair"], combine(inst, a, b)["problems"]
    record = b["heg_spin_order"]
    problem = lambda r: any("spin-order evidence" in p for p in R.audit_card(inst, dict(b, heg_spin_order=r), "B", kernels=True))    # noqa: E731
    assert not problem(record)
    for wrong in (HS.UNSETTLED, HS.ONE_SPIN, HS.NOT_RUN, None):
        assert problem(dict(record, verdict=wrong)) and problem(dict(verdict=wrong))
    for change in (dict(worst_t=1000.0), dict(worst_t=None), dict(exchanged=record["tried"] + 1.0), dict(needed=0), dict(chains=64),
                   dict(tried=1), dict(tried=record["tried"] * 2 if verdict != HS.SETTLED else 7), dict(log_psi={}), dict(neighbours=None),
                   dict(log_psi=dict(record["log_psi"], t=1000.0)), dict(log_psi=dict(record["log_psi"], after=11.0)),
                   dict(log_psi=dict(record["log_psi"], t=1000.0, after=510.0), worst_t=1000.0),
                   # a small error beside large means, no error at all, and an integer no float can hold
                   dict(log_psi=dict(recorded=369.0, after=369.0001, standard_error=1e-8, t=0.0)),
                   dict(log_psi=dict(recorded=-1000.0, after=-999.9999, standard_error=1e-8, t=0.0)),
                   dict(log_psi=dict(recorded=369.0, after=369.0001, standard_error=0.0, t=0.0)),
                   dict(log_psi=dict(recorded=369.0, after=369.0, standard_error=0.0, t=1.0)),
                   dict(log_psi=dict(recorded=369.0, after=369.0 + 1e-11, standard_error=1e-15, t=0.0)),
                   dict(log_psi=dict(recorded=369.0, after=369.0 + 1e-11, standard_error=0.0, t=0.0)),
                   dict(log_psi=dict(recorded=369.0, after=369.0 + 1e-8, standard_error=1e-20, t=0.0)),
                   dict(log_psi=dict(recorded=369.0, after=369.0 + 1e-8, standard_error=1e-320, t=-HS.CERTAIN), worst_t=HS.CERTAIN),
                   dict(log_psi=dict(recorded=369.0, after=368.0, standard_error=0.0, t=HS.CERTAIN), worst_t=HS.CERTAIN),
                   dict(log_psi=dict(recorded=369.0, after=369.1, standard_error=1.0, t=HS.CERTAIN), worst_t=HS.CERTAIN),
                   dict(log_psi=dict(record["log_psi"], after=10 ** 400)), dict(exchanged=10 ** 400), dict(worst_t=float("inf"))):
        assert problem(dict(record, **change)), change
    assert problem(dict(verdict=verdict)) and problem(dict(record, exchanged=0.0 if verdict != HS.UNDECIDED else 60.0))
    assert R.audit_card(inst, {k: v for k, v in b.items() if k != "heg_spin_order"}, "B", kernels=True)
    assert R.audit_card(inst, dict(b, physics_gates=b["physics_gates"][:-1]), "B", kernels=True)
    # Without the check, its gate and its place in the plan the card is no older one but an incomplete one
    for name, gate in (("heg_spin_order", "spin_order"), ("heg_crowding", "crowded_starts")):
        bare = dict({k: v for k, v in b.items() if k != name}, research={k: v for k, v in b["research"].items() if k != name},
                    physics_gates=[g for g in b["physics_gates"] if g["name"] != gate])
        assert any("evidence" in p for p in R.audit_card(inst, bare, "B", kernels=True)) and not combine(inst, a, bare)["accelerated_pair"]
        standard = {k: v for k, v in bare.items() if k not in ("heg_kernel", "speedups")}
        assert any("evidence" in p for p in R.audit_card(inst, standard, "B"))


@pytest.mark.parametrize("coupling", [0.15, -0.3])
def test_exchanges_settle_the_spins(coupling):
    """Nothing but exchanges acts on the spins here. From random ones they reach the exact averages, and stay there."""
    state = Sites(coupling)
    look, want = HS.spin_order(state.cell), state.settled(1, chains=4000).reshape(4000, -1)
    exact, spread = look(want).mean(0), look(want).std(0)
    x = state.samples(random_spins, 3, chains=512).reshape(512, -1)
    assert np.abs((look(x).mean(0) - exact) / spread * 512 ** 0.5).max() > 8
    swaps = HS.Swaps(state.cell, state, seed=2)
    x, la = swaps.go(x, state(x), 200)
    np.testing.assert_allclose(la, state(x), atol=1e-12)
    assert np.abs((look(x).mean(0) - exact) / spread * 512 ** 0.5).max() < 4.5
    assert swaps.report()["tried"] == 200 and 20 < swaps.accepted < 200
    # an exact sample stays one
    y = state.settled(5, chains=512).reshape(512, -1)
    y, _ = swaps.go(y, state(y), 50)
    assert np.abs((look(y).mean(0) - exact) / spread * 512 ** 0.5).max() < 4.5


@pytest.mark.parametrize("second", [False, True])
def test_a_score_with_exchanges_has_the_exact_energy(second):
    """The plane-wave determinant: its energy is a formula"""
    inst = instance("HEG2D", 5, 5, 5)
    cell = CT.cell_from_instance(inst)
    run = lambda **k: CT.evaluate(inst, CT.slater_model(cell), {}, **dict(SHORT, min_samples=16384), second=second, **k)
    card = run(spin_swaps=True)
    used = card["spin_swaps"]
    assert used["warm_up"]["tried"] >= 20 * 10 and used["per_sample"] == HS.SWAPS
    assert used["all"]["tried"] == used["warm_up"]["tried"] + HS.SWAPS * card["n_samples"] // card["n_chains"]
    assert 0 < used["all"]["accepted"] < used["all"]["tried"] and "exchanges" in card["sampler"]
    want = CT.hf_energy(cell)["E_HF_per_electron"]
    assert abs(card["energy_per_site"] - want) < 4 * card["sigma_per_site"]
    assert "spin_swaps" not in run()


def test_one_spin_has_nothing_to_exchange():
    inst = instance("HEG2D", 5, 0, 5)
    a, b = (CT.evaluate(inst, CT.slater_model(CT.cell_from_instance(inst)), {}, spin_swaps=k, **SHORT) for k in (True, False))
    assert "spin_swaps" not in a and a["energy_total"] == b["energy_total"]


def test_audit_of_the_exchanges():
    inst, cards = accelerated_cards()
    n, burn, steps = inst["n_sites"], 7300, 512
    for a, moves in zip(cards, ("all", "one")):
        first = HS.warm_up(burn, n, moves)
        used = dict(warm_up=dict(tried=first, accepted=first // 5 + 0.5), all=dict(tried=first + HS.SWAPS * steps, accepted=first // 5 + 700.25),
                    per_sample=HS.SWAPS, protocol=HS.PROTOCOL)
        good = dict(a, spin_swaps=used, research=dict(a["research"], heg_spin_swaps=True), moves=moves, n_burn=burn, n_steps=steps,
                    n_chains=128, n_samples=128 * steps)
        objects = lambda c: any("spin exchanges outside the plan" in str(p) for p in R.audit_card(inst, c, "A", kernels=True))
        none = {k: v for k, v in good.items() if k != "spin_swaps"}
        off, plain = dict(good["research"], heg_spin_swaps=False), dict(good["research"], heg_spin_swaps=False, speedups="off")
        silent = {k: v for k, v in good["research"].items() if k != "heg_spin_swaps"}
        assert not objects(good) and not objects(dict(none, research=plain))
        for bad in (none, dict(good, research=off), dict(good, research=plain), dict(good, research=silent), dict(none, research=silent),
                    dict(none, research=off), dict(good, spin_swaps=None), dict(good, spin_swaps=[1]), dict(good, n_steps=511),
                    dict(good, n_burn=burn - 2 * n), dict(good, moves="both"), *(dict(good, spin_swaps=dict(used, **change)) for change in (
                        dict(per_sample=1), dict(protocol="another"), dict(all=used["warm_up"]), dict(all=None), dict(warm_up=dict(tried=0, accepted=0)),
                        dict(all=dict(tried=first + HS.SWAPS * steps - 1, accepted=first // 5 + 700.25)), dict(all=dict(used["all"], accepted=float("nan"))),
                        dict(warm_up=dict(tried=1, accepted=0), all=dict(tried=1, accepted=0)),
                        # more accepted between samples than tried there, and fewer than none
                        dict(warm_up=dict(tried=first, accepted=0), all=dict(used["all"], accepted=HS.SWAPS * steps + 1.0)),
                        dict(all=dict(used["all"], accepted=first // 5 - 1)),
                        # no mean of whole numbers over 128 chains
                        dict(all=dict(used["all"], accepted=first // 5 + 700.001)), dict(warm_up=dict(tried=first, accepted=0.001))))):
            assert objects(bad), bad.get("spin_swaps")


def test_a_pair_says_that_it_swapped_whatever_code_ran():
    inst, cards = accelerated_cards()
    a, b = (fallen_back(c) for c in cards)
    for pair in (cards, (a, b)):
        out = combine(inst, *pair)
        assert out["protocol"] == [HS.PROTOCOL] * 2 and not out["problems"], out["problems"]
    assert out["evidence"] == "research only"
    plain = {k: v for k, v in b.items() if k != "spin_swaps"}
    out = combine(inst, a, plain)
    assert out["protocol"] == [HS.PROTOCOL, None] and out["problems"] and not out["verified"]
    assert "protocol" not in combine(inst, {k: v for k, v in a.items() if k != "spin_swaps"}, plain)
    for broken in ([1], "x", None, 3):                              # no crash, an unverified pair
        out = combine(inst, dict(a, spin_swaps=broken), b)
        assert out["protocol"] == [None, HS.PROTOCOL] and out["problems"] and not out["verified"]


def test_exchanges_do_not_hide_frozen_electrons(monkeypatch):
    inst = instance("HEG2D", 5, 5, 5)
    cell = CT.cell_from_instance(inst)
    monkeypatch.setattr(CT, "_displacement", lambda key, shape, *a: jnp.zeros(shape))
    r = CT.collect(CT.slater_model(cell), {}, cell, seed=3, n_chains=32, n_burn=100, thin=2, block=8, min_samples=512, max_seconds=600,
                   spin_swaps=True, **QUIET)
    assert r["spin_swaps"]["all"]["accepted"] > 1 and np.ptp(r["logabs"], axis=1).max() > 0 and r["acc"].max() == 0


def test_the_same_change_in_every_chain_is_no_silence():
    before = np.random.default_rng(1).normal(size=(128, 3))
    for shift, verdict in ((0.0, HS.SETTLED), (2.0, HS.UNSETTLED), (-1.0, HS.UNSETTLED)):
        after = np.round(before * [0, 1, 1]) + [shift, 0, 0]
        r = HS.judge(np.round(before * [0, 1, 1]), after, exchanged=100, needed=4)
        assert r["verdict"] == verdict and np.sign(r["neighbours"]["t"]) == np.sign(shift) and np.isfinite(r["worst_t"])
    with pytest.raises(ValueError, match="not finite"):
        HS.judge(before, before * [1, np.nan, 1], exchanged=100, needed=4)


def test_the_step_was_fixed_before_the_samples(monkeypatch):
    """The one of the measurement, tuned in its warm-up. For moves of one electron it is sqrt(n) longer"""
    inst, seen = instance("HEG2D", 5, 5, 5), {}
    compare = HS.compare
    monkeypatch.setattr(HS, "compare", lambda *a, step, **k: seen.setdefault("r", compare(*a, step=step, **k)))
    for second in (False, True):
        seen.clear()
        card = CT.evaluate(inst, CT.slater_model(CT.cell_from_instance(inst)), {}, second=second, **SHORT)
        assert seen["r"]["step_bohr"] == pytest.approx(card["step_bohr"] / (10 ** 0.5 if second else 1))
        assert 0.3 < seen["r"]["moves_accepted"] < 0.7 and card["heg_spin_order"]["verdict"] == HS.SETTLED
    state = Sites(0.15)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="a step of"):
            compare(state.cell, state, state.settled(3, chains=8), seed=1, step=bad, log=print)


def test_a_check_that_did_not_run_fails_the_score(monkeypatch):
    inst = instance("HEG2D", 5, 5, 5)

    def broken(*a, **k):
        raise RuntimeError("no memory")
    monkeypatch.setattr(HS, "compare", broken)
    card = CT.evaluate(inst, CT.slater_model(CT.cell_from_instance(inst)), {}, **SHORT)
    assert card["heg_spin_order"]["verdict"] == HS.NOT_RUN and "no memory" in card["heg_spin_order"]["reason"]
    assert card["status"] == "fail" and not card["qualified"] and run_pair.failed_checks(card) == ["spin_order"]


def test_real_records_hold_with_their_own_rounding():
    """What judge() writes passes the audit's arithmetic, for means far larger than their scatter too"""
    rng = np.random.default_rng(7)
    first, look = HS.cycles_of(16)
    tried = (first + HS.LOOKS * look) * HS.PARTS
    for offset in (0.0, 1e3, -1e7):
        for scatter in (1.0, 1e-3):
            for shift in (0.0, 0.4):
                before = offset + rng.normal(size=(128, 3))
                r = HS.judge(before, before + scatter * (rng.normal(size=(128, 3)) + shift), exchanged=60.0, needed=4.0)
                assert HS.record_problem(dict(r, tried=tried, exchanged=60.0, needed=4.0, chains=128), 16, 8, 128) is None
