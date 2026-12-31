"""The optional crowded-start check (qrec_verify/heg_crowding.py) on states whose hidden weight is known."""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import op_verify  # noqa: E402
import run_pair  # noqa: E402
from qrec_verify import continuum as CT, heg_crowding as HC  # noqa: E402


def cell(lattice="square", n=12, dim=2):
    return CT.make_cell(dim, lattice, n, 0, 5.0)


def instance(n=12):
    return dict(instance_id=f"HEG2D/square_{n}_P_{n}_0_5", model="HEG2D", lattice="square", boundary="P", n_sites=n,
                params=dict(N_up=n, N_dn=0, rs=5.0), rows=[])


class Pairs:
    """exp of a soft pair repulsion, plus `well` for every electron with more than six others close by."""
    def __init__(self, c, well=0.):
        self.c, self.well = c, well

    def apply(self, variables, x):
        c = self.c
        r = x.reshape(len(x), c.n, c.dim)
        f = (r[:, :, None] - r[:, None]) @ jnp.linalg.inv(jnp.asarray(c.A))
        d2 = (((f - jnp.round(f)) @ jnp.asarray(c.A))**2).sum(-1) / c.rs**2
        off = 1 - jnp.eye(c.n)
        close = (jnp.exp(-d2 / 0.5) * off).sum(-1)
        return (-1.5 * close + self.well * jax.nn.sigmoid(8 * (close - 6))).sum(-1)


@pytest.mark.parametrize("dim,lattice", [(2, "square"), (2, "triangular"), (3, "sc"), (3, "fcc"), (3, "bcc")])
def test_nearest_image_and_crowding(dim, lattice):
    c = cell(lattice, 16, dim)
    rng = np.random.default_rng(3)
    d = rng.normal(size=(40, dim)) @ c.A
    got = HC.nearest_image(c, d)
    grid = np.array(np.meshgrid(*[np.arange(-5, 6)] * dim)).reshape(dim, -1).T @ c.A
    best = np.sqrt((((d[:, None] + grid)**2).sum(-1)).min(1))
    np.testing.assert_allclose(np.linalg.norm(got, axis=1), best, atol=1e-9 * c.rs)
    x = rng.random((3, c.n, dim)) @ c.A
    x[1] = 1e-3 * rng.random((c.n, dim))
    assert HC.crowding(c, x)[1] == c.n - 1
    assert HC.crowding(c, x)[0] < c.n - 1


def test_squeeze_moves_one_cluster_only():
    c = cell(n=30)
    host = np.random.default_rng(1).random((44, 30, 2)) @ c.A
    x, size, factor = HC.squeeze(c, host, np.random.default_rng(2))
    moved = (np.abs(x - host).max(-1) > 0).sum(1)
    np.testing.assert_array_equal(moved, size)
    assert set(size) == {4, 6, 9, 13, 17, 23, 30} and set(factor) == set(HC.SQUEEZE)
    assert HC.crowding(c, x[(size == 30) & (factor == 0.12)]).min() == 29


QUIET = dict(log=lambda s: None)


def test_sound_state_is_clear_and_trap_is_found():
    c, inst = cell(), instance()
    sound = HC.check(inst, Pairs(c), {}, seed=5, moves=1500, **QUIET)
    assert sound["verdict"] == HC.CLEAR and sound["dissolved"] == HC.CHAINS and sound["uniform"]["apart"] < 6, sound
    trap = HC.check(inst, Pairs(c, well=30.), {}, seed=5, moves=1500, **QUIET)
    assert trap["verdict"] == HC.HIDDEN and trap["hidden_most_neighbors"] > 6, trap
    assert trap["hidden_highest_log_psi"] > trap["ordinary"]["high"]
    assert trap["uniform"]["apart"] < 6         # uniform starts, the only ones the scorer has, do not see it
    again = HC.check(inst, Pairs(c), {}, seed=5, moves=1500, **QUIET)
    assert {k: v for k, v in again.items() if k != "wall_s"} == {k: v for k, v in sound.items() if k != "wall_s"}


@pytest.mark.parametrize("second", [False, True])
def test_every_score_runs_it_without_changing_the_measurement(second):
    c, inst = cell(n=5), instance(5)
    kw = dict(seed=3, min_samples=4096, second=second, **QUIET)
    model = CT.slater_model(c)
    on, off = (CT.evaluate(inst, model, {}, crowding=k, **kw) for k in (True, False))
    assert on["heg_crowding"]["verdict"] == HC.CLEAR, on["heg_crowding"]
    assert off["heg_crowding"]["verdict"] == HC.NOT_RUN and "skipped" in off["heg_crowding"]["detail"]
    for key in ("energy_total", "sigma_total", "gates", "values", "n_samples", "n_burn", "step_bohr", "state_hash"):
        assert repr(on[key]) == repr(off[key]), key
    strip = lambda card: [g for g in card["physics_gates"] if g["name"] != "crowded_starts"]
    assert strip(on) == strip(off) and len(strip(on)) == len(on["physics_gates"]) - 1
    crowded = [next(g["status"] for g in card["physics_gates"] if g["name"] == "crowded_starts") for card in (on, off)]
    assert crowded == ["pass", "warn"]


def test_hidden_weight_fails_the_score():
    c, inst = cell(), instance()
    sound, trap = (CT.evaluate(inst, Pairs(c, well=w), {}, seed=3, min_samples=4096, **QUIET) for w in (0., 30.))
    assert sound["heg_crowding"]["verdict"] == HC.CLEAR
    assert trap["heg_crowding"]["verdict"] == HC.HIDDEN
    assert trap["status"] == "fail" and trap["qualified"] is False
    assert "crowded_starts" in run_pair.failed_checks(trap)
    assert run_pair.crowded_starts(trap)["verdict"] == HC.HIDDEN
    # The other gates have nothing to say about it.
    names = lambda card: {g["name"] for g in card["physics_gates"] if not g["pass"]}
    assert names(trap) - names(sound) == {"crowded_starts"}


def series(end, before=None):
    return np.array([end if before is None else before] * 7 + [end], dtype=float)


def test_judge():
    rng = np.random.default_rng(0)
    fine = rng.normal(-100, 3, 64)
    ref = HC.ordinary(rng.normal(-100, 3, 4000), rng.integers(3, 6, 200))
    size, factor, calm = np.full(64, 9), np.full(64, 0.25), np.full(64, 4)
    few = np.arange(64) < 5
    crowded = np.where(few, 14, 4)
    judge = lambda log, near: HC.judge(ref, size, factor, log, near)
    assert judge(series(fine), calm)["verdict"] == HC.CLEAR
    r = judge(series(np.where(few, -900., fine)), crowded)
    assert r["verdict"] == HC.CLEAR and r["crowded_low"] == 5 and r["dissolved"] == 59
    assert r["crowded_low_starts"] == [dict(electrons=9, squeeze=0.25, chains=5)]
    r = judge(series(fine), crowded)                                # crowded at an ordinary density
    assert r["verdict"] == HC.BORDERLINE and r["borderline"] == 5
    r = judge(series(np.where(few, 50., fine)), crowded)
    assert r["verdict"] == HC.HIDDEN and r["hidden"] == 5 and r["hidden_highest_log_psi"] == 50.
    log = series(fine)
    log[6, 7] = 50.                                                 # reached in the second half and left again
    assert judge(log, calm)["verdict"] == HC.HIDDEN
    log = series(fine)
    log[0, 7] = 50.                                                 # only the start itself, before it relaxed
    assert judge(log, calm)["verdict"] == HC.CLEAR
    r = judge(series(np.where(np.arange(64) < 1, -np.inf, fine)), calm)
    assert r["verdict"] == HC.CLEAR and r["crowded_low"] == 1


def test_compiled_code_takes_the_walks_and_is_compared():
    c = cell()
    rng = np.random.default_rng(4)
    for well, verdict in ((0., HC.CLEAR), (30., HC.HIDDEN)):
        state = Pairs(c, well)
        lp = jax.jit(lambda x: state.apply({}, x).astype(complex))
        fast = lambda x: np.asarray(lp(jnp.asarray(x))).real
        x = rng.random((32, 8, c.n, 2)) @ c.A
        walk = HC._Walk(c, fast, print, host=True)
        walk.start(jax.random.PRNGKey(1), x[:, 0], 0.1)
        xs, ls = [], []
        for _ in range(8):
            walk.go(100)
            xs.append(np.asarray(walk.x)), ls.append(np.asarray(walk.la))
        ser = dict(compression_samples=np.stack(xs, 1), compression_logabs=np.stack(ls, 1)[..., None],
                   logabs=np.stack(ls, 1), logpsi=lp, n_burn=2000, thin=1, wall_s=1.)
        r = HC.after_score(c, ser, seed=2, fast=fast, **QUIET)
        assert r["verdict"] == verdict and r["kernel_max_diff"] == 0., r
        wrong = HC.after_score(c, ser, seed=2, fast=lambda x: fast(x) + 1e-2 * (fast(x) > -1e9), **QUIET)
        assert wrong["verdict"] == HC.NOT_RUN and "differs" in wrong["reason"]


def test_cost_follows_the_measurement():
    c = CT.make_cell(2, "square", 57, 57, 30.0)
    assert HC.moves_for(c, 60648) == 3050
    assert HC.moves_for(c, 318288) == HC.default_moves(c) == 5700
    assert HC.moves_for(c, 5000) == HC.MIN_MOVES


def test_gate_and_failure_of_the_check_itself():
    r = HC.unavailable("out of memory", **QUIET)
    g = HC.gate(r)
    assert g["pass"] is True and g["status"] == "warn" and g["verdict"] == HC.NOT_RUN


@pytest.mark.parametrize("bad", [dict(moves=100), dict(moves=2000.)])
def test_bad_requests(bad):
    with pytest.raises(ValueError):
        HC.check(instance(), Pairs(cell()), {}, **bad)


def test_option_is_refused_off_the_electron_gas(tmp_path):
    f = tmp_path / "i.json"
    f.write_text(json.dumps(dict(instance_id="x", model="Heisenberg", lattice="chain", boundary="P", n_sites=8,
                                 params=dict(J=1.0), rows=[])))
    with pytest.raises(SystemExit):
        op_verify.main(["heg-crowding", "--instance-file", str(f), "--state", "jax:s.py:build"])
    with pytest.raises(SystemExit):
        run_pair.main(["--instance-file", str(f), "--state", "jax:s.py:build", "--no-heg-crowding",
                       "--dir", str(tmp_path / "d")])
