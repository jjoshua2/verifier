"""Independent detailed-balance, numerical and protocol tests of the optional spin burn."""
from copy import deepcopy
from itertools import combinations
from types import SimpleNamespace
import json
import numpy as np
import pytest

from qrec_verify import guided as G, instance as I, research as R
from research_cards import card


def sector():
    x = -np.ones((70, 8), np.int8)
    for row, up in zip(x, combinations(range(8), 4)):
        row[list(up)] = 1
    f = np.random.default_rng(2049).normal(size=(8, 8))
    edges = np.array([(i, (i+1) % 8) for i in range(8)] + [(0, 2), (2, 5)])
    return x, f + f.T, edges


def determ(f, x):
    return np.array([np.linalg.slogdet(f[np.ix_(r == 1, r == -1)])[1] for r in x])


@pytest.fixture(scope="module")
def engine():
    return G.load_engine()


@pytest.mark.parametrize("beta", [0.03, 0.42, 1.])
def test_all_states(beta, engine):
    x, f, edges = sector()
    idx = {k.tobytes(): i for i,k in enumerate(x)}
    guide = 2*beta*determ(f, x)
    target = beta * (0.4*x[:, 0]*x[:, 2] + 0.6*x[:, 1]*x[:, 6] - 0.23*x[:, 5])
    base = np.zeros((70, 70))
    for i, row in enumerate(x):
        for a,b in edges:
            if row[a] != row[b]:
                y = row.copy()
                y[[a,b]] = y[[b,a]]
                base[i,idx[y.tobytes()]] += 1
    base /= base.sum(axis=1, keepdims=True)

    def mh(q, lp):
        m = np.minimum(q, q.T * np.exp(lp[None, :] - lp[:, None]))
        m += np.diag(1 - m.sum(axis=1))
        return m

    path = np.linalg.matrix_power(mh(base, guide), 8)
    compound = mh(path, target)
    # The shortcut must agree with the full Hastings ratio on every pair.
    correction = target - guide
    short = path * np.minimum(1, np.exp(correction[None, :] - correction[:, None]))
    short += np.diag(1 - short.sum(axis=1))
    np.testing.assert_allclose(compound, short, atol=1e-13, rtol=1e-13)
    pi = np.exp(target)
    np.testing.assert_allclose(pi @ compound @ mh(base, target), pi, atol=1e-13, rtol=1e-13)
    assert np.max(abs(pi @ path - pi)) > .005

    # Check C++ endpoints, LU and direct proposal correction on every start.
    rng = np.random.default_rng(14)
    b = np.full(70, beta)
    seeds = rng.bit_generator.random_raw(len(x))
    y, z = G.propose(engine, edges, f, x, b, seeds)
    yr, zr = G.propose(engine, edges, f, x, b, seeds, 1)
    np.testing.assert_array_equal(y, yr)
    np.testing.assert_allclose(z[:, :2], zr[:, :2], atol=1e-12)
    np.testing.assert_allclose(z[:, 0], determ(f, y) - determ(f, x), atol=1e-11)
    y, z = G.propose(engine, edges, f, x, b, seeds, -1)
    for i,row in enumerate(y):
        j = idx[row.tobytes()]
        assert base[i,j] > 0
        assert np.isclose(z[i,0], np.log(base[j,i] / base[i,j]))


def test_live_transitions(engine, tmp_path, monkeypatch):
    # Launch one actual corrected sweep on an equilibrium ensemble. A bare
    # guide produces a very different distribution on this test.
    x, f, edges = sector()
    np.savez(tmp_path/"g.npz", f=f)
    rng = np.random.default_rng(493)
    def target(y):
        return 0.7*y[:, 0]*y[:, 1] + 0.5*y[:, 2]*y[:, 4] + 0.9*y[:, 0]*y[:, 5]
    p = np.exp(2*target(x))
    p /= p.sum()
    count = 32768
    sampler = SimpleNamespace(n_chains=count, reset_chains=False, machine_pow=2, sweep_size=8,
        hilbert=SimpleNamespace(constrained=True), rule=SimpleNamespace(clusters=edges, probabilities=None))
    vs = SimpleNamespace(sampler=sampler, sampler_state=SimpleNamespace(σ=x[rng.choice(70,count,p=p)]),
                         log_value=target)
    monkeypatch.setattr(G, "load_engine", lambda: engine)
    burn = G.GuidedBurn(vs, tmp_path/"g.npz", 971)
    burn.step()
    empirical = np.bincount(np.packbits(burn.x > 0,axis=1).ravel(), minlength=256)/count
    assert abs(empirical[np.packbits(x > 0,axis=1).ravel()] - p).sum() < .055
    vs.log_value = lambda y: np.full(len(y), np.nan)
    with pytest.raises(ValueError, match="invalid full-state"):
        burn.step()


@pytest.mark.parametrize("size", [16, 64, 96, 108, 196])
def test_fast_dense_paths(engine, size):
    rng = np.random.default_rng(size+1234)
    a = rng.normal(size=(size, size))
    f = a + a.T
    x = np.where(rng.random((128, size)).argsort(axis=1) < size//2, 1, -1)
    edges = np.array([(i, (i+1) % size) for i in range(size)])
    b = rng.random(len(x)) * .99 + .01
    seeds = rng.bit_generator.random_raw(len(x))
    y,z = G.propose(engine, edges, f, x, b, seeds)
    ref,w = G.propose(engine, edges, f, x, b, seeds, 1)
    np.testing.assert_array_equal(y, ref)
    np.testing.assert_array_equal(z[:, :2], w[:, :2])
    if size == 108:
        # Misaligned writes at stride 108 instead of 112 trigger a dense
        # fallback, which can hide the problem from the endpoint check.
        assert z[:, 4].sum() < len(x)//10
        assert z[:, 5].max() < 1.e-5
    # The LU-only reference never reads an inverse. Every accepted move
    # refreshes the canonical log determinant, without any accumulated drift.
    np.testing.assert_array_equal(w[:, 3], w[:, 1])
    assert not w[:, [2, 4, 5]].any()
    np.testing.assert_allclose(z[:, 0], determ(f, y) - determ(f, x), atol=1e-9)
    with pytest.raises(ValueError):
        G.propose(engine, edges, f, np.ones_like(x), b, seeds)
    with pytest.raises(ValueError):
        G.propose(engine, edges, f*0, x, b, seeds)
    with pytest.raises(ValueError):
        G.propose(engine, edges, f*0, x, b, seeds, 1)
    with pytest.raises(ValueError):
        G.propose(engine, np.vstack((edges,edges[1])), f, x, b, seeds)


def test_beta_swaps():
    rng = np.random.default_rng(119)
    beta = np.tile([1., .2], (20000,1))
    lp = np.tile([2., 0.], (len(beta), 1))
    count = G.exchange_temperatures(beta, lp, rng)
    assert count == np.sum(beta[:, 0] == .2)
    assert abs(count/len(beta) - np.exp(-1.6)) < .012
    assert np.all(np.sort(beta,axis=1) == [.2, 1.])


@pytest.mark.parametrize("variant", ["first", "second"])
@pytest.mark.parametrize("instance", ["J1J2/square_16_P_0.5", "Heisenberg/pyrochlore-3x3x3_108_P"])
def test_audit_guide(variant, instance):
    inst = I.load(instance)
    n = inst["n_sites"]
    c = card(inst, dict(seed=76, energy_per_site=-.2, sigma_per_site=.001, qualified=True,
                        state_hash="h", status="pass", variant=variant))
    c["research"]["spin_guide_sha256"] = "a"*64
    assert R.audit_card(inst, c, "test")
    c["n_burn"] += G.EXTRA
    r = 16 if variant=="first" else 1
    k = 4096*c["n_chains"]*r
    c["guided_burn"] = dict(guide_sha256="a"*64,sites=n,replicas=r,sweeps=4096,
        direct_attempts=k,inner_attempts=n*k,reference_paths=4096,ordinary_extra=G.EXTRA,
        min_moves=14,min_physical_changes=10,physical_changed=20000,physical_accepted=25000,
        replays=2,max_drift=1.e-5,
        swaps=k//2 if r>1 else 0,swapped=60 if r>1 else 0,inner_accepted=k,
        outer_accepted=25000,direct_accepted=100000,max_final_error=3e-10,repeat_max=0.)
    assert R.audit_card(inst,c,"test") == []
    for key,v in [("sweeps",4080),("swaps",1),("min_physical_changes",0),("ordinary_extra",0),
                  ("max_final_error",1e-6),("repeat_max",float("nan")),("reference_paths",4095),
                  ("inner_attempts",n*k-1),("sites",n+2),("replays",0),("replays",k+1),("replays",False),
                  ("max_drift",float("inf")),("physical_changed",10),("inner_accepted",100),
                  ("min_moves",9012),("outer_accepted",24999),("physical_accepted",25001),("guide_sha256","b"*64),("direct_attempts",k-1)]:
        altered = deepcopy(c)
        altered["guided_burn"][key]=v
        assert R.audit_card(inst,altered,"test"),key


def test_wrong_mode(tmp_path):
    import run_pair
    inst=tmp_path/"instance.json"
    inputs=["--instance-file",str(inst),"--state","jax:invalid.py:build",
            "--dir",str(tmp_path/"out"),"--spin-guide","invalid.npz"]
    for name, upstream in [("J1J2",True),("Hubbard",False),("TFIsing",False)]:
        inst.write_text(json.dumps(dict(model=name)))
        with pytest.raises(SystemExit,match="2"):
            run_pair.main(inputs,upstream=upstream)


def test_forecast_does_not_extrapolate_guide_to_production(tmp_path):
    from qrec_verify.spin_watch import SpinWatch
    watch = SpinWatch(tmp_path / "check.json", {})
    watch.begin(SimpleNamespace(sampler=SimpleNamespace(n_chains=64), sampler_state=None),
                41,4096+G.EXTRA,3600,65536,lambda _: None)
    watch.data["guided_burn"] = dict(sweeps=4, ordinary_extra=0)
    watch.burn(4, 4, 4., 24.)
    cold = watch.data["burn"][-1]
    assert cold["cold_guide_finish_s"] == 24. + (4096 - 4)
    assert not cold["infeasible"] and not watch.durations
    watch.data["guided_burn"]["sweeps"] = 68
    watch.burn(68,64,32.,56.)
    warm = watch.data["burn"][-1]
    assert "sampling_finish_s" not in warm
    assert warm["guide_finish_s"] == 56 + (4096-68)/2
    watch.data["guided_burn"].update(sweeps=4096, ordinary_extra=G.EXTRA)
    watch.burn(4096+G.EXTRA, G.EXTRA, 70., 2300.)
    done = watch.data["burn"][-1]
    assert "sampling_finish_s" not in done
    assert done["phase"]=="ordinary" and done["burn_finish_s"]==2300.


def test_extra_sweeps_do_not_rescue_reduced_guide():
    inst = I.load("J1J2/square_16_P_0.5")
    c = card(inst, dict(seed=76, energy_per_site=-.2, sigma_per_site=.001,
                        qualified=True, state_hash="h", status="pass"))
    c["guided_burn"] = dict(sweeps=4096-G.EXTRA, ordinary_extra=G.EXTRA)
    c["research"]["spin_guide_sha256"]="a"*64
    R.stamp(inst, c, c["research"])
    assert not c["full_budget"] and c["evidence"]=="screen"


def test_square196_last_column_and_reused_scratch(engine):
    # The last up and down slots occupy the final live lanes of the
    # padded 98 x 104 and 196 x 200 arrays. Exchange those sites at every
    # step and repeat a path after a different state reused the workspace.
    rng = np.random.default_rng(218193)
    n = 196
    a = rng.normal(size=(n, n))
    f = a + a.T
    edges = np.array([[194, 195]])
    spins = np.tile([-1, 1], (8, n//2))
    for row in spins:
        rng.shuffle(row[:-2])
    x = np.vstack([spins, spins[::-1]])
    beta = np.tile([.01, .25, .5, 1.], 2)
    seeds = rng.bit_generator.random_raw(8)
    args = (engine, edges, f, x, np.r_[beta, beta[::-1]], np.r_[seeds, seeds[::-1]])
    actual, meta = G.propose(*args)
    dense, ref = G.propose(*args, 1)
    np.testing.assert_array_equal(actual, actual[::-1])
    np.testing.assert_array_equal(meta, meta[::-1])
    np.testing.assert_array_equal(actual, dense)
    np.testing.assert_array_equal(meta[:, :2], ref[:, :2])
    np.testing.assert_allclose(meta[:, 0], determ(f, actual)-determ(f, x), atol=1e-10)
    assert np.min(meta[:, 1]) > 0


def test_square196_accepts_entire_path_then_reuses_history(engine):
    # Every pair has opposite spins. Both members have identical couplings
    # to other pairs and to their partner, so an exchange only permutes
    # the determinant rows and columns. All 196 moves must be accepted.
    rng = np.random.default_rng(9326091)
    a = rng.normal(scale=.01, size=(98, 98))
    f = np.repeat(np.repeat(a + a.T + np.eye(98), 2, axis=0), 2, axis=1)
    np.fill_diagonal(f, 0.)
    edges = np.arange(196).reshape(-1, 2)
    pairs = rng.choice([-1, 1], size=(3, 98))
    x = np.stack([pairs, -pairs], axis=-1).reshape(3, 196)
    seeds = rng.bit_generator.random_raw(3)
    args = (engine, edges, f, np.vstack([x, x[::-1]]), np.ones(6), np.r_[seeds, seeds[::-1]])
    y, stats = G.propose(*args)
    dense, ref = G.propose(*args, 1)
    np.testing.assert_array_equal(y, dense)
    np.testing.assert_array_equal(y, y[::-1])
    np.testing.assert_array_equal(stats, stats[::-1])
    np.testing.assert_array_equal(stats[:, :2], ref[:, :2])
    assert np.all(stats[:, 1] == 196)
    assert not stats[:, 3:5].any()  # no rebuild or replay to mask a bad update


def test_proposals_at_nodes_are_rejected(engine, tmp_path, monkeypatch):
    x, f, edges = sector()
    np.savez(tmp_path/"g.npz", f=f)
    x = x[x[:, 0] == 1]
    sampler = SimpleNamespace(n_chains=len(x), reset_chains=False, machine_pow=2, sweep_size=8,
        hilbert=SimpleNamespace(constrained=True), rule=SimpleNamespace(clusters=edges, probabilities=None))
    vs = SimpleNamespace(sampler=sampler, sampler_state=SimpleNamespace(σ=x),
                         log_value=lambda y: np.where(y[:, 0] == 1, 0., -np.inf))
    monkeypatch.setattr(G, "load_engine", lambda: engine)
    burn = G.GuidedBurn(vs, tmp_path/"g.npz", 971)
    for _ in range(5):
        burn.step()
        assert np.all(burn.x[:, 0] == 1)
    assert np.any(burn.x != x)
    for invalid in (np.nan, np.inf, complex(-np.inf, np.nan)):
        vs.log_value = lambda y: np.full(len(y), invalid)
        with pytest.raises(ValueError, match="invalid full-state"):
            burn.target(x, proposal=True)
    vs.log_value = lambda y: np.full(len(y), -np.inf)
    with pytest.raises(ValueError, match="invalid full-state"):
        burn.target(x)
