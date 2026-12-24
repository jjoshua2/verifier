"""Optional offline stress test for verifier issue #5 / open-problems #158.

Arguments: pinned state.py and params.npz of
https://github.com/jjoshua2/open-problems/tree/8b0477246a36728f6fc5ab1d862693f05bf64554/research/heg2d-ladder/claude-refits/refit-114b50
No network calls. Not an official score and not a full burn-in. Fixture consists
of 13 low-weight physical coordinates from the pinned state's droplet test.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from qrec_verify import continuum as CT
from qrec_verify.molecule import _displacement

jax.config.update("jax_enable_x64", True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state", type=Path)
    ap.add_argument("params", type=Path)
    ap.add_argument("--baseline-steps", type=int, default=0, help="50 or 100 for comparison; slow")
    args = ap.parse_args()
    if args.baseline_steps not in (0, 50, 100):
        ap.error("--baseline-steps must be 0, 50, or 100")
    expected = "c9b1cfeefedb6612c14ccc4b1c8b8ce021c762eed7faac7e59937c538156c0ad"
    assert hashlib.sha256(args.params.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("pinned_state", args.state)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = dict(np.load(args.params, allow_pickle=False))
    n, dim = 114, 2
    cell = CT.make_cell(dim, "square", 57, 57, 50.0)
    A, Ainv = jnp.asarray(cell.A), jnp.asarray(np.linalg.inv(cell.A))
    L = float(cell.A[0, 0])
    f = jax.jit(mod.build({"model": "HEG2D", "lattice": "square",
                           "params": {"N_up": 57, "N_dn": 57, "rs": 50, "twist": "Gamma"}}))
    logabs = lambda x: f(p, x)[1]
    fixture = Path(__file__).with_name("data") / "heg114_cluster_starts.npy"
    x0 = jnp.asarray(np.load(fixture, allow_pickle=False) % L)
    la0 = logabs(x0)
    assert np.isfinite(np.asarray(la0)).all()

    def crowded(xx):
        r = np.asarray(xx).reshape(-1, n, dim)
        d = r[:, :, None] - r[:, None, :]
        d -= L * np.round(d / L)
        return int(((np.linalg.norm(d, axis=-1) < 25).sum(-1).max(-1) >= 4).sum())

    for moves in ("all", "one") if args.baseline_steps else ():
        @jax.jit
        def move(key, x, la, step):
            k1, k2 = jax.random.split(key)
            y = CT._wrap_positions(x + step * _displacement(k1, x.shape, n, dim, moves),
                                   A, Ainv, n, dim)
            lb = logabs(y)
            a = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lb - la)
            return jnp.where(a[:, None], y, x), jnp.where(a, lb, la), a

        x, la = x0, la0
        key = jax.random.PRNGKey(932)
        step = (0.3 if moves == "all" else 1.0) * L / np.sqrt(n)
        for block in range(args.baseline_steps // 50):
            hit = []
            for _ in range(50):
                key, k = jax.random.split(key)
                x, la, acc = move(k, x, la, step)
                hit.append(acc)
            rate = float(jnp.mean(jnp.stack(hit)))
            step *= np.exp(rate - 0.5)
            print(moves, (block + 1) * 50, "accept", rate, "crowded", crowded(x), flush=True)

    refresh = jax.jit(lambda k, x, la: CT._uniform_refresh(k, x, la, A, n, dim, logabs))
    xx, ll, acc = refresh(jax.random.PRNGKey(63), x0, la0)
    print("uniform redraw accepted", int(acc.sum()), "of", len(acc),
          "remaining crowded immediately after draw", crowded(xx),
          "finite", int(jnp.isfinite(ll).sum()), flush=True)


if __name__ == "__main__":
    main()
