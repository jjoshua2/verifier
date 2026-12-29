"""Compare both production kernels with full summation for a signed quadratic spin state."""
import json
from pathlib import Path
import sys
import tempfile

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import hamiltonians as H, score as S, stats

jax.config.update("jax_enable_x64", True)


class Table(nn.Module):
    @nn.compact
    def __call__(self, x):
        index = (x > 0).astype(jnp.int32) @ (1 << jnp.arange(16, dtype=jnp.int32))
        return self.variables["params"]["logs"][index]


def run(path, offset):
    _, system = S.small_system("j1j2:4x4:0.6")
    x = np.asarray(system.hilbert.all_states())
    op = system.hamiltonian.to_sparse() / 4  # S.S
    rng = np.random.default_rng(634)
    a = rng.normal(0, .15, (16, 16))
    f = a + a.T
    for i, j, _ in H.square_bonds(4, 4)[0]:
        f[i, j] += 1.
        f[j, i] += 1.
    np.savez(path, f=f)
    up = np.where(x == 1)[1].reshape(len(x), 8)
    down = np.where(x == -1)[1].reshape(len(x), 8)
    det = np.linalg.det(f[up[:, :, None], down[:, None, :]]) * (-1.) ** up.sum(axis=1)
    psi = det - .12 * (op @ det) + .005 * (op @ (op @ det))
    assert np.all(psi != 0)
    exact = float(psi @ (op @ psi) / (psi @ psi)) / 16
    lut = np.full(1 << 16, np.nan, complex)
    lut[(x > 0) @ (1 << np.arange(16))] = np.log(psi.astype(complex))
    var = {"params": {"logs": jnp.asarray(lut)}}
    np.testing.assert_allclose(S.exact_energy_fullsum(system, Table(), var) / 64, exact, atol=1e-12)
    out = dict(sector_size=len(x), exact_per_site=exact, sign_changes=int(np.sum(psi * det < 0)))
    for name, seed in (("ordinary", 761491 + offset), ("hybrid", 184229 + offset)):
        ser = S.collect_adaptive(system, Table(), var, S.spin_sampler(system, n_chains=64),
                                 seed=seed, n_burn=64, block=16, min_samples=16384, max_seconds=1800,
                                 chunk_size=512, sigma_target_total=None, spin_guide=path,
                                 spin_hybrid=name == "hybrid", stop_invalid=True, log=lambda *_: None)
        assert ser["stop"] == "target" and ser["repeat_check"]["pass"]
        assert all(row["pass"] for row in ser["kernel_checks"])
        e = ser["e_loc"].real / 64
        sigma = stats.sigma_estimates(e)["sigma"]
        out[name] = dict(seed=seed, draws=e.size, mean=e.mean(), sigma=sigma,
                         error_in_se=(e.mean() - exact) / sigma,
                         energy_ess=stats.ess(e), energy_rhat=stats.rhat(e),
                         logabs_rhat=stats.rhat(ser["logabs"]), mobility=ser["acc"].mean())
        if name == "hybrid":
            out[name]["production"] = ser["guided_production"]
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        results = []
        for i in range(4):
            results.append(run(Path(tmp) / "guide.npz", i))
            print("completed seed pair", i + 1, file=sys.stderr, flush=True)
        assert len({r[k]["seed"] for r in results for k in ("ordinary", "hybrid")}) == 8
        print(json.dumps(results, indent=2, allow_nan=False))
        for pair in results:
            for name in ("ordinary", "hybrid"):
                assert abs(pair[name]["error_in_se"]) < 5
