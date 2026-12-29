"""Slater-Jastrow state of a 2D quantum dot (Pade-Jastrow factor, two parameters), an example for `--state jax:`."""
import math

import jax.numpy as jnp


def build(inst):
    p, n = inst["params"], inst["n_sites"]
    n_up, omega = p["N_up"], p["omega"]
    shells = [(s - k, k) for s in range(n) for k in range(s + 1)]

    def apply_fn(params, x):
        r = x.reshape(-1, n, 2)
        w = params["alpha"] * omega
        out, sign = -0.5 * w * jnp.sum(r * r, axis=(1, 2)), 1.0
        for lo, m in ((0, n_up), (n_up, n - n_up)):
            if m == 0:
                continue
            q = jnp.sqrt(w) * r[:, lo:lo + m]
            f = [jnp.ones_like(q), math.sqrt(2) * q]
            for k in range(1, max(max(o) for o in shells[:m])):
                f.append(math.sqrt(2 / (k + 1)) * q * f[k] - math.sqrt(k / (k + 1)) * f[k - 1])
            s, la = jnp.linalg.slogdet(jnp.stack([f[a][..., 0] * f[b][..., 1] for a, b in shells[:m]], -1))
            sign, out = sign * s, out + la
        i, j = jnp.triu_indices(n, 1)
        d = jnp.linalg.norm(r[:, i] - r[:, j], axis=-1)
        cusp = jnp.where((i < n_up) == (j < n_up), 1 / 3, 1.0)
        return sign, out + jnp.sum(cusp * d / (1 + params["beta"] * d), axis=-1)
    return apply_fn
