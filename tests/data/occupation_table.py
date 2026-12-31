"""log psi from a table of configurations: integer keys, sorted, and amplitudes. Every other configuration has psi = 0."""
import jax.numpy as jnp
import numpy as np


def load_params(path):
    return dict(np.load(path))


def build():
    def log_psi(p, x):
        x = x.astype(jnp.int64)
        inside = jnp.all(x < p["width"], axis=-1)
        k = x @ p["scale"]
        at = jnp.minimum(jnp.searchsorted(p["keys"], k), len(p["keys"]) - 1)
        psi = jnp.where(inside & (p["keys"][at] == k), p["psi"][at], 0.0)
        return jnp.log(jnp.abs(psi)) + 1j * jnp.pi * (psi < 0)
    return log_psi
