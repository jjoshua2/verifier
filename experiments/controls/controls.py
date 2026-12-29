"""Offline diagnostics only. Never supplies a score, gate, budget or stop decision."""
import numpy as np


def dot_fields(x, grad, n_up, omega):
    """div F + 2 F.grad log|psi| in two dimensions. Inputs have shape [batch,n,2]."""
    import jax.numpy as jnp

    n = x.shape[1]
    dot = lambda a, b: jnp.sum(a*b, axis=-1)
    r2 = omega*dot(x, x)
    xg = dot(x, grad)
    fields = [2*n + 2*xg.sum(1), 2 + 2*dot(x.mean(1), grad.sum(1))]
    for t in (.05, .25, 1., 4.):
        fields.append((2*jnp.exp(-t*r2)*(1-t*r2+xg)).sum(1))
    i, j = jnp.triu_indices(n, 1)
    diff = x[:, i] - x[:, j]
    pair = dot(diff, grad[:, i]-grad[:, j])
    r = jnp.sqrt(omega*dot(diff, diff))
    same = (i < n_up) == (j < n_up)
    for t in (.05, .25, 1., 4.):
        f = 1/(1+t*r)
        # F_i = f (x_i - x_j), F_j = -F_i, r df/dr = f^2 - f.
        h = 2*f*(1+f+pair)
        fields.extend([(h*same).sum(1), (h*~same).sum(1)])
    return jnp.stack(fields, axis=1)


def fit(energy, features, ridge=1.e-5):
    """Fit once using an independent pilot. Center only while fitting the slopes."""
    y, c = np.asarray(energy), np.asarray(features)
    if y.ndim != 1 or c.ndim != 2 or len(c) != len(y) or len(y) < 2 or ridge <= 0:
        raise ValueError("expected aligned pilot and positive penalty")
    if not np.isfinite(y).all() or not np.isfinite(c).all():
        raise ValueError("invalid pilot")
    scale = np.maximum(c.std(0), 1.e-10)
    u = (c-c.mean(0))/scale
    return np.linalg.solve(u.T@u + len(y)*ridge*np.eye(u.shape[1]), u.T@(y.mean()-y))/scale


def compare(raw, delta):
    """Paired estimates on *independent chains*, never treat steps as independent."""
    if raw.ndim != 2 or raw.shape != delta.shape or len(raw) < 2 or raw.shape[1] < 1:
        raise ValueError("need aligned [chains, steps]")
    if not np.isfinite(raw).all() or not np.isfinite(delta).all():
        raise ValueError("invalid samples")

    def se(values):
        return float(values.mean(1).std(ddof=1)/np.sqrt(len(values)))

    new = raw + delta
    before, after, shift = (se(v) for v in (raw, new, delta))
    if min(before, after, shift) <= 0:
        raise ValueError("degenerate comparison")
    return dict(raw=float(raw.mean()), adjusted=float(new.mean()), raw_se=before, adjusted_se=after,
                shift=float(delta.mean()), shift_se=shift, shift_z=float(delta.mean()/shift),
                variance_factor=(before/after)**2,
                max_abs_centered_raw=float(abs(raw-raw.mean()).max()),
                max_abs_centered_adjusted=float(abs(new-new.mean()).max()))
