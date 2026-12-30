# SPDX-License-Identifier: Apache-2.0
"""3D electron gas in the primitive fcc cell at the Gamma point, any N_up and N_dn (odd, or N_dn = 0):
Slater-Jastrow-backflow with a three-body force-squared factor.

  log|psi| = sum_{i<j} u_s(r_ij) + sum_shells [pc_m (|rho_G|^2 - N) + ps_m (|sigma_G|^2 - N)]
             + sum_i cap tanh(w_i / cap), w_i = sum_{cd} T_cd V_ic . V_id,  + log|det_up(y)| + log|det_dn(y)|
  y_i = r_i + sum_j eta_s(r_ij) d_ij,   V_ic = sum_j g_c(r_ij) d_ij

s is same or opposite spin. All radial functions are (x-1)^3 x^k with x = r/Lc and vanish for x >= 1;
Lc is the inscribed radius of the Wigner-Seitz cell, and d_ij is the nearest image.
u has the contact slopes 1/4 (same spin) and 1/2 (opposite). rho_G = sum_j e^{iG.r_j}, sigma_G is the same with the
spin sign. Each determinant holds the constant and cos, sin of the k vectors in m_up, m_dn (integer coordinates in
the reciprocal basis, one of each +-k pair). The four g_c per spin relation are (x-1)^3 x^k, k = 0..3. The Slater-Jastrow-backflow form follows
patunz/qmbl-heg2d state3d.py (Apache-2.0); this is an independent implementation. Prepared by an AI system.

Contract: build(instance) -> apply_fn(params, x), x float64 (batch, 3N) in bohr, up electrons first;
returns (sign, log|psi|). Needs JAX x64.
"""
import numpy as np
import jax
import jax.numpy as jnp


def _half(B, unit, mmax=4):
    """one of each +-G pair near the origin with |G|^2 in units of `unit`, rounded so that shells are exact"""
    r = range(-mmax, mmax + 1)
    m = np.array([(a, b, c) for a in r for b in r for c in r if (a, b, c) > (0, 0, 0)])
    G = m @ B
    return G, np.round((G ** 2).sum(1) / unit, 9)


def build(instance):
    if instance["model"] != "HEG3D" or instance["lattice"] != "fcc":
        raise ValueError("written for HEG3D on the fcc cell")
    p = instance["params"]
    if p.get("twist", "Gamma") != "Gamma":
        raise ValueError("Gamma twist only")
    nu, nd, rs = int(p["N_up"]), int(p["N_dn"]), float(p["rs"])
    n = nu + nd
    omega = n * 4.0 * np.pi / 3.0 * rs ** 3
    ac = (4.0 * omega) ** (1.0 / 3.0)                   # side of the conventional cube
    h = ac / 2.0
    A = h * np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])
    B = 2.0 * np.pi * np.linalg.inv(A).T
    lc = ac / 8.0 ** 0.5
    vec, e = _half(B, (2.0 * np.pi) ** 2 / omega ** (2.0 / 3.0))
    levels = np.unique(e)
    up = np.arange(n) < nu
    same = up[:, None] == up[None, :]
    pick = jnp.asarray(same.astype(float))
    spin = jnp.asarray(np.where(up, 1.0, -1.0))
    far = jnp.asarray(np.eye(n) * 4.0 * ac * ac)

    def nearest(d):                                     # reduce to the cube, then to the rhombic dodecahedron
        d = d - ac * jnp.round(d / ac)
        a = jnp.abs(d)
        low = jnp.min(a, -1, keepdims=True)
        move = (jnp.sum(a, -1, keepdims=True) - low > h) & (a > low)
        return d - jnp.where(move, h * jnp.sign(d), 0.0)

    def poly(x, c):                                     # (x-1)^3 sum_k c_k x^k
        v = jnp.zeros_like(x) + c[-1]
        for k in range(c.shape[0] - 2, -1, -1):
            v = v * x + c[k]
        return (x - 1.0) ** 3 * v

    def single(params, xi):
        ns = params["pc"].shape[0]
        keep = np.isin(e, levels[:ns])
        G = jnp.asarray(vec[keep])
        shell = np.searchsorted(levels, e[keep])
        r = xi.reshape(n, 3)
        d = r[:, None, :] - r[None, :, :]
        d = nearest(d)
        x = jnp.sqrt(jnp.sum(d * d, -1) + far) / lc
        inside = x < 1.0
        x = jnp.where(inside, x, 1.0)                   # (x-1)^3 = 0 there
        u = jnp.where(same, poly(x, params["u_same"]), poly(x, params["u_opp"]))
        la = 0.5 * jnp.sum(u)
        ph = r @ G.T
        c, s = jnp.cos(ph), jnp.sin(ph)
        rho = jnp.sum(c, 0) ** 2 + jnp.sum(s, 0) ** 2 - n
        sig = (spin @ c) ** 2 + (spin @ s) ** 2 - n
        la = la + jnp.sum(params["pc"][shell] * rho + params["ps"][shell] * sig)
        base = (x - 1.0) ** 3
        V = []
        for mask in (pick, 1.0 - pick):
            f = base * mask
            for k in range(4):
                V.append(jnp.einsum("ij,ija->ia", f, d))
                f = f * x
        V = jnp.stack(V)                                # (8, n, 3)
        w = jnp.einsum("cia,cd,dia->i", V, params["T"], V)
        cap = params["cap"]                             # keeps crowded configurations from gaining weight
        la = la + cap * jnp.sum(jnp.tanh(w / cap))
        eta = jnp.where(same, poly(x, params["eta_same"]), poly(x, params["eta_opp"]))
        y = r + jnp.einsum("ij,ija->ia", eta, d)
        sign = 1.0
        for ys, mk in ((y[:nu], params["m_up"]), (y[nu:], params["m_dn"])):
            if ys.shape[0] == 0:
                continue
            a = ys @ (mk @ jnp.asarray(B)).T
            M = jnp.concatenate([jnp.ones((ys.shape[0], 1)), jnp.cos(a), jnp.sin(a)], axis=1)
            sg, l = jnp.linalg.slogdet(M)
            sign, la = sign * sg, la + l
        return sign, la

    return lambda params, x: jax.vmap(lambda xi: single(params, xi))(x)
