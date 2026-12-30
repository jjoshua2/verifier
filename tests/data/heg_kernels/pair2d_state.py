# Apache-2.0. Prepared by an AI system, not checked by a person.
"""Iterated backflow with three-electron features, two-dimensional electron gas, square cell, no twist.

psi = exp(U) det_up[phi_k(X)] det_dn[phi_k(X)],  X = x + xi^0(x) + xi^1(x + xi^0) + ...
Each stage builds, from the current coordinates, scalar, vector and quadrupole sums over the other electrons with
learned radial weights (even in r, zero beyond half the cell). A small tanh layer of their rotation invariants gives a
bounded amplitude per electron and scales the vector sums into the displacement, whose length is capped smoothly. Pair Jastrow, plane-wave Jastrow and
plane-wave backflow are added at the first stage. The contact slopes (1 for unlike, 1/3 for like spins, per bohr) sit in
one fixed pair term on the bare coordinates; every other function is even in r, so they are exact.
Lengths are in units of rs. build(instance) -> f(params, x) -> (sign, log|psi|)."""

import functools

import numpy as np, jax, jax.numpy as jnp

jax.config.update('jax_enable_x64', True)
H_KNOT, W_KNOT = 0.7, 0.6
PAIR_CORE = 0.5  # rs
X_CAP = 0.9  # rs: one stage moves no electron further than this; ordinary moves are 0.1 to 0.6


def _grid(w=9):
    m = np.stack(np.meshgrid(np.arange(-w, w + 1), np.arange(-w, w + 1), indexing='ij'), -1).reshape(-1, 2)
    return m, (m**2).sum(1)


def _half(g):
    return g[0] > 0 or (g[0] == 0 and g[1] > 0)


def _shells(L, ns):
    m, m2 = _grid()
    v = sorted(set(m2.tolist()) - {0})[:ns]
    out = [(g, s) for s, w in enumerate(v) for g in m[m2 == w] if _half(g)]
    return 2 * np.pi / L * np.array([g for g, _ in out], float).reshape(-1, 2), np.array([s for _, s in out], int)


def _occupied(ns, L):
    m, m2 = _grid()
    o = np.argsort(m2, kind='stable')
    m, m2 = m[o][:ns], m2[o]
    assert m2[ns] > m2[ns - 1], 'closed shells only'
    return 2 * np.pi / L * np.array([g for g in m if _half(g)], float)


@functools.lru_cache
def lift_table(nu, nd, count):
    """Pairs of electrons with opposite spins lifted from occupied waves k, l to empty waves K, L = k + l - K, in classes by lift energy
    D = K^2 + L^2 - k^2 - l^2, transfer (K - k)^2 and the shells k^2, K^2, l^2, L^2 (integers: units of 2 pi / L); for equal numbers of both spins
    the two electrons are interchangeable. The first `count` classes in this order, one member of each pair related by inversion:
    lab: classes; K: the empty waves of both spins; a, k and b, l: positions of K, k and L, l among them and among the occupied waves; c: class."""
    m, _ = _grid(12)
    m = m[np.argsort((m**2).sum(1), kind='stable')]
    m2 = (m**2).sum(1)
    sq = lambda v: (v**2).sum(-1)

    def occupied(n):  # in the order of 1, cos, sin
        h = np.array([g for g in m[:n] if _half(g)])
        return np.concatenate([m[:1], h, -h])

    k, l, top = occupied(nu), occupied(nd), (m2[nu - 1], m2[nd - 1])
    K = np.array([g for g in m[(m2 > top[0]) & (m2 <= top[0] + 40)] if _half(g)])
    L = k[:, None, None] + l[None, :, None] - K[None, None]
    e = sq(K) + sq(L) - sq(k)[:, None, None] - sq(l)[None, :, None]
    i, j, a = np.nonzero((sq(L) > top[1]) & (e <= 40))
    L = L[i, j, a]
    p, q = np.stack([sq(k[i]), sq(K[a])], 1), np.stack([sq(l[j]), sq(L)], 1)
    if nu == nd:
        swap = (q[:, 0] < p[:, 0]) | ((q[:, 0] == p[:, 0]) & (q[:, 1] < p[:, 1]))
        p, q = np.where(swap[:, None], q, p), np.where(swap[:, None], p, q)
    lab, c = np.unique(np.concatenate([e[i, j, a][:, None], sq(K[a] - k[i])[:, None], p, q], 1), axis=0, return_inverse=True)
    assert len(lab) >= count
    use = c.ravel() < count
    i, j, a, L, c = i[use], j[use], a[use], L[use], c.ravel()[use]
    Ku, a = np.unique(K[a], axis=0, return_inverse=True)
    Kd, b = np.unique(L, axis=0, return_inverse=True)
    return dict(lab=lab[:count], K=(Ku.astype(float), Kd.astype(float)), a=a.ravel(), k=i, b=b.ravel(), l=j, c=c)


LAW_B, LAW_S, LAW_TOP = (0.3, 0.6, 1.2), (0.0, 0.25, 1.0, 4.0), 8.0  # units of rs


@functools.lru_cache
def law_table(nu, nd):
    """All lifts of one electron by at most LAW_TOP from occupied waves k to empty waves K, for the law of the lifts: K, one of each pair of waves
    related by inversion; a, k: positions of K and k; q: position of K - k or k - K among the transfers Q (one of each pair too), s: +1 or -1; d: K^2 - k^2.
    One such table for each spin, and the transfers Q common to both (integers: units of 2 pi / L)."""
    m, _ = _grid(14)
    m = m[np.argsort((m**2).sum(1), kind='stable')]
    top = int(LAW_TOP * (nu + nd) / (4 * np.pi))  # (2 pi / L)^2 = 4 pi / n
    out, Q = [], []
    for n in (nu, nd):
        h = np.array([g for g in m[:n] if _half(g)])
        k = np.concatenate([m[:1], h, -h])  # in the order of 1, cos, sin
        K = np.array([g for g in m[n:] if _half(g)])
        d = (K**2).sum(1)[:, None] - (k**2).sum(1)
        a, i = np.nonzero(d <= top)
        q = K[a] - k[i]
        s = np.where((q[:, 0] > 0) | ((q[:, 0] == 0) & (q[:, 1] > 0)), 1, -1)
        use, b = np.unique(a, return_inverse=True)
        out.append(dict(K=K[use], a=b.ravel(), k=i, s=s, d=d[a, i]))
        Q.append(q * s[:, None])
    q, j = np.unique(np.concatenate(Q), axis=0, return_inverse=True)
    for t, i in zip(out, np.split(j.ravel(), [len(Q[0])])):
        t['q'] = i
    return out, q


def lifted(y, k, K, L):
    """the determinant of the electrons y with an occupied wave (columns: 0, +k, -k) replaced by an empty wave K, over the determinant"""
    ph = y @ k.T
    inv = jnp.linalg.inv(jnp.concatenate([jnp.ones((y.shape[0], 1)), jnp.cos(ph), jnp.sin(ph)], 1))
    c, s = jnp.split(inv[1:] / 2, 2)
    return jnp.exp(1j * (K * 2 * jnp.pi / L) @ y.T) @ jnp.concatenate([inv[:1] + 0j, c - 1j * s, c + 1j * s]).T


def law(cq, Y, nup, ks):
    """All lifts at once, with amplitudes cq[i, j] exp(-LAW_B[i] D - LAW_S[j] q^2) / area, D the lift energy and q the transfer (units of rs). The first
    factor is a product over the two electrons, so for each q the sum is a product of two "past densities", one of each spin."""
    n = Y.shape[0]
    u = 4 * np.pi / n
    t, Q = law_table(nup, n - nup)
    past = []
    for w, y, k in zip(t, (Y[:nup], Y[nup:]), ks):
        r = lifted(y, k, w['K'], np.sqrt(np.pi * n))[w['a'], w['k']]
        r = jnp.real(r) + 1j * w['s'] * jnp.imag(r)  # the inverted lift gives the complex conjugate
        past.append([jax.ops.segment_sum(jnp.exp(-b * u * w['d']) * r, w['q'], len(Q)) for b in LAW_B])
    F = cq @ jnp.exp(-jnp.outer(jnp.array(LAW_S), u * (Q**2).sum(1))) * 2 / (np.pi * n)
    return sum(jnp.sum(f * jnp.real(a * jnp.conj(b))) for f, a, b in zip(F, *past))


def moving(lattice):
    """two reciprocal vectors of a crystal with lattice vectors p1, p2 (rows, units of rs), and p1, p2 over 2 pi"""
    (a, b), (c, d) = lattice
    u = 2 * np.pi / (a * d - b * c)
    return ((u * d, -u * c), (-u * b, u * a)), lattice / (2 * np.pi)


def crystal(p, x, Y, nup, L):
    """The matrices of a crystal, one for each spin: orbitals around lattice sites, periodic Gaussians of three numbers gk, at the coordinates Y. p['mix']:
    orbitals made from them, p['extra']: waves for electrons more than sites. With p['lattice'] the crystal as a whole moves with the electrons x:
    the phases of two of its density waves say where it is, up to a lattice vector, so the total momentum of the state is zero."""
    n = len(x)
    if 'lattice' in p:
        G, P = moving(p['lattice'])
        a = x @ jnp.array(G).T
        z = jnp.where(jnp.arange(n)[:, None] < nup, 1.0, p.get('wave_down', jnp.ones(2)))
        Y = Y - jnp.arctan2((z * jnp.sin(a)).sum(0), (z * jnp.cos(a)).sum(0)) @ P
    out = []
    for i, y in enumerate((Y[:nup], Y[nup:])[: 1 + (nup < n)]):
        a = 2 * jnp.pi / L * (y[:, None] - p['site'].reshape(-1, *p['site'].shape[-2:])[i])
        c, t = jnp.cos(a), jnp.sin(a)
        m = jnp.exp(p['gk'][0] * (c[..., 0] - 1) + p['gk'][1] * (c[..., 1] - 1) + p['gk'][2] * t[..., 0] * t[..., 1])
        if 'mix' in p:
            m = m @ p['mix'].reshape(-1, *p['mix'].shape[-2:])[i]
        if 'extra' in p:  # cos(k y + phase), k in units of 2 pi / L
            k = p['extra'].reshape(-1, *p['extra'].shape[-2:])[i]
            m = jnp.concatenate([m, jnp.cos(2 * jnp.pi / L * y @ k[:, :2].T + k[:, 2])], 1)
        out.append(m)
    return out


def build(instance):
    q = instance['params']
    nup, n, rs = int(q['N_up']), int(q['N_up']) + int(q['N_dn']), float(q['rs'])
    L = float(np.sqrt(np.pi * n))
    CUSP_F = float(2.4 / np.sqrt(rs)), float(1.5 / np.sqrt(rs))  # range of the contact term
    Lc = L / 2
    sp = np.array([0] * nup + [1] * (n - nup))
    same = sp[:, None] == sp[None]
    off = jnp.asarray(~np.eye(n, dtype=bool))
    ms, mo = jnp.asarray((same & ~np.eye(n, dtype=bool)).astype(float)), jnp.asarray((~same).astype(float))
    ks = [jnp.asarray(_occupied(m, L)) for m in (nup, n - nup) if m]  # one determinant if all spins are alike

    offd = off.astype(float)
    up = jnp.asarray(sp == 0)[:, None]

    def by_spin(a):
        # sums over like-spin and over unlike-spin partners
        a, b = a[:, :nup].sum(1), a[:, nup:].sum(1)
        return jnp.where(up, a, b), jnp.where(up, b, a)

    def app(a, w):
        return a[0] @ w[0] + a[1] @ w[1]

    def single(p, x):
        X, U, hprev = x.reshape(n, 2) / rs, 0.0, None
        layers = sum(k.startswith('ws') for k in p)
        K = p['u'].shape[1]
        G, gi = _shells(L, p['pw'].shape[0])
        G = jnp.asarray(G)
        for l in range(layers):
            d = X[:, None] - X[None]
            d = d - L * jax.lax.stop_gradient(jnp.round(d / L))
            r2 = jnp.where(off, jnp.sum(d * d, -1), 1.0)
            r = jnp.sqrt(r2)
            cut = jnp.maximum(1 - r2 / Lc**2, 0.0) ** 3
            c = jnp.arange(K) * H_KNOT
            # exp(-(r-c)^2/2w^2) + exp(-(r+c)^2/2w^2), written as one product
            env = cut * offd * jnp.exp(-r2 / (2 * W_KNOT**2))
            t = jnp.exp(r[..., None] * (c / W_KNOT**2))
            B = env[..., None] * (t + 1 / t) * jnp.exp(-(c**2) / (2 * W_KNOT**2))
            xi = 0.0
            if l == 0:
                U = U - 0.5 * jnp.sum(cut * (ms * rs / 3 * CUSP_F[0] * jnp.exp(-r / CUSP_F[0]) + mo * rs * CUSP_F[1] * jnp.exp(-r / CUSP_F[1])))
                ph = X @ G.T
                C, S = jnp.cos(ph), jnp.sin(ph)
                rc, rd = C.sum(0), S.sum(0)
                U = U + jnp.sum(p['pw'][gi] * (rc**2 + rd**2)) / n
                xi = (S * rc - C * rd) @ (G * (p['pwb'][gi] / n)[:, None])
                if 'sw' in p:  # the same for the spin density
                    z = jnp.where(up, 1.0, -1.0)
                    rc, rd = (C * z).sum(0), (S * z).sum(0)
                    U = U + jnp.sum(p['sw'][gi] * (rc**2 + rd**2)) / n
                    xi = xi + z * ((S * rc - C * rd) @ (G * (p['swb'][gi] / n)[:, None]))
            u = p['u' if l == 0 else f'u{l}']
            s0 = by_spin(B)
            U = U + 0.5 * (jnp.sum(s0[0] @ u[0]) + jnp.sum(s0[1] @ u[1]))

            def contr(T):
                return by_spin(B * T[..., None])

            vx, vy = contr(d[..., 0]), contr(d[..., 1])
            ta, tb = contr(d[..., 0] ** 2 - d[..., 1] ** 2), contr(2 * d[..., 0] * d[..., 1])
            ss = app(s0, p[f'ws{l}'])
            V = jnp.stack([app(vx, p[f'wv{l}']), app(vy, p[f'wv{l}'])], -1)
            T = jnp.stack([app(ta, p[f'wt{l}']), app(tb, p[f'wt{l}'])], -1)
            qv = jnp.sum((p[f'P{l}'] @ V) * (p[f'Q{l}'] @ V), -1)
            qt = jnp.sum((p[f'Pt{l}'] @ T) * (p[f'Qt{l}'] @ T), -1)
            a, b, t = p[f'X1{l}'] @ V, p[f'X2{l}'] @ V, p[f'X3{l}'] @ T
            qx = t[..., 0] * (a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1]) + t[..., 1] * (a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0])
            z = jnp.concatenate([ss, qv, qt, qx] + ([hprev] if l else []), -1)
            h = jnp.tanh(z @ p[f'W{l}'].T + p[f'b{l}'])
            U = U + jnp.sum(h @ p[f'uh{l}'])
            eta = p[f'eta{l}'][..., None]
            xi = xi + jnp.concatenate([app(vx, eta), app(vy, eta)], -1)
            xi = xi + jnp.einsum('nv,nvb->nb', h @ p[f'cv{l}'].T, V)
            tt = jnp.einsum('vt,ntb->nvb', p[f'ct{l}'], T)
            xi = xi + jnp.stack([jnp.sum(tt[..., 0] * V[..., 0] + tt[..., 1] * V[..., 1], 1), jnp.sum(tt[..., 1] * V[..., 0] - tt[..., 0] * V[..., 1], 1)], -1)
            s2 = jnp.sum(xi * xi, -1, keepdims=True) / X_CAP**2
            X, hprev = X + xi * (1 + s2 * s2) ** -0.25, h
        sign, logabs = 1.0, U
        if 'gk' in p:  # a crystal
            for m in crystal(p, x.reshape(n, 2) / rs, X, nup, L):
                s, la = jnp.linalg.slogdet(m)
                sign, logabs = sign * s, logabs + la
            return sign, logabs
        for Y, k in zip((X[:nup], X[nup:]), ks):
            ph = Y @ k.T
            s, la = jnp.linalg.slogdet(jnp.concatenate([jnp.ones((Y.shape[0], 1)), jnp.cos(ph), jnp.sin(ph)], 1))
            sign, logabs = sign * s, logabs + la
        if 'f0' in p:
            q = 1 + pair_motion(p, x.reshape(n, 2) / rs, X) + (lifts(p, X) if 'cl' in p else 0.0) + (law(p['cq'], X, nup, ks) if 'cq' in p else 0.0)
            sign, logabs = sign * jnp.sign(q), logabs + jnp.log(jnp.abs(q))
        return sign, logabs

    def pair_motion(p, x, Y):
        # sum over electrons of opposite spin: radial functions of their bare distance times second derivatives of the two
        # determinants, one on each electron (f0, f2) or both on one of them (e0, e2), divided by the determinants;
        # f0, e0: trace; f2, e2: along the line between the two, minus half the trace; ex: the two exchange their places
        d = x[:nup, None] - x[None, nup:]
        d = d - L * jax.lax.stop_gradient(jnp.round(d / L))
        r2 = jnp.sum(d * d, -1)
        r = jnp.sqrt(r2)
        c = jnp.arange(p['f0'].size) * H_KNOT
        B = (jnp.exp(-((r[..., None] - c) ** 2) / (2 * W_KNOT**2)) + jnp.exp(-((r[..., None] + c) ** 2) / (2 * W_KNOT**2))) * (
            jnp.maximum(1 - r2 / Lc**2, 0.0) ** 3
        )[..., None]
        line = -jnp.expm1(-r2 / PAIR_CORE**2) / r2  # times d_a d_b: the direction, smooth at contact
        M, A, F, S = [], [], [], []
        for y, k in ((Y[:nup], ks[0]), (Y[nup:], ks[1])):
            ph = y @ k.T
            C, Si = jnp.cos(ph), jnp.sin(ph)
            m = jnp.concatenate([jnp.ones((y.shape[0], 1)), C, Si], 1)
            inv = jnp.linalg.inv(m)

            def ratio(a, b):  # one row of the determinant replaced
                return jnp.sum(jnp.concatenate([jnp.zeros((y.shape[0], 1)), a, b], 1) * inv.T, 1)

            kx, ky = k[:, 0], k[:, 1]
            F.append((ratio(-Si * kx, C * kx), ratio(-Si * ky, C * ky)))
            S.append((ratio(-C * kx * kx, -Si * kx * kx), ratio(-C * kx * ky, -Si * kx * ky), ratio(-C * ky * ky, -Si * ky * ky)))
            M.append(m)
            A.append(inv)
        (ux, uy), (vx, vy) = F
        dx, dy = d[..., 0], d[..., 1]
        dot = ux[:, None] * vx + uy[:, None] * vy
        along = (dx * ux[:, None] + dy * uy[:, None]) * (dx * vx + dy * vy)
        out = jnp.sum((B @ p['f0']) * dot + (B @ p['f2']) * line * (along - 0.5 * r2 * dot))
        if 'e0' in p:
            xx, xy, yy = (a[:, None] + b for a, b in zip(*S))
            out = out + jnp.sum((B @ p['e0']) * (xx + yy) + (B @ p['e2']) * line * (dx * dx * xx + 2 * dx * dy * xy + dy * dy * yy - 0.5 * r2 * (xx + yy)))
        if 'ex' in p:
            out = out - jnp.sum((B @ p['ex']) * (M[1] @ A[0]).T * (M[0] @ A[1]))
        return out

    def lifts(p, Y):
        # pairs of electrons with opposite spins lifted from occupied waves k, l to empty waves K, L of the same total momentum: the two
        # determinants with these waves replaced, over the determinants, times one number cl for each class of lift_table
        t = lift_table(nup, n - nup, p['cl'].size)
        up, dn = lifted(Y[:nup], ks[0], t['K'][0], L), lifted(Y[nup:], ks[1], t['K'][1], L)
        return 2 * jnp.sum(p['cl'][t['c']] * jnp.real(up[t['a'], t['k']] * dn[t['b'], t['l']]))  # 2: the inverted lift gives the complex conjugate

    def apply_fn(params, x):
        params = {k: jnp.asarray(v) for k, v in params.items()}
        return jax.vmap(lambda y: single(params, y))(x)

    return apply_fn
