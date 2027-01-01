"""Lattices with phonons or bosons: QMBL's Holstein, HubbardHolstein and BoseHubbard instances.

Hamiltonians (QMBL RULES.md 2.1; totals in units of t = 1, no zero-point energy of the phonons):

    Holstein         H = - sum_<ij>,s s_ij (c+_is c_js + h.c.) + w sum_i b+_i b_i + g sum_i n_i (b+_i + b_i)
    HubbardHolstein  the same plus U sum_i n_i,up n_i,dn
    BoseHubbard      H = - sum_<ij> s_ij (b+_i b_j + h.c.) + (U / 2) sum_i n_i (n_i - 1)

s_ij = -1 on the bond that closes an antiperiodic chain ('A'), 1 elsewhere.

A configuration is one row of occupation numbers (int8), site i of a chain at position i, site (x, y) of a square at
x L + y:

    Holstein with spinless fermions   n_0 .. n_L-1, m_0 .. m_L-1                 (m_i phonons on site i)
    Holstein with spin, Hubbard-Holstein   n_dn (L numbers), n_up (L numbers), m_0 .. m_L-1
    BoseHubbard                       n_0 .. n_L-1

The basis state is (the c+ of the row's electrons in the order of the row) prod_i (b+_i)^m_i / sqrt(m_i!) |0>.

Cutoff. A row holds at most MAX_OCC = 127 bosons on a site. psi counts as 0 above that in the sampler and in the local
energy, so the verifier measures <P psi|H|P psi> / <P psi|P psi> with the projector P onto the rows: an upper bound for
every psi, whatever it does above the cutoff. (P in the sampler alone would give <P psi|H|psi> / <P psi|P psi>, which
can lie below the ground state.) A state with a lower cutoff of its own returns log psi = -inf above it.
"""

from __future__ import annotations

import math

import numpy as np

MAX_OCC = 127
SETTINGS = dict(n_chains=64, n_burn=1024, min_samples=131072, block=32)
SECOND_CHAINS = 128


# ------------------------------------------------------------------ instances

def bonds(inst: dict) -> list[tuple[int, int, int]]:
    """Nearest-neighbour bonds (i, j, sign), each pair once: chains (P, A, O), for Bose-Hubbard also squares (P, O)."""
    from . import hamiltonians as Hm, instance as I
    lat, b, n = inst["lattice"], inst.get("boundary", "P"), int(inst["n_sites"])
    if lat == "chain" and b in ("P", "A", "O"):
        return Hm.square_bonds(1, n, ("O", b))[0]
    if lat == "square" and b in ("P", "O") and inst["model"] == "BoseHubbard":
        return Hm.square_bonds(*I.lattice_dims(inst), (b, b))[0]
    raise ValueError(f"{inst['model']}: lattice {lat!r} with boundary {b!r} is not supported")


def params(inst: dict) -> dict:
    """U and N_b, or U, w, g, N_dn and N_up (None for spinless fermions, counted in n_dn). Anything this module would
    not build is refused."""
    p, model, n = dict(inst["params"]), inst["model"], int(inst["n_sites"])
    spinless = model == "Holstein" and p.get("spinless") is True
    names = {"U", "N_b"}
    if model != "BoseHubbard":
        names = {"w", "g", "spinless"} | ({"N"} if spinless else {"N_up", "N_dn"})
        names |= {"U"} if model == "HubbardHolstein" else set()
    if set(p) != names | {"t"} or p["t"] != 1 or (p.get("spinless", False) is not spinless):
        raise ValueError(f"{inst['instance_id']}: expected t = 1 and {sorted(names)}, found {p}")
    if model == "BoseHubbard":
        out, counts = dict(U=float(p["U"]), n_b=int(p["N_b"])), [p["N_b"]]
        most = n * MAX_OCC
    else:
        out = dict(U=float(p.get("U", 0.0)), w=float(p["w"]), g=float(p["g"]),
                   n_dn=int(p["N"] if spinless else p["N_dn"]), n_up=None if spinless else int(p["N_up"]))
        counts, most = [p[k] for k in ("N", "N_up", "N_dn") if k in p], n
        if not out["w"] > 0:
            raise ValueError(f"{inst['instance_id']}: the phonon energy w must be positive")
    if any(int(c) != c or not 0 <= c <= most for c in counts) or sum(counts) < 1:
        raise ValueError(f"{inst['instance_id']}: particle numbers {counts} on {n} sites")
    return out


def n_dof(inst: dict) -> int:
    return int(inst["n_sites"]) * (1 if inst["model"] == "BoseHubbard" else 2 if params(inst)["n_up"] is None else 3)


def n_particles(inst: dict) -> int:
    p = params(inst)
    return p["n_b"] if inst["model"] == "BoseHubbard" else (p["n_up"] or 0) + p["n_dn"]


# ------------------------------------------------------------------ the operator

_OPERATOR = []


def _operator_class():
    import jax
    import jax.numpy as jnp
    from jax.tree_util import register_pytree_node_class
    from netket.operator import DiscreteJaxOperator

    @register_pytree_node_class
    class BosonLattice(DiscreteJaxOperator):
        """The Hamiltonians above. An impossible move returns the configuration itself with weight 0, as NetKet's
        operators do. blocks: the electron blocks of a row, 0 (Bose-Hubbard), 1 (spinless) or 2."""

        def __init__(self, hilbert, bi, bj, sign, U, w, g, n, blocks):
            super().__init__(hilbert)
            self._arrays = tuple(jnp.asarray(v) for v in (bi, bj, sign, U, w, g))
            self._n, self._blocks = n, blocks

        dtype = property(lambda self: jnp.float64)
        is_hermitian = property(lambda self: True)

        @property
        def max_conn_size(self):
            return 1 + 2 * len(self._arrays[0]) * max(1, self._blocks) + (2 * self._n if self._blocks else 0)

        def tree_flatten(self):
            return self._arrays, (self.hilbert, self._n, self._blocks)

        @classmethod
        def tree_unflatten(cls, meta, data):
            new = object.__new__(cls)
            DiscreteJaxOperator.__init__(new, meta[0])
            new._arrays, new._n, new._blocks = tuple(data), meta[1], meta[2]
            return new

        @jax.jit
        def get_conn_padded(self, x):
            bi, bj, sign, U, w, g = self._arrays
            n, blocks = self._n, self._blocks
            z = x.reshape(-1, x.shape[-1]).astype(jnp.int32)
            a, b, s2 = jnp.concatenate([bi, bj]), jnp.concatenate([bj, bi]), jnp.concatenate([sign, sign])
            k = jnp.arange(len(a))
            rows, mels = [], []

            def add(ok, step, weight):
                rows.append(z[:, None] + jnp.where(ok[..., None], step, 0))
                mels.append(jnp.where(ok, weight, 0.0))

            def carry(p, q):                                            # one particle from p to q, a row per bond
                return jnp.zeros((len(a), z.shape[-1]), jnp.int32).at[k, p].add(-1).at[k, q].add(1)

            if blocks == 0:
                diag = 0.5 * U * jnp.sum(z * (z - 1), axis=-1)
                add((z[:, a] > 0) & (z[:, b] < MAX_OCC), carry(a, b), -s2 * jnp.sqrt(1.0 * z[:, a] * (z[:, b] + 1)))
            else:
                m = z[:, blocks * n:]
                occ = z[:, :blocks * n].reshape(-1, blocks, n).sum(axis=1)
                diag = w * m.sum(axis=-1) + U * jnp.sum(occ == 2, axis=-1)
                below = jnp.concatenate([jnp.zeros((len(z), 1), jnp.int32), jnp.cumsum(z, axis=-1)], axis=-1)
                for s in range(blocks):
                    p, q = s * n + a, s * n + b
                    between = below[:, jnp.maximum(p, q)] - below[:, jnp.minimum(p, q) + 1]
                    add((z[:, p] == 1) & (z[:, q] == 0), carry(p, q), -s2 * (1.0 - 2.0 * (between % 2)))
                unit = jnp.zeros((n, z.shape[-1]), jnp.int32).at[jnp.arange(n), blocks * n + jnp.arange(n)].set(1)
                add((m < MAX_OCC) & (occ > 0), unit, g * occ * jnp.sqrt(m + 1.0))
                add((m > 0) & (occ > 0), -unit, g * occ * jnp.sqrt(1.0 * m))
            xp = jnp.concatenate([z[:, None], *rows], axis=1).astype(x.dtype)
            el = jnp.concatenate([diag[:, None], *mels], axis=1)
            return xp.reshape(*x.shape[:-1], *xp.shape[1:]), el.reshape(*x.shape[:-1], el.shape[-1])

    return BosonLattice


def build(inst: dict):
    """(hilbert, H, graph, parameters) of an instance."""
    import netket as nk
    p, n, bs = params(inst), int(inst["n_sites"]), bonds(inst)
    if inst["model"] == "BoseHubbard":
        hi, blocks = nk.hilbert.Fock(n_max=min(MAX_OCC, p["n_b"]), N=n, n_particles=p["n_b"]), 0
    else:
        blocks = 1 if p["n_up"] is None else 2
        el = (nk.hilbert.SpinOrbitalFermions(n, n_fermions=p["n_dn"]) if blocks == 1 else
              nk.hilbert.SpinOrbitalFermions(n, s=0.5, n_fermions_per_spin=(p["n_dn"], p["n_up"])))
        hi = nk.hilbert.TensorHilbert(el, nk.hilbert.Fock(n_max=MAX_OCC, N=n))
    if not _OPERATOR:
        _OPERATOR.append(_operator_class())
    i, j, s = (np.array(v, dtype=np.int32) for v in zip(*bs))
    H = _OPERATOR[0](hi, i, j, s.astype(float), p["U"], p.get("w", 0.0), p.get("g", 0.0), n, blocks)
    return hi, H, nk.graph.Graph(edges=[[a, b] for a, b, _ in bs], n_nodes=n), dict(p, blocks=blocks, bonds=(bs, []))


# ------------------------------------------------------------------ samplers

def describe(inst: dict, second: bool) -> str:
    if inst["model"] == "BoseHubbard":
        return (f"second sampler: a boson moved between any two sites 0.50 + two sites exchanged 0.50, "
                f"{SECOND_CHAINS} chains" if second else f"a boson moved along a bond, {SETTINGS['n_chains']} chains")
    return (f"second sampler, two sites at any distance: electron moved 0.20 + sites exchanged 0.20 + their phonons "
            f"exchanged 0.10 + phonon moved 0.15 + 2 or 3 phonons added or removed 0.10 + window of sites turned by "
            f"one 0.10 + 1 phonon 0.15, {SECOND_CHAINS} chains" if second else
            f"electron hop along a bond 0.25 + bond's two sites exchanged 0.25 + one phonon added or removed 0.50, "
            f"{SETTINGS['n_chains']} chains")


def _starts(meta: dict, n: int, key):
    """Candidates for the start of one chain, in the order in which the sampler tries them: particles on random sites
    with phonons from a Poisson distribution around the classical (g n_i / w)^2, then with fewer phonons, then the same
    with evenly spaced particles. Bosons start on random sites, or evenly spread where that exceeds MAX_OCC."""
    import jax
    import jax.numpy as jnp
    k = jax.random.split(key, 4)
    if not meta["blocks"]:
        where = jax.random.randint(k[0], (6, meta["n_b"]), 0, n)
        z = jax.vmap(lambda w: jnp.zeros(n, jnp.int32).at[w].add(1))(where)
        even = jnp.full(n, meta["n_b"] // n).at[jax.random.permutation(k[1], n)[:meta["n_b"] % n]].add(1)
        z = jnp.where(jnp.max(z, axis=1, keepdims=True) > MAX_OCC, even, z)
        return jnp.concatenate([z, even[None]]).astype(jnp.int32)
    counts = [meta["n_dn"], meta["n_up"]][:meta["blocks"]]
    shift, out = jax.random.randint(k[2], (len(counts),), 0, n), []
    for even in (False, True):
        els = [jnp.zeros(n, jnp.int32).at[(jnp.arange(c) * n // c + shift[s]) % n].set(1) if even and c else
               jax.random.permutation(k[s], (jnp.arange(n) < c).astype(jnp.int32)) for s, c in enumerate(counts)]
        mean = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.0])[:, None] * (meta["g"] * sum(els) / meta["w"]) ** 2
        m = jnp.minimum(jax.random.poisson(k[3], mean, (6, n)), MAX_OCC).astype(jnp.int32)
        out.append(jnp.concatenate([jnp.broadcast_to(jnp.concatenate(els), (6, len(counts) * n)), m], axis=1))
    return jnp.concatenate(out)


def sampler(system, second: bool = False):
    """Metropolis with the symmetric proposals of `describe`; one that leaves the space is the configuration itself. The
    second sampler draws pairs of sites with a chance falling as 1 / distance: with equal chances an 8-site charge order
    flipped too rarely (R-hat 1.5). Each chain starts from the first of `_starts` where psi does not vanish; a chain
    without any leaves the score unqualified."""
    import jax
    import jax.numpy as jnp
    import netket as nk
    from netket.sampler.rules import MetropolisRule
    meta, n, blocks = system.meta, system.n_sites, system.meta["blocks"]
    edges = jnp.asarray(np.array([[i, j] for i, j, _ in meta["bonds"][0]], dtype=np.int32))
    apart = np.arange(1, n)
    apart = jnp.asarray(-np.log(np.minimum(apart, n - apart)))

    def pair(key):
        """Two distinct sites in random order."""
        k1, k2 = jax.random.split(key)
        if second:
            i = jax.random.randint(k1, (), 0, n)
            return i, (i + 1 + jax.random.categorical(k2, apart)) % n
        e = edges[jax.random.randint(k1, (), 0, len(edges))]
        flip = jax.random.bernoulli(k2).astype(jnp.int32)
        return e[flip], e[1 - flip]

    def swap(z, a, b):
        return z.at[a].set(z[b]).at[b].set(z[a])

    def carry(z, a, b):
        return z.at[a].add(-1).at[b].add(1)

    def move_bosons(key, z):
        k1, k2 = jax.random.split(key)
        i, j = pair(k1)
        return jnp.where(second & jax.random.bernoulli(k2), swap(z, i, j), carry(z, i, j))

    def move_phonons(key, z):
        k = jax.random.split(key, 5)
        i, j = pair(k[0])
        s, site = jax.random.randint(k[1], (), 0, blocks) * n, jax.random.randint(k[2], (), 0, n)
        ph, up, u = blocks * n, jnp.where(jax.random.bernoulli(k[3]), 1, -1), jax.random.uniform(k[4], (2,))
        both = z
        for c in range(blocks + 1):
            both = swap(both, c * n + i, c * n + j)
        hop, one = swap(z, s + i, s + j), z.at[ph + site].add(up)
        if not second:
            return jnp.select([u[0] < 0.25, u[0] < 0.5], [hop, both], one)
        # a window of sites moves on by one with all it holds, the last site to the front: flips a charge order
        size = jnp.minimum(2 + jnp.floor((max(n // 2, 3) - 1) ** u[1]).astype(jnp.int32), n)
        at = (jnp.arange(n) - i) % n
        source = jnp.where(at < size, (i + (at - up) % size) % n, jnp.arange(n))
        turned = z.reshape(blocks + 1, n)[:, source].reshape(-1)
        more = z.at[ph + site].add(up * (2 + (u[1] < 0.5)))
        return jnp.select([u[0] < 0.2, u[0] < 0.4, u[0] < 0.5, u[0] < 0.65, u[0] < 0.75, u[0] < 0.85],
                          [hop, both, swap(z, ph + i, ph + j), carry(z, ph + i, ph + j), more, turned], one)

    move = move_phonons if blocks else move_bosons

    class Moves(MetropolisRule):
        def random_state(rule, sampler, machine, parameters, state, key):
            z = jax.vmap(lambda k: _starts(meta, n, k))(jax.random.split(key, sampler.n_batches))
            lp = machine.apply(parameters, z.reshape(-1, z.shape[-1]).astype(sampler.dtype))
            first = jnp.argmax(jnp.isfinite(jnp.real(lp)).reshape(z.shape[:2]), axis=1)
            return z[jnp.arange(len(z)), first].astype(sampler.dtype)

        def transition(rule, sampler, machine, parameters, state, key, sigma):
            z = sigma.astype(jnp.int32)
            y = jax.vmap(move)(jax.random.split(key, len(z)), z)
            ok = jnp.all((y >= 0) & (y <= MAX_OCC), axis=-1, keepdims=True)
            return jnp.where(ok, y, z).astype(sigma.dtype), None

    return nk.sampler.MetropolisSampler(system.hilbert, Moves(), dtype=np.int8,
                                        sweep_size=n * ((4 if second else 3) if blocks else 2),
                                        n_chains=SECOND_CHAINS if second else SETTINGS["n_chains"])


# ------------------------------------------------------------------ energies that are known

def floor(inst: dict) -> float:
    """A lower bound of the ground-state energy. Phonons: w b+b + g n (b+ + b) = w B+B - (g n)^2 / w, B = b + g n / w,
    so H >= (free fermions) + U D - (g^2 / w) sum n_i^2, and sum n_i^2 = N + 2 D with D doubly occupied sites.
    Bose-Hubbard: every boson in the lowest level, plus the interaction of the most even filling (U >= 0) or of one
    full site (U < 0)."""
    p, n = params(inst), int(inst["n_sites"])
    A = np.zeros((n, n))
    for i, j, s in bonds(inst):
        A[i, j] = A[j, i] = -s
    level = np.linalg.eigvalsh(A)
    if inst["model"] == "BoseHubbard":
        nb = p["n_b"]
        q, r = divmod(nb, n)
        pairs = ((n - r) * q * (q - 1) + r * (q + 1) * q) if p["U"] >= 0 else nb * (nb - 1)
        return float(nb * level[0] + 0.5 * p["U"] * pairs)
    nu, nd, shift = p["n_up"] or 0, p["n_dn"], p["g"] ** 2 / p["w"]
    doubles = (0,) if p["n_up"] is None else (max(0, nu + nd - n), min(nu, nd))
    return float(level[:nu].sum() + level[:nd].sum() - shift * (nu + nd)
                 + min(d * (p["U"] - 2 * shift) for d in doubles))


def floor_gate(inst: dict, energy: float, sigma: float) -> dict:
    low = floor(inst)
    return {"name": "floor", "value": energy - low, "pass": bool(energy >= low - 3 * sigma - 1e-8 * max(1.0, abs(low))),
            "detail": f"energy minus the lower bound {low:.10g} (bosons.floor)"}


def known_state(inst: dict, seed: int = 11) -> dict:
    """Known state at full size, its local energy in closed form on eight random configurations. Phonons: electrons
    fixed on random sites, each oscillator in its shifted ground state, E = U D - (g^2 / w) sum n_i^2. Bose-Hubbard:
    every boson in the uniform orbital, psi = prod n_i!^(-1/2), whose hopping term is minus the sum over the bosons of
    their site's bond signs."""
    from scipy.special import gammaln
    rng, p, n = np.random.default_rng(seed), params(inst), int(inst["n_sites"])
    _, H, _, _ = build(inst)
    if inst["model"] == "BoseHubbard":
        x = np.stack([np.bincount(rng.integers(0, n, p["n_b"]), minlength=n) for _ in range(8)])
        deg = np.zeros(n)
        for i, j, s in bonds(inst):
            deg[[i, j]] += s
        want, name = -x @ deg + 0.5 * p["U"] * np.sum(x * (x - 1), axis=1), "every boson in the uniform orbital"

        def logpsi(z):
            return -0.5 * gammaln(z + 1.0).sum(axis=-1) + 0j
    else:
        counts = [c for c in (p["n_dn"], p["n_up"]) if c is not None]
        el = np.concatenate([rng.permutation(np.arange(n) < c) for c in counts]).astype(int)
        occ = el.reshape(-1, n).sum(axis=0)
        m = rng.integers(0, 6, (8, n)) * (occ * p["g"] != 0)          # an unshifted oscillator holds no phonon
        x = np.concatenate([np.tile(el, (8, 1)), m], axis=1)
        want = np.full(8, p["U"] * np.sum(occ == 2) - p["g"] ** 2 / p["w"] * np.sum(occ ** 2))
        name = "fixed electrons in shifted oscillators"

        def logpsi(z):
            m = z[:, -n:]
            with np.errstate(divide="ignore", invalid="ignore"):
                amp = np.where(m == 0, 0.0, m * np.log(-p["g"] * occ / p["w"] + 0j)) - 0.5 * gammaln(m + 1.0)
            return np.where(np.all(z[:, :-n] == el, axis=1), amp.sum(axis=1), -np.inf)
    xp, mels = (np.asarray(v) for v in H.get_conn_padded(x.astype(np.int8)))
    lp = logpsi(xp.reshape(-1, xp.shape[-1])).reshape(mels.shape)
    e_loc = np.sum(mels * np.exp(lp - logpsi(x)[:, None]), axis=1)
    dev = float(np.max(np.abs(e_loc - want)))
    return {"instance_id": inst["instance_id"], "state": name, "e_loc": np.real(e_loc).tolist(),
            "expected_total": want.tolist(), "max_abs_dev": dev,
            "pass": bool(dev < 1e-9 * max(1.0, np.max(np.abs(want))))}
