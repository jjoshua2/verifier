"""Lattices with phonons or bosons: QMBL's `Holstein`, `HubbardHolstein` and `BoseHubbard` instances.

Hamiltonians (QMBL RULES.md 2.1, energies are totals in units of t = 1, no zero-point energy):

    Holstein         H = -t sum_<ij>,s s_ij (c+_is c_js + h.c.) + w sum_i b+_i b_i + g sum_i n_i (b+_i + b_i)
    HubbardHolstein  the same with spin, plus U sum_i n_i,up n_i,dn
    BoseHubbard      H = -t sum_<ij> (b+_i b_j + h.c.) + (U / 2) sum_i n_i (n_i - 1)

s_ij = -1 on the bond that closes an antiperiodic chain ('A'), and 1 elsewhere.

State format. A state is log psi of occupation numbers, integers in one row:

    Holstein, spinless ('f<N>')     n_0 .. n_(L-1), m_0 .. m_(L-1)
    with spin ('e<N>')              n_dn (L numbers), n_up (L numbers), m_0 .. m_(L-1)
    BoseHubbard                     n_0 .. n_(L-1)

Site i of a chain is its position, and site (x, y) of a square is x L + y. m_i is the number of phonons on site i. The
basis is |n, m> = (creation operators in the order of the row, lowest orbital leftmost) prod_i (b+_i)^m_i / sqrt(m_i!) |0>.

Cutoff. The boson space is infinite, and a configuration here holds at most MAX_OCC = 127 bosons on a site (a byte).
The verifier takes psi = 0 above it, in the sampler AND in the local energy. What it measures is then
<P psi|H|P psi> / <P psi|P psi> with the projector P onto that space, an upper bound for every psi, whatever psi does
above the cutoff. The bias to avoid is another one: sampling below a cutoff while the local energy still counts
psi(m + 1) above it gives <P psi|H|psi> / <P psi|P psi>, which can lie below the ground state. So a state needs to
declare nothing. A state with a cutoff of its own returns log psi = -inf above it.

Two samplers without a common rule (`Moves`), two codes for the matrix elements: the compiled operator, which every
energy uses, and `connections`, plain loops over the formulas above, which recomputes 32 energies of the first block and 4 of
every later one. Every score also ends with `floor`, a proven lower bound (completing the square of each oscillator).
"""

from __future__ import annotations

import math
import re

import numpy as np

MODELS = {"Holstein", "HubbardHolstein", "BoseHubbard"}
MAX_OCC = 127
SETTINGS = dict(n_chains=64, n_burn=1024, min_samples=131072, block=32, second_chains=128)


# ------------------------------------------------------------------ instances

def bonds(inst: dict) -> list[tuple[int, int, int]]:
    """Nearest-neighbour bonds (i, j, sign), each pair once."""
    n, b, lat, iid = inst["n_sites"], inst.get("boundary", "P"), inst.get("lattice"), inst.get("instance_id")
    if type(n) is not int or n < 2:
        raise ValueError(f"{iid}: expected at least two sites")
    if lat == "chain":
        if b not in ("P", "A", "O"):
            raise ValueError(f"{iid}: boundary {b!r}")
        out = [(i, i + 1, 1) for i in range(n - 1)]
        if b != "O":
            if n < 3:
                raise ValueError(f"{iid}: a closed chain needs three sites")
            out.append((n - 1, 0, -1 if b == "A" else 1))
        return out
    if inst["model"] == "BoseHubbard" and lat == "square" and b in ("P", "O"):
        L = math.isqrt(n)
        if L * L != n or (b == "P" and L < 3):
            raise ValueError(f"{iid}: not an L x L square")
        from .hamiltonians import square_bonds
        return square_bonds(L, L, (b, b))[0]
    raise ValueError(f"{iid}: lattice {lat!r} with boundary {b!r} is not supported for {inst['model']}")


def params(inst: dict) -> dict:
    """The Hamiltonian's numbers, checked. n_up is None for spinless fermions, whose number is n_dn."""
    p, model, iid, n = dict(inst.get("params") or {}), inst["model"], inst.get("instance_id"), int(inst["n_sites"])
    known = {"BoseHubbard": {"t", "U", "N_b"}, "Holstein": {"t", "w", "g", "spinless", "N", "N_up", "N_dn"},
             "HubbardHolstein": {"t", "U", "w", "g", "spinless", "N_up", "N_dn"}}[model]
    if set(p) - known:
        raise ValueError(f"{iid}: parameters {sorted(set(p) - known)} are not part of the Hamiltonian this verifier builds")

    def number(key, low=-math.inf):
        v = p.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v < low:
            raise ValueError(f"{iid}: {key} = {v!r}")
        return float(v)

    def count(key, most):
        v = p.get(key)
        if type(v) is not int or not 0 <= v <= most:
            raise ValueError(f"{iid}: {key} = {v!r}")
        return v
    if number("t") != 1.0:
        raise ValueError(f"{iid}: QMBL normalises t = 1")
    if model == "BoseHubbard":
        out = dict(U=number("U"), n_b=count("N_b", n * MAX_OCC))
        if out["n_b"] < 1:
            raise ValueError(f"{iid}: no bosons")
        return out
    out = dict(U=number("U") if model == "HubbardHolstein" else 0.0, w=number("w"), g=number("g"))
    if out["w"] <= 0:
        raise ValueError(f"{iid}: the phonon energy w must be positive")
    if p.get("spinless", False) is True and model == "Holstein" and not {"N_up", "N_dn"} & set(p):
        out.update(n_up=None, n_dn=count("N", n))
    elif p.get("spinless", False) is False and "N" not in p:
        out.update(n_up=count("N_up", n), n_dn=count("N_dn", n))
    else:
        raise ValueError(f"{iid}: spinless, N, N_up and N_dn do not fit together")
    if (out["n_up"] or 0) + out["n_dn"] < 1:
        raise ValueError(f"{iid}: no electrons")
    return out


def n_dof(inst: dict) -> int:
    return int(inst["n_sites"]) * (1 if inst["model"] == "BoseHubbard" else 2 if params(inst)["n_up"] is None else 3)


def n_particles(inst: dict) -> int:
    p = params(inst)
    return p["n_b"] if inst["model"] == "BoseHubbard" else (p["n_up"] or 0) + p["n_dn"]


def small_instance(spec: str) -> dict:
    """An instance from QMBL's id, e.g. Holstein/chain_4_P_f1_w0.5_g1 or BoseHubbard/square_9_P_b9_U8.5, without rows."""
    m = re.fullmatch(r"(\w+)/(chain|square)_(\d+)_([PAO])_([feb])(\d+)((?:_[Uwg][-\d.]+)+)", spec)
    if not m or m[1] not in MODELS:
        raise ValueError(spec)
    c = {k: float(v) for k, v in re.findall(r"_([Uwg])([-\d.]+)", m[7])}
    k = int(m[6])
    fill = {"b": dict(N_b=k), "f": dict(spinless=True, N=k),
            "e": dict(spinless=False, N_up=(k + 1) // 2, N_dn=k // 2)}[m[5]]
    return dict(instance_id=spec, model=m[1], lattice=m[2], n_sites=int(m[3]), boundary=m[4], rows=[],
                params=dict(t=1, **c, **fill))


# ------------------------------------------------------------------ the second code for the matrix elements

def connections(inst: dict, row) -> list[tuple[list[int], float]]:
    """[(x', H(x', x))] of one configuration, x itself first: loops over the formulas in the module docstring. Shares
    nothing with the compiled operator but the bond list."""
    x, n, p, out = [int(v) for v in row], int(inst["n_sites"]), params(inst), []
    if inst["model"] == "BoseHubbard":
        out.append((x, 0.5 * p["U"] * sum(v * (v - 1) for v in x)))
        for i, j, sign in bonds(inst):
            for a, b in ((i, j), (j, i)):
                if x[a] > 0 and x[b] < MAX_OCC:
                    y = list(x)
                    y[a] -= 1
                    y[b] += 1
                    out.append((y, -sign * math.sqrt(x[a]) * math.sqrt(x[b] + 1)))
        return out
    blocks = [0] if p["n_up"] is None else [0, n]
    ph = n * len(blocks)
    occ = [sum(x[s + i] for s in blocks) for i in range(n)]
    out.append((x, p["w"] * sum(x[ph:]) + p["U"] * sum(v == 2 for v in occ)))
    for s in blocks:
        for i, j, sign in bonds(inst):
            for a, b in ((s + i, s + j), (s + j, s + i)):
                if x[a] == 1 and x[b] == 0:
                    y = list(x)
                    y[a], y[b] = 0, 1
                    out.append((y, -sign * (-1.0) ** sum(x[min(a, b) + 1:max(a, b)])))
    for i in range(n):
        if occ[i] and p["g"]:
            for m in (x[ph + i] - 1, x[ph + i] + 1):
                if 0 <= m <= MAX_OCC:
                    y = list(x)
                    y[ph + i] = m
                    out.append((y, p["g"] * occ[i] * math.sqrt(max(m, x[ph + i]))))
    return out


def reference_energy(inst: dict, logpsi, x) -> tuple[np.ndarray, np.ndarray]:
    """Local energies from `connections`, and the Hermitian control sum_x' H psi(x')/psi(x) ln|psi(x')/psi(x)|."""
    x = np.asarray(x)
    l0, energy, control = np.asarray(logpsi(x)), [], []
    for row, base in zip(x, l0):
        con = connections(inst, row)
        ys = np.array([c[0] for c in con], dtype=x.dtype)
        size = 1 << max(3, (len(ys) - 1).bit_length())                      # few shapes, few compilations
        ls = np.asarray(logpsi(np.concatenate([ys, np.repeat(ys[:1], size - len(ys), axis=0)])))[:len(ys)]
        with np.errstate(invalid="ignore"):                                 # psi(x) = 0 gives nan, which every caller refuses
            step = ls - base
            terms = np.array([c[1] for c in con]) * np.exp(step)
            energy.append(terms.sum())
            control.append(np.sum(terms.real * np.where(terms == 0, 0.0, step.real)))
    return np.array(energy), np.array(control)


# ------------------------------------------------------------------ the compiled operator

_OPERATOR = []


def _register_operator():
    import jax
    import jax.numpy as jnp
    from jax.tree_util import register_pytree_node_class
    from netket.operator import DiscreteJaxOperator

    @register_pytree_node_class
    class BosonLattice(DiscreteJaxOperator):
        """The Hamiltonians of this module on NetKet's product space. A move that is not possible returns the
        configuration itself with weight 0, as NetKet's operators do."""

        def __init__(self, hilbert, bi, bj, sign, U, w, g, n, blocks):
            super().__init__(hilbert)
            self._arrays = tuple(jnp.asarray(v) for v in (bi, bj, sign, U, w, g))
            self._n, self._blocks = n, blocks                          # blocks: 0 lattice bosons, 1 spinless, 2 with spin

        dtype = property(lambda self: jnp.float64)
        is_hermitian = property(lambda self: True)

        @property
        def max_conn_size(self):
            nb = len(self._arrays[0])
            return 1 + 2 * nb * max(1, self._blocks) + (2 * self._n if self._blocks else 0)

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
            a, b = jnp.concatenate([bi, bj]), jnp.concatenate([bj, bi])
            s2 = jnp.concatenate([sign, sign])
            rows, mels = [], []
            if blocks == 0:
                diag = 0.5 * U * jnp.sum(z * (z - 1), axis=-1)
                na, nb = z[:, a], z[:, b]
                ok = (na > 0) & (nb < MAX_OCC)
                step = jnp.zeros((len(a), n), jnp.int32).at[jnp.arange(len(a)), a].add(-1).at[jnp.arange(len(a)), b].add(1)
                rows.append(z[:, None] + jnp.where(ok[..., None], step, 0))
                mels.append(jnp.where(ok, -s2 * jnp.sqrt(1.0 * na * (nb + 1)), 0.0))
            else:
                e, m = z[:, :blocks * n], z[:, blocks * n:]
                occ = e.reshape(-1, blocks, n).sum(axis=1)
                diag = w * m.sum(axis=-1) + U * jnp.sum(occ == 2, axis=-1)
                below = jnp.concatenate([jnp.zeros((len(z), 1), jnp.int32), jnp.cumsum(z, axis=-1)], axis=-1)
                for s in range(blocks):
                    p, q = s * n + a, s * n + b
                    ok = (z[:, p] == 1) & (z[:, q] == 0)
                    between = below[:, jnp.maximum(p, q)] - below[:, jnp.minimum(p, q) + 1]
                    step = jnp.zeros((len(p), z.shape[-1]), jnp.int32).at[jnp.arange(len(p)), p].add(-1) \
                        .at[jnp.arange(len(p)), q].add(1)
                    rows.append(z[:, None] + jnp.where(ok[..., None], step, 0))
                    mels.append(jnp.where(ok, -s2 * (1.0 - 2.0 * (between % 2)), 0.0))
                unit = jnp.zeros((n, z.shape[-1]), jnp.int32).at[jnp.arange(n), blocks * n + jnp.arange(n)].set(1)
                for d, ok, root in ((1, m < MAX_OCC, m + 1), (-1, m > 0, m)):
                    ok = ok & (occ > 0)
                    rows.append(z[:, None] + jnp.where(ok[..., None], d * unit, 0))
                    mels.append(jnp.where(ok, g * occ * jnp.sqrt(1.0 * root), 0.0))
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
        _OPERATOR.append(_register_operator())
    i, j, s = (np.array(v, dtype=np.int32) for v in zip(*bs))
    H = _OPERATOR[0](hi, i, j, s.astype(float), p["U"], p.get("w", 0.0), p.get("g", 0.0), n, blocks)
    H.reference = lambda logpsi, x: reference_energy(inst, logpsi, x)
    return hi, H, nk.graph.Graph(edges=[[a, b] for a, b, _ in bs], n_nodes=n), dict(p, blocks=blocks, bonds=(bs, []))


# ------------------------------------------------------------------ samplers

def describe(inst: dict, second: bool) -> str:
    chains = SETTINGS["second_chains" if second else "n_chains"]
    if inst["model"] == "BoseHubbard":
        return (f"second sampler: a boson moved between any two sites 0.50 + occupations of two sites exchanged 0.50, "
                f"{chains} chains" if second else f"a boson moved along a bond, {chains} chains")
    return (f"second sampler: electron moved to any empty site 0.20 + any two sites exchanged with their phonons 0.20 + "
            f"without their electrons 0.10 + phonon moved between any two sites 0.15 + 2 or 3 phonons added or removed 0.10 "
            f"+ a window of sites turned by one 0.10 + 1 phonon 0.15, any two sites chosen as 1 / distance, {chains} chains" if second else
            f"electron hop along a bond 0.25 + bond's two sites exchanged with their phonons 0.25 + one phonon added or "
            f"removed 0.50, {chains} chains")


def starts(meta: dict, n: int, key):
    """The candidates for the start of one chain, in the order in which `sampler` tries them."""
    import jax
    import jax.numpy as jnp
    blocks = meta["blocks"]
    k = jax.random.split(key, 4)
    if not blocks:
        where = jax.random.randint(k[0], (6, meta["n_b"]), 0, n)
        z = jax.vmap(lambda w: jnp.zeros(n, jnp.int32).at[w].add(1))(where)
        even = jnp.full(n, meta["n_b"] // n).at[jax.random.permutation(k[1], n)[:meta["n_b"] % n]].add(1)
        return jnp.concatenate([z, even[None].astype(jnp.int32)])
    shift, out = jax.random.randint(k[2], (blocks,), 0, n), []
    for spread in (False, True):
        els = [jnp.zeros(n, jnp.int32).at[(jnp.arange(c) * n // c + shift[s]) % n].set(1)
               if spread and c else jax.random.permutation(k[s], (jnp.arange(n) < c).astype(jnp.int32))
               for s, c in enumerate([meta["n_dn"], meta["n_up"]][:blocks])]
        mean = (meta["g"] * sum(els) / meta["w"]) ** 2
        scale = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.0])[:, None]
        m = jnp.minimum(jax.random.poisson(k[3], scale * mean, (6, n)), MAX_OCC).astype(jnp.int32)
        out.append(jnp.concatenate([jnp.broadcast_to(jnp.concatenate(els), (6, blocks * n)), m], axis=1))
    return jnp.concatenate(out)


def inputs(system, key, count: int) -> np.ndarray:
    """Configurations of the space for op_verify.py probe, from every kind of start in turn."""
    import jax
    z = np.asarray(jax.vmap(lambda k: starts(system.meta, system.n_sites, k))(jax.random.split(key, count)))
    return z[np.arange(count), np.arange(count) % z.shape[1]].astype(np.int8)


def sampler(system, second: bool = False):
    """Metropolis with symmetric proposals. A proposal outside the space (a negative occupation, more than MAX_OCC, a hop
    from an empty orbital) is the configuration itself. Chains start from random particle positions with Poisson numbers
    of phonons around the classical value (g n_i / w)^2. If psi vanishes there, the start is taken
    with fewer phonons, then with evenly spaced electrons, which a product of tiles accepts. A chain without any start
    leaves the score unqualified."""
    import jax
    import jax.numpy as jnp
    import netket as nk
    from netket.sampler.rules import MetropolisRule
    meta, n = system.meta, system.n_sites
    blocks = meta["blocks"]
    bl = jnp.asarray(np.array([[i, j] for i, j, _ in meta["bonds"][0]], dtype=np.int32))

    apart = np.arange(1, n)
    apart = jnp.asarray(np.log(1.0 / np.minimum(apart, n - apart)))

    def pair(key, any_two):
        """Two distinct sites in random order: a random bond, or any two, the chance falling as one over their distance along
        the ring of site numbers (symmetric). With equal chances a charge order of 8 sites flipped too rarely: R-hat 1.5."""
        k1, k2 = jax.random.split(key)
        if any_two:
            i = jax.random.randint(k1, (), 0, n)
            return i, (i + 1 + jax.random.categorical(k2, apart)) % n
        b = bl[jax.random.randint(k1, (), 0, len(bl))]
        flip = jax.random.bernoulli(k2)
        return jnp.where(flip, b[1], b[0]), jnp.where(flip, b[0], b[1])

    def swap(z, a, b):
        return z.at[a].set(z[b]).at[b].set(z[a])

    def carry(z, a, b):
        """One boson from a to b."""
        return z.at[a].add(-1).at[b].add(1)

    def bose(key, z):
        k1, k2 = jax.random.split(key)
        i, j = pair(k1, second)
        y = carry(z, i, j)
        return jnp.where(jax.random.bernoulli(k2), swap(z, i, j), y) if second else y

    def phonons(key, z):
        k = jax.random.split(key, 5)
        i, j = pair(k[0], second)
        s = jax.random.randint(k[1], (), 0, blocks) * n
        ph = blocks * n
        hop = swap(z, s + i, s + j)
        site = jax.random.randint(k[2], (), 0, n)
        up = jnp.where(jax.random.bernoulli(k[3]), 1, -1)
        u = jax.random.uniform(k[4], (2,))
        both = z
        for c in range(blocks + 1):
            both = swap(both, c * n + i, c * n + j)
        one = z.at[ph + site].add(up)
        if second:
            # everything in a window of sites moves on by one, the last site to the front: flips a charge order in one move
            size = jnp.minimum(2 + jnp.floor((max(n // 2, 3) - 1) ** u[1]).astype(jnp.int32), n)
            at = (jnp.arange(n) - i) % n
            source = jnp.where(at < size, (i + (at - up) % size) % n, jnp.arange(n))
            turned = z.reshape(blocks + 1, n)[:, source].reshape(-1)
            more = z.at[ph + site].add(up * (2 + (u[1] < 0.5)))
            return jnp.select([u[0] < 0.2, u[0] < 0.4, u[0] < 0.5, u[0] < 0.65, u[0] < 0.75, u[0] < 0.85],
                              [hop, both, swap(z, ph + i, ph + j), carry(z, ph + i, ph + j), more, turned], one)
        return jnp.select([u[0] < 0.25, u[0] < 0.5], [hop, both], one)

    move = phonons if blocks else bose

    class Moves(MetropolisRule):
        def random_state(rule, sampler, machine, parameters, state, key):
            z = jax.vmap(lambda k: starts(meta, n, k))(jax.random.split(key, sampler.n_batches))
            lp = jnp.real(machine.apply(parameters, z.reshape(-1, z.shape[-1]).astype(sampler.dtype))).reshape(z.shape[:2])
            first = jnp.argmax(jnp.isfinite(lp) | (jnp.arange(z.shape[1]) == z.shape[1] - 1), axis=1)
            return z[jnp.arange(len(z)), first].astype(sampler.dtype)

        def transition(rule, sampler, machine, parameters, state, key, sigma):
            z = sigma.astype(jnp.int32)
            y = jax.vmap(move)(jax.random.split(key, len(z)), z)
            ok = jnp.all((y >= 0) & (y <= MAX_OCC), axis=-1, keepdims=True)
            return jnp.where(ok, y, z).astype(sigma.dtype), None

    return nk.sampler.MetropolisSampler(system.hilbert, Moves(), dtype=np.int8, sweep_size=n * ((4 if second else 3) if blocks else 2),
                                        n_chains=SETTINGS["second_chains" if second else "n_chains"])


# ------------------------------------------------------------------ energies that are known

def floor(inst: dict) -> dict:
    """A proven lower bound of the energy. Holstein: w b+b + g n (b+ + b) = w (b + g n / w)+ (b + g n / w) - (g n)^2 / w, so
    H >= (hopping) - (g^2 / w) sum n_i^2 + U D with sum n_i^2 = N + 2 D for D doubly occupied sites, and the hopping
    is at least the free fermions' energy. Bose-Hubbard: every boson in the lowest level, and the interaction of the most even
    filling."""
    p, n = params(inst), int(inst["n_sites"])
    A = np.zeros((n, n))
    for i, j, s in bonds(inst):
        A[i, j] -= s
        A[j, i] -= s
    level = np.linalg.eigvalsh(A)
    if inst["model"] == "BoseHubbard":
        q, r = divmod(p["n_b"], n)
        even = 0.5 * p["U"] * ((n - r) * q * (q - 1) + r * (q + 1) * q)
        return {"energy": float(p["n_b"] * level[0] + (even if p["U"] >= 0 else 0.5 * p["U"] * p["n_b"] * (p["n_b"] - 1))),
                "how": "free bosons plus the interaction of the most even filling"}
    nu, nd = p["n_up"] or 0, p["n_dn"]
    shift, pairs = p["g"] ** 2 / p["w"], (0, 0) if p["n_up"] is None else (max(0, nu + nd - n), min(nu, nd))
    return {"energy": float(level[:nu].sum() + level[:nd].sum() - shift * (nu + nd)
                            + min(d * (p["U"] - 2 * shift) for d in pairs)),
            "how": "free fermions plus the classical energy of the displaced oscillators"}


def floor_gate(inst: dict, energy: float, sigma: float) -> dict:
    low = floor(inst)
    return {"name": "floor", "value": energy - low["energy"],
            "pass": bool(energy >= low["energy"] - 3 * sigma - 1e-8 * max(1.0, abs(low["energy"]))),
            "detail": f"energy minus the lower bound {low['energy']:.10g} ({low['how']})"}


def known_state(inst: dict, seed: int = 11) -> dict:
    """A state whose local energy is known on every configuration, on the instance itself, with both codes for the
    matrix elements. Phonons: electrons fixed at random sites and each oscillator in its shifted ground state (a coherent state),
    E = U D - (g^2 / w) sum n_i^2. Bose-Hubbard: all bosons in the uniform orbital, psi = prod n_i!^(-1/2), where the hopping
    gives minus the sum over the bosons of their site's number of bonds,
    a bond with a turned sign counted as -1."""
    from scipy.special import gammaln
    rng, p, n = np.random.default_rng(seed), params(inst), int(inst["n_sites"])
    _, H, _, meta = build(inst)
    if inst["model"] == "BoseHubbard":
        x = np.stack([np.bincount(rng.integers(0, n, p["n_b"]), minlength=n) for _ in range(8)])
        deg = np.bincount(np.array([b[:2] for b in bonds(inst)]).ravel(), np.repeat([b[2] for b in bonds(inst)], 2), n)
        want, name = -x @ deg + 0.5 * p["U"] * np.sum(x * (x - 1), axis=1), "every boson in the uniform orbital"

        def logpsi(z):
            return -0.5 * gammaln(np.asarray(z) + 1.0).sum(axis=-1)
    else:
        el = np.concatenate([rng.permutation(np.arange(n) < c) for c in ([p["n_dn"]] if p["n_up"] is None else
                                                                        [p["n_dn"], p["n_up"]])]).astype(int)
        occ = el.reshape(-1, n).sum(axis=0)
        x = np.concatenate([np.tile(el, (8, 1)), rng.integers(0, 6, (8, n)) * (occ > 0)], axis=1)
        want = np.full(8, p["U"] * np.sum(occ == 2) - p["g"] ** 2 / p["w"] * np.sum(occ ** 2))
        name = "fixed electrons in shifted oscillators"

        def logpsi(z):
            z = np.asarray(z)
            e, m, a = z[:, :-n], z[:, -n:], -p["g"] * occ / p["w"]
            with np.errstate(divide="ignore", invalid="ignore"):
                amp = np.where(m == 0, 0.0, m * np.log(a.astype(complex))) - 0.5 * gammaln(m + 1.0)
            return np.where(np.all(e == el, axis=1), amp.sum(axis=1), -np.inf)
    xp, mels = (np.asarray(v) for v in H.get_conn_padded(x.astype(np.int8)))
    ls = logpsi(xp.reshape(-1, xp.shape[-1])).reshape(mels.shape)
    one = np.sum(mels * np.exp(ls - logpsi(x)[:, None]), axis=1)
    two = reference_energy(inst, logpsi, x)[0]
    dev = float(max(np.max(np.abs(one - want)), np.max(np.abs(two - want))))
    return {"instance_id": inst["instance_id"], "state": name, "energies": np.real(one).tolist(), "expected": want.tolist(),
            "max_abs_dev": dev, "pass": bool(dev < 1e-9 * max(1.0, np.max(np.abs(want))))}
