"""Optional streaming covariance probes for square and cubic electron gases.

A batch of Fourier moments gives the entire sign-reflected grid. The only
statistics retained between blocks are per-chain sums. Never score a state or
select a wavefunction with these diagnostics alone.
"""
from itertools import permutations, product

import numpy as np


def _weights(dim):
    r = 13 if dim == 2 else 6
    grid = np.indices((r,)*dim)
    m = (grid*grid).sum(0)
    multiplicity = 2**np.count_nonzero(grid, axis=0)
    centers = range(12, 26) if dim == 2 else range(7, 12)
    lower = 36 if dim == 2 else 13
    hats = []
    for j in centers:
        w = (m > lower)*multiplicity*np.maximum(0., 1.-np.abs(2*np.sqrt(m)-j))
        hats.append(w.ravel()/w.sum())
    # Every sine/cosine choice for a frequency gets the same weight.
    idx = np.indices((2*r,)*dim).reshape(dim, -1) % r
    return r, list(centers), np.column_stack(hats)[np.ravel_multi_index(idx, (r,)*dim)]


def _moments(x, r):
    """Real tensor products of single-axis harmonics, with electrons summed."""
    # One trigonometric pair per coordinate. Powers never exceed twelve.
    powers = np.empty((*x.shape, r), complex)
    powers[..., 0] = 1.
    powers[..., 1:] = (np.cos(x)+1j*np.sin(x))[..., None]
    np.cumprod(powers, axis=-1, out=powers)
    waves = np.concatenate((powers.real, powers.imag), axis=-1)
    left = waves[:, :, 0]
    if x.shape[2] == 3:
        left = (left[..., None]*waves[:, :, 1, None, :]).reshape(*x.shape[:2], -1)
    return left.swapaxes(1, 2) @ waves[:, :, -1]


def _triple_table(k, cell, size):
    """Indices and phases for the real tensor components of each density."""
    h = np.rint(k * (cell.A[0, 0]/(2*np.pi))).astype(int)
    if np.max(np.abs(h)) >= size:
        return None
    unique, inverse = np.unique(h.reshape(-1, cell.dim), axis=0, return_inverse=True)
    nd = cell.dim
    components = np.array(list(product((0, 1), repeat=nd)))
    index = np.abs(unique)[:, None, :] + components[None, :, :]*size
    flat = np.ravel_multi_index(np.moveaxis(index, 2, 0), (2*size,)*nd)
    phase = np.prod(np.where(components[None, :, :], 1j*np.sign(unique)[:, None, :], 1.), axis=2)
    return flat, phase, inverse.reshape(-1, 3)


def _triple(moments, table, n):
    index, phase, inv = table
    coeff = np.take(moments.reshape(len(moments), -1), index, axis=1)
    rho = (coeff*phase).sum(2)[:, inv]
    return (rho.prod(2).real - (np.abs(rho)**2).sum(2) + 2*n).mean(1)/n**1.5


def _cubic_triads():
    """Charge triples in two low cubic shells, modulo permutations and inversion."""
    groups = {}
    for name, v in (("466", [[2, 0, 0], [-1, 2, 1], [-1, -2, -1]]),
                    ("888", [[2, 2, 0], [-2, 0, 2], [0, -2, -2]])):
        orbit = set()
        for order in permutations(range(3)):
            for signs in product((-1, 1), repeat=3):
                tri = np.asarray(v)[:, order]*signs
                orbit.add(min(tuple(sorted(map(tuple, p))) for p in (tri, -tri)))
        groups["cubic_charge_"+name] = np.array(sorted(orbit))
    return groups


class BandProbe:
    """Fixed profiles with a held-out split by chain. Bounded working memory."""

    def __init__(self, cell):
        self.cell = cell
        self.reason = None
        self.count = 0
        self.total = None
        self.energy_origin = None
        if (cell.dim not in (2, 3) or cell.n < 3 or cell.n > 256 or
                not np.array_equal(cell.A, np.eye(cell.dim)*cell.A[0, 0])):
            self.reason = "requires a square or simple cubic cell with 3 to 256 electrons"
            return
        try:
            self._setup()
        except Exception as exc:
            self.reason = type(exc).__name__

    def _setup(self):
        from .heg_diagnostics import square_triads
        c = self.cell
        self.size, self.centers, self.weight = _weights(c.dim)
        self.mixed = bool(c.n_up and c.n_dn)
        self.channels = ("same", "opposite") if self.mixed else ("charge",)
        self.names = [f"{kind}_h{j/2:g}" for kind in self.channels for j in self.centers]
        if c.dim == 2:
            self.triads = square_triads(c, offsets=(-2, 2))
        else:
            self.triads = {k: v @ c.B for k, v in _cubic_triads().items()}
        self.names += list(self.triads)
        self.tables = [_triple_table(k, c, self.size) for k in self.triads.values()]

    def features(self, pos):
        from .heg_diagnostics import _distinct_three
        c = self.cell
        z = pos.reshape(-1, c.n, c.dim)
        angle = z*(2*np.pi/c.A[0, 0])
        if self.mixed:
            up = _moments(angle[:, :c.n_up], self.size)
            down = _moments(angle[:, c.n_up:], self.size)
            density = up+down
            grids = (up*up+down*down, 2*up*down)
        else:
            density = _moments(angle, self.size)
            grids = (density**2,)
        cols = [(v.reshape(len(v), -1) @ self.weight)/c.n for v in grids]
        cols += [_distinct_three(z, k) if tab is None else _triple(density, tab, c.n)
                 for k, tab in zip(self.triads.values(), self.tables)]
        return np.column_stack(cols)

    def add(self, positions, energies):
        if self.reason is not None:
            return
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                self._update(np.asarray(positions), np.asarray(energies))
        except Exception as exc:
            # Never emit a partial summary as if all positions were processed.
            self.reason = type(exc).__name__
            # A failure can occur after allocation or during an in-place
            # sum. A disabled probe will never consume these values again.
            self.total = self.energy_origin = None
            self.count = 0

    def _update(self, x, e):
        if (x.ndim != 3 or x.shape[-1] != self.cell.n*self.cell.dim or e.shape != x.shape[:2]
                or not np.isfinite(e).all() or not np.isfinite(x).all()):
            raise ValueError("bad block")
        nc, nd = e.shape
        if self.total is None:
            self.total = np.zeros((nc, 1+3*len(self.names)))
            self.energy_origin = e.real[0, 0]
        if self.total.shape[0] != nc:
            raise ValueError("different chain count")
        y = (e.real-self.energy_origin)*(1e6/self.cell.n)
        rows = x.reshape(nc*nd, -1)
        size = max(1, min(128, 4096//self.cell.n))
        f = np.concatenate([self.features(rows[i:i+size]) for i in range(0,len(rows),size)])
        f = f.reshape(nc, nd, -1)
        self.total += np.column_stack((y.sum(1), f.sum(1), (f*f).sum(1),
                                       (f*y[..., None]).sum(1)))
        self.count += nd

    def report(self):
        if self.reason is not None:
            return {"unavailable": self.reason}
        if self.total is None or len(self.total) < 4 or len(self.total)//2*self.count < 32:
            return {"unavailable": "need at least four chains and 32 training positions"}
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                return self._report()
        except Exception as exc:
            return {"unavailable": type(exc).__name__}

    def _report(self):
        n = len(self.total)
        split = n//2
        values = self.total/self.count
        y = values[:, :1]
        f, f2, fy = np.split(values[:, 1:], 3, axis=1)
        scale = np.sqrt(np.maximum(0., f2[:split].mean(0)-f[:split].mean(0)**2))
        output = {}
        for name, part in (("train", slice(None,split)), ("test", slice(split,None))):
            a, b = f[part], y[part]
            ma, mb = a.mean(0), b.mean()
            by_chain = 2*(fy[part]-ma*b-a*mb+ma*mb)
            by_chain = np.divide(by_chain, scale, out=np.zeros_like(by_chain), where=scale>1e-12)
            se = by_chain.std(axis=0, ddof=1)/np.sqrt(len(by_chain))
            for label, slope, err, sd in zip(self.names, by_chain.mean(0), se, scale):
                if sd > 1e-12:
                    output.setdefault(label, {}).update({name:float(slope), name+"_chain_se":float(err)})
        return dict(diagnostic_only=True, train_chains=split, test_chains=n-split, draws_per_chain=self.count,
                    units="microhartree/electron per training SD of log amplitude",
                    h_unit_inverse_bohr=2*np.pi/self.cell.A[0,0], gradients=output)
