"""Compiled CPU kernels for some electron-gas state forms, used by default (score --plain turns them off).

A kernel evaluates one state form in C++: log|psi|, its sign, the two parts of the kinetic energy and the Ewald energy.
The sampler keeps its protocol and its random numbers: JAX draws the same proposals and uniform numbers from the same
keys, only their evaluation is compiled. The packaged state stays the reference. It answers every gate, and
continuum.collect and continuum.evaluate compare the kernel with it in every run (Check below). Before the first move, or
in a block, a mismatch makes the run go on with the ordinary code. In the closing gate it fails the run.
The scorecard is labelled accelerated and never counts as a standard measurement.

A state form is recognised by the names and shapes of its numbers and by its instance. Everything else is refused, and
nothing of the submitted code is imported here. Names and shapes do not prove that a state is of the form: the
comparison with the packaged state does."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
FLAGS = ("-O3", "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fno-finite-math-only", "-fopenmp",
         "-shared", "-fPIC", "-std=c++17", "-DREAL=double")
# log|psi| and the phase: absolute. Energies: atol + rtol * |reference|, in hartree per cell. As compare-evaluators.
TOL = dict(logpsi=1e-7, atol=1e-7, rtol=1e-7)
START_RTOL = 1e-6           # the first configurations are uniform random: crowded, with huge energies
# A sample can lie within 1e-6 bohr of a zero of a determinant while psi itself is not small (the pair motion of pair2d
# puts another term there). Both codes then lose digits in the kinetic energy. One row in a hundred, or a single one, may
# differ by up to LOOSE * max(1, |reference|). kinetic_paths bounds the mean of the recorded energies separately.
LOOSE, SPARE = 1e-3, 100
FEWEST = 16         # electrons. Below, the ordinary code needs less than an hour a run and its pair can be verified
CHECK_ROWS = dict(start=2, first=8)
_built = {}


class Unsupported(ValueError):
    """No kernel covers this state."""


def pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def numbers(variables) -> dict:
    """The arrays of a state given as a flat dictionary, however the loader wrapped them."""
    tree = variables
    while isinstance(tree, dict) and len(tree) == 1 and next(iter(tree)) in ("params", "tree"):
        tree = next(iter(tree.values()))
    if not isinstance(tree, dict) or not tree or any(isinstance(v, (dict, list, tuple)) for v in tree.values()):
        raise Unsupported("the state is not a flat dictionary of arrays")
    out = {str(k): np.asarray(v) for k, v in tree.items()}
    if any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in out.values()):
        raise Unsupported("the numbers of the state must be real and finite")
    return {k: np.array(v, dtype=np.float64, order="C") for k, v in out.items()}


def cpu_flags() -> set:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def available() -> str | None:
    """Why no kernel can run on this machine, or None."""
    if platform.machine() != "x86_64" or not {"avx512f", "avx512dq", "avx512bw", "avx512vl"} <= cpu_flags():
        return "the compiled kernels need a CPU with AVX-512"
    try:
        subprocess.run(["g++", "--version"], capture_output=True, check=True)
    except (OSError, subprocess.SubprocessError):
        return "the compiled kernels need g++"
    return None


def build(sources, link=()):
    """Compile into a private temporary directory and load it. The first of the sources is compiled, the rest are headers."""
    sources = [HERE / s for s in sources]
    if sources[0] not in _built:
        why = available()
        if why:
            raise Unsupported(why)
        os.environ.setdefault("OMP_WAIT_POLICY", "passive")
        with tempfile.TemporaryDirectory(prefix="qrec-kernel-") as tmp:
            out = os.path.join(tmp, "kernel.so")
            r = subprocess.run(["g++", *FLAGS, str(sources[0]), "-o", out, *link, "-lmvec", "-lm"],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("the kernel did not compile: " + r.stderr[-2000:])
            _built[sources[0]] = ctypes.CDLL(out)
    return _built[sources[0]]


def digest(sources) -> str:
    h = hashlib.sha256()
    for s in sources:
        h.update(str(s).encode() + b"\0" + (HERE / s).read_bytes())
    return h.hexdigest()


class Kernel:
    """One state in compiled code. Subclasses give name, form, origin, sources, logpsi and energy."""
    name = form = origin = ""
    sources = ()

    def logpsi(self, x):
        """sign, log|psi| of the configurations x (batch, n * dim), bohr"""
        raise NotImplementedError

    def energy(self, x):
        """total energy, -1/2 (lap + |grad|^2) log|psi|, 1/2 |grad log|psi||^2 in hartree per cell, log|psi|"""
        raise NotImplementedError

    def moves(self, x, la, step, draws, one):
        """Metropolis moves with the given draws. draws, one=False: displacements (moves, chains, n * dim) in steps and
        log uniforms (moves, chains). one=True: electrons (moves, chains), displacements (moves, chains, dim), log uniforms.
        Returns x, la and the number of accepted moves of each chain."""
        n, dim, A, Ainv = self.cell.n, self.cell.dim, self.cell.A, np.linalg.inv(self.cell.A)
        x, la, accepted = np.array(x), np.array(la), np.zeros(len(x), dtype=int)
        rows = np.arange(len(x))
        for t in range(len(draws[-1])):
            y = x.reshape(-1, n, dim).copy()
            if one:
                y[rows, draws[0][t]] += step * draws[1][t]
            else:
                y += step * draws[0][t].reshape(y.shape)
            f = y @ Ainv
            y = ((f - np.floor(f)) @ A).reshape(x.shape)
            lb = self.logpsi(y)[1]
            with np.errstate(invalid="ignore"):
                ok = draws[-1][t] < 2 * (lb - la)
            x[ok], la[ok] = y[ok], lb[ok]
            accepted += ok
        return x, la, accepted

    def describe(self):
        return dict(name=self.name, form=self.form, origin=self.origin, sources_sha256=digest(self.sources),
                    flags=" ".join(FLAGS))


def select(inst: dict, variables) -> Kernel:
    """The kernel for this state, or Unsupported with the reason of every kernel."""
    from . import capped3d, pair2d
    p, why = numbers(variables), []
    for module in (capped3d, pair2d):
        reason = module.refuse(inst, p)
        if reason is None:
            return module.make(inst, p)
        why.append(f"{module.NAME}: {reason}")
    raise Unsupported("no compiled kernel covers this state (" + "; ".join(why) + ")")


def automatic(inst: dict, variables, refresh_burnin=False):
    """(kernel, None), or (None, why the ordinary code should run)"""
    import jax
    if jax.default_backend() != "cpu":
        return None, f"the run is on a {jax.default_backend()}, the kernels are for the CPU"
    n = int(inst["n_sites"])
    if n < FEWEST:
        return None, f"with {n} electrons the ordinary code is quick, and its pair can be verified"
    if refresh_burnin:
        return None, "the burn-in redraw has no compiled version"
    try:
        return select(inst, variables), None
    except (Unsupported, RuntimeError, OSError) as exc:        # OSError: a compiled file that does not load here
        return None, str(exc)


def make_draws(n_chains, n, dim, moves):
    """(key, count) -> the draws of continuum's `count` Metropolis moves for this key, bit for bit."""
    import functools

    import jax
    import jax.numpy as jnp

    def one_move(key):
        k1, k2 = jax.random.split(key)
        ka, kb = jax.random.split(k1)                           # molecule._displacement
        z = jax.random.normal(ka, (n_chains, n * dim))
        u = jnp.log(jax.random.uniform(k2, (n_chains,)))
        if moves == "all":
            return z, u
        i = jax.random.randint(kb, (n_chains,), 0, n)
        return i.astype(jnp.int32), z.reshape(n_chains, n, dim)[jnp.arange(n_chains), i], u

    @functools.partial(jax.jit, static_argnums=2)
    def part(keys, start, count):
        return jax.lax.map(one_move, jax.lax.dynamic_slice_in_dim(keys, start, count))

    def draws(key, count, most=64):
        keys = jax.random.split(key, count)
        for start in range(0, count, most):
            yield tuple(np.asarray(a) for a in part(keys, start, min(most, count - start)))
    return draws


class Check:
    """The comparison of a kernel with the packaged state. Every row that was compared counts, the worst one is kept."""

    def __init__(self, kernel, logpsi, parts):
        self.kernel, self.lp, self.parts = kernel, logpsi, parts
        self.worst, self.rows, self.spared, self.problem = {}, {}, {}, None

    def _note(self, name, error, limit, loose=None):
        error, limit = np.abs(np.asarray(error)), np.broadcast_to(limit, np.shape(error))
        bad = ~(error <= limit)                                 # not finite counts as bad
        if loose is not None and 0 < bad.sum() <= max(1, len(bad) // SPARE) < len(bad):
            self.spared[name] = self.spared.get(name, 0) + int(bad.sum())
            bad = ~(error <= np.maximum(limit, loose))
        i = int(np.argmax(np.where(np.isfinite(error), error, np.inf)))
        self.rows[name] = self.rows.get(name, 0) + len(error)
        self.worst[name] = max(self.worst.get(name, 0.0), float(error[i]) if np.isfinite(error[i]) else float("inf"))
        if bad.any() and self.problem is None:
            i = int(np.flatnonzero(bad)[0])
            self.problem = f"{name} differs from the packaged state by {error[i]:.3e} (limit {limit[i]:.1e})"
        return not bad.any()

    def amplitudes(self, x, reference=None):
        """log|psi| and the phase; reference: the packaged log psi of the rows if it is known"""
        ref = np.asarray(self.lp(x)) if reference is None else np.asarray(reference)
        sign, la = self.kernel.logpsi(x)
        phase = np.angle(np.exp(1j * (np.where(sign < 0, np.pi, 0.0) - np.imag(ref))))
        return self._note("log_abs", la - np.real(ref), TOL["logpsi"]) & self._note("phase", phase, TOL["logpsi"])

    def energies(self, x, chunk, rtol=TOL["rtol"]):
        ref = [self.parts(x[i:i + chunk]) for i in range(0, len(x), chunk)]
        ok = True
        for name, got, j in zip(("energy", "t_lap", "t_grad"), self.kernel.energy(x)[:3], range(3)):
            r = np.concatenate([np.asarray(a[j]) for a in ref])
            ok &= self._note(name, got - r, TOL["atol"] + rtol * np.abs(r), LOOSE * np.maximum(1, np.abs(r)))
        return ok

    def recorded(self, t_lap, reference):
        """Kinetic energies that entered the average against the packaged state's, taken again at the end"""
        r = np.asarray(reference)
        return self._note("recorded_t_lap", np.asarray(t_lap) - r, TOL["atol"] + TOL["rtol"] * np.abs(r),
                          LOOSE * np.maximum(1, np.abs(r)))

    def report(self):
        return dict(worst=self.worst, rows=self.rows, spared=self.spared, tolerances=TOL, loose=LOOSE, start_rtol=START_RTOL,
                    problem=self.problem, **{"pass": self.problem is None})
