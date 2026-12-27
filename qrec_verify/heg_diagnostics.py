"""Non-scoring HEG diagnostics on positions already retained by the scorer.

Units for kinetic discrepancies and local energies are microhartree per
electron. No diagnostic below estimates a ground-state energy or changes the
samples, the measurement uncertainty, or a gate.
"""
from itertools import product

import numpy as np

RMS_ALERT = 0.25
REPLAY_ALERT = 0.05
MAX_FOLLOWUP = 8


def _summary(delta):
    a = np.abs(delta)
    peak = float(a.max())
    return dict(n=len(a), rms=peak * float(np.sqrt(np.mean((a / peak)**2))) if peak else 0.,
                mean_real=float(delta.real.mean()), max_abs=peak, p95=float(np.percentile(a, 95)))


def closest_pairs(cell, x):
    """Shortest pair distances for QMBL's orthogonal and primitive cells."""
    if cell.n < 2:
        return None
    a, ai = cell.A, np.linalg.inv(cell.A)
    i, j = np.triu_indices(cell.n, 1)
    rect = np.all(a == np.diag(np.diag(a)))
    # Scalar wrapping is exact for rectangles. For triangular, fcc and bcc
    # also check the neighboring images of the wrapped displacement.
    shifts = [] if rect else [np.array(t) @ a for t in product((-1, 0, 1), repeat=cell.dim) if any(t)]
    def minimum(r):
        f = (r[:, i] - r[:, j]) @ ai
        d = (f - np.rint(f)) @ a
        def dist2(y):
            return np.einsum('...i,...i->...', y, y).min(1)
        best = dist2(d)
        for shift in shifts:
            best = np.minimum(best, dist2(d + shift))
        return np.sqrt(best)
    block = max(1, 65536 // len(i))
    r = x.reshape(len(x), cell.n, cell.dim)
    return np.concatenate([minimum(r[k:k+block]) for k in range(0, len(x), block)])


def kinetic_report(cell, x, logabs, recorded, fresh, independent, *, followup=None):
    """Compare the original and both recomputed kinetic vectors point by point."""
    x = np.asarray(x)
    logabs, recorded, fresh, independent = map(np.asarray, (logabs, recorded, fresh, independent))
    if (not len(x) or x.shape != (len(x), cell.n * cell.dim) or
            any(y.shape != (len(x),) for y in (logabs, recorded, fresh, independent)) or
            not all(np.isfinite(y).all() for y in (x, logabs, recorded, fresh, independent))):
        raise ValueError("invalid or nonfinite diagnostic data")
    scale = 1e6 / cell.n
    delta = dict(fresh_vs_independent=(fresh-independent)*scale,
                 recorded_vs_independent=(recorded-independent)*scale,
                 recorded_vs_fresh=(recorded-fresh)*scale)
    limits = {k: REPLAY_ALERT if k == "recorded_vs_fresh" else RMS_ALERT for k in delta}
    stats = {k: _summary(d) for k, d in delta.items()}
    strata = {}
    for name, v in (("closest_pair_bohr", closest_pairs(cell, x)), ("logabs", logabs)):
        if v is None:
            continue
        mid = float(np.median(v))
        # Never give identical values different labels. An empty side is explicit.
        strata[name] = {"median": mid}
        for label, mask in (("low", v <= mid), ("high", v > mid)):
            strata[name][label] = {k: _summary(d[mask]) for k, d in delta.items()} if mask.any() else None
    alerts = [k for k in delta if stats[k]["rms"] > limits[k] or stats[k]["max_abs"] > 4*limits[k]]
    out = dict(units="microhartree/electron", comparisons=stats, strata=strata,
               rms_alert=limits, peak_multiplier=4, alerts=alerts, followup={"n": 0})
    if alerts and followup is not None:
        # Bound extra work by count, never draw a replacement sample. The
        # deliberately biased subset cannot be used to adjust the score.
        severity = np.maximum.reduce([np.abs(delta[k])/limits[k] for k in alerts])
        ids = np.argsort(-severity, kind="stable")[:MAX_FOLLOWUP]
        item = out["followup"] = dict(n=len(ids), indices=ids.tolist(), method="fdpsi_2h")
        try:
            other = np.asarray(followup(x[ids]))
            if other.shape != ids.shape or not np.isfinite(other).all():
                raise ValueError("invalid follow-up")
            item["comparisons"] = {name: _summary((t[ids]-other)*scale) for name, t in
                                   (("recorded", recorded), ("fresh", fresh), ("independent", independent))}
        except Exception as exc:
            item["unavailable"] = type(exc).__name__
    return out


def fd_followup(lp, x, h, chunk):
    """Central differences of psi at twice the original step. No new AD trace."""
    # Use the sampler's compiled logpsi at bounded batch sizes. Match complex
    # phases, and keep cancellation local to each coordinate.
    ans = []
    for i in range(0, len(x), chunk):
        y = x[i:i+chunk]
        base = np.asarray(lp(y))
        trace = np.zeros(len(y), dtype=complex)
        for j in range(y.shape[1]):
            step = np.zeros_like(y)
            step[:, j] = 2*h
            trace += np.expm1(np.asarray(lp(y+step))-base) + np.expm1(np.asarray(lp(y-step))-base)
        ans.append(-.5*trace/(2*h)**2)
    return np.concatenate(ans)


def reciprocal_shells(cell, count=4):
    """First full reciprocal shells, keeping one vector per +/- pair."""
    # For the supported lattices a cube of radius count contains every
    # integer vector in these shells (including elongated rectangles).
    h = np.array([a for a in product(range(-count, count+1), repeat=cell.dim)
                  if a > (0,)*cell.dim])
    k = h @ cell.B
    k2 = (k*k).sum(1)
    keys = np.round(k2/k2.min(), 10)
    return [k[keys == v] for v in np.unique(keys)[:count]]


def _shell_count(cell):
    # On the square 21-electron and cubic 14-electron entries this reaches
    # squared shell numbers 40 and 14. Bound the width on larger instances.
    return 20 if cell.dim == 2 else 13


def square_triads(cell, *, offsets=(-1, 0, 1)):
    """Near-equilateral closed triples on the square grid, averaged over all orientations.

    For pairs of reciprocal integer vectors the absolute determinant is the
    number of primitive cells of the corresponding modulation in the box.
    Compare N and N +/- 1 without selecting a wavevector from measured energies.
    """
    if cell.dim != 2 or cell.n < 3 or not np.array_equal(cell.A, np.eye(2)*cell.A[0, 0]):
        return {}
    m = int(np.ceil(np.sqrt(2*(cell.n+1))))
    h = np.array(list(product(range(-m, m+1), repeat=2)))
    h2 = (h*h).sum(1)
    vectors = h[(h2 >= (cell.n-1)/2) & (h2 <= 2*(cell.n+1))]
    # Keep only unordered triples and one of each pair of conjugates.
    candidates = {}
    for v in vectors:
        if v[0] >= 0:
            continue
        area = np.abs(v[0]*vectors[:,1] - v[1]*vectors[:,0])
        for w in vectors[np.isin(area-cell.n, offsets)]:
            t = -v-w
            if not (cell.n-1)/2 <= t @ t <= 2*(cell.n+1):
                continue
            if not tuple(v) < tuple(w) < tuple(t) or tuple(v) >= tuple(-t):
                continue
            a = int(abs(v[0]*w[1]-v[1]*w[0]))
            sides = tuple(sorted(int(q @ q) for q in (v,w,t)))
            candidates.setdefault((a,sides), []).append((v,w,t))
    result = {}
    for offset in offsets:
        a = cell.n + offset
        if a <= 0:
            continue
        choices = [s for area,s in candidates if area == a]
        if choices:
            target = 2*a/np.sqrt(3)
            sides = min(choices, key=lambda s: (sum((q-target)**2 for q in s), s))
            name = "triad_" + "_".join(map(str, (a,*sides)))
            result[name] = np.asarray(candidates[a,sides]) @ cell.B
    return result


def _distinct_three(z, k):
    # Inclusion-exclusion removes every term with a repeated particle index.
    phi = z @ k.reshape(-1, z.shape[2]).T
    rho = np.exp(1j*phi).sum(1).reshape(len(z), -1, 3)
    return (rho.prod(2).real - (np.abs(rho)**2).sum(2) + 2*z.shape[1]).mean(1)/z.shape[1]**1.5


def features(cell, samples):
    """Charge and spin structure factors, then the shortest pair in units of rs."""
    n = cell.n
    r = samples.reshape(-1, n, cell.dim)
    shells = reciprocal_shells(cell, _shell_count(cell))
    spins = np.where(np.arange(n) < cell.n_up, 1., -1.)
    mixed = bool(cell.n_up and cell.n_dn)
    names = [f"charge_{i+1}" for i in range(len(shells))]
    if mixed:
        names += [f"spin_{i+1}" for i in range(len(shells))]
    if n > 1:
        names.append("closest_pair_rs")
    triads = square_triads(cell)
    names.extend(triads)
    blocks = []
    for start in range(0, len(r), 64):
        z = r[start:start+64]
        charge, spin = [], []
        for k in shells:
            phi = np.exp(1j * (z @ k.T))
            def power(a):
                return (np.abs(a.sum(1))**2).mean(1)/n
            charge.append(power(phi))
            if mixed:
                spin.append(power(spins[None, :, None] * phi))
        dist = [] if n == 1 else [closest_pairs(cell, z)/cell.rs]
        blocks.append(np.column_stack(charge + spin + dist + [_distinct_three(z, k) for k in triads.values()]))
    return names, np.concatenate(blocks)


def residual_report(cell, samples, e_loc):
    """Predict local-energy fluctuations out of sample. Hold out whole chains."""
    samples, e_loc = np.asarray(samples), np.asarray(e_loc)
    if (samples.ndim != 3 or samples.shape[-1] != cell.n*cell.dim or e_loc.shape != samples.shape[:2]
            or not np.isfinite(samples).all() or not np.isfinite(e_loc).all()):
        raise ValueError("invalid residual inputs")
    chains, draws = e_loc.shape
    cut = (chains//2)*draws
    if chains < 4 or cut < 32:
        return {"unavailable": "need at least four chains and 32 training configurations"}
    names, X = features(cell, samples)
    y = e_loc.real.ravel()*(1e6/cell.n)
    y = y - y[:cut].mean()
    X = X - X[:cut].mean(0)
    scale = X[:cut].std(0)
    X = np.divide(X, scale, out=np.zeros_like(X), where=scale > 1e-12)
    denom = y[cut:] @ y[cut:]
    if denom <= np.finfo(float).eps * len(y[cut:]):
        return {"unavailable": "constant local energy"}
    groups = {}
    low = {f"{kind}_{j}" for kind in ("charge", "spin") for j in range(1,5)}
    for group, prefix in (("charge", ("charge_",)), ("charge_spin", ("charge_", "spin_")),
                          ("all", ("charge_", "spin_", "closest_")),
                          ("extended", ("charge_", "spin_", "closest_")),
                          ("with_triads", ("charge_", "spin_", "closest_", "triad_"))):
        cols = [i for i, name in enumerate(names) if name.startswith(prefix)]
        if group == "charge_spin" and not any(name.startswith("spin_") for name in names):
            continue
        if group == "with_triads" and not any(name.startswith("triad_") for name in names):
            continue
        if group not in ("extended", "with_triads"):
            cols = [i for i in cols if names[i] in low or names[i] == "closest_pair_rs"]
        if len(cols) >= cut:
            groups[group] = {"unavailable": "too few training samples"}
            continue
        z = X[:, cols]
        coef, _, rank, _ = np.linalg.lstsq(z[:cut], y[:cut], rcond=1e-9)
        err = y[cut:] - z[cut:] @ coef
        groups[group] = dict(heldout_r2=float(1.-(err @ err)/denom), rank=int(rank))
    def gradient(z, e):
        products = 2*(z-z.mean(0)) * (e-e.mean())[:, None]
        by_chain = products.reshape(-1, draws, len(names)).mean(1)
        return by_chain.mean(0), by_chain.std(0, ddof=1)/np.sqrt(len(by_chain))
    (train, se1), (test, se2) = gradient(X[:cut], y[:cut]), gradient(X[cut:], y[cut:])
    return dict(train_chains=chains//2, test_chains=chains-chains//2, draws_per_chain=draws,
                baseline="training mean", models=groups,
                shell_k2=[float(k[0] @ k[0]) for k in reciprocal_shells(cell, _shell_count(cell))],
                gradient_units="microhartree/electron per training SD of log amplitude",
                gradients={name: dict(train=float(g), test=float(h), train_chain_se=float(s), test_chain_se=float(t))
                           for name, g, h, s, t in zip(names, train, test, se1, se2)})


def diagnose(cell, ser, captured, methods, chunk, *, residuals=False):
    """Run last, after all measurements and gates. Failures are visible advisories."""
    from .continuum import fd_step, spread_pick
    from .molecule import KINETIC_PATHS_SAMPLES
    result = dict(diagnostic_only=True, methods=list(methods))
    def pick(key):
        return spread_pick(ser[key], KINETIC_PATHS_SAMPLES)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            result["kinetic"] = kinetic_report(
                cell, pick("compression_samples"), pick("compression_logabs")[:, 0],
                pick("compression_t_lap")[:, 0], captured["fresh"], captured["independent"],
                followup=lambda x: fd_followup(ser["logpsi"], x, fd_step(cell), chunk))
        except Exception as exc:
            result["kinetic"] = {"unavailable": type(exc).__name__, "alerts": ["diagnostic_unavailable"]}
        if residuals:
            try:
                result["residuals"] = residual_report(cell, ser["compression_samples"], ser["compression_e"][..., 0])
            except Exception as exc:
                result["residuals"] = {"unavailable": type(exc).__name__}
    return result
