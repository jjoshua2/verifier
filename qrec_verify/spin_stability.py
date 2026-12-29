"""Post-measurement tail sensitivity. No stopping, sample selection or changes to scores."""
import math
import numpy as np


def concentration(x):
    """Fractions of the centered sum of squares. Scale first to avoid overflow."""
    scale = float(np.abs(x).max())
    empty = dict(draw_share=None, chain_share=None, chain=None, draw=None,
                 max_variance_chain=None)
    if scale == 0 or x.min() == x.max():
        return empty
    residual = x / scale
    residual -= residual.mean()
    np.square(residual, out=residual)
    by_chain = residual.sum(axis=1)
    total = float(by_chain.sum())
    if not total:
        return empty
    i, j = np.unravel_index(residual.argmax(), residual.shape)
    return dict(draw_share=float(residual[i, j] / total),
                chain_share=float(by_chain.max() / total),
                chain=int(i), draw=int(j + 1), max_variance_chain=int(by_chain.argmax()))


def _fits(x):
    """The gate's two k choices. Tied tops or nonpositive thresholds are unresolved."""
    n = x.size
    ks = {"sqrt": math.isqrt(n)}
    if n >= 50000:
        ks["pct0p1"] = n // 1000
    y = np.abs(x.ravel() - np.median(x))
    y.partition([n - k - 1 for k in ks.values()])
    fits = {}
    for name, k in ks.items():
        ref = y[-k-1]
        if ref > 0 and y[-k:].max() > ref:
            gap = np.mean(np.log(y[-k:]) - np.log(ref))
            if np.isfinite(gap) and gap > 0:
                fits[name] = float(1. / gap)
    return fits


def assess(x):
    """Stress Hill fits by splitting whole chains, retaining both halves of each split.

    Repeated splits overlap and are dependent. These are sensitivity summaries,
    not confidence levels or probabilities of infinite variance.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite, nonempty spin histories in chain order")
    m, n = x.shape
    weights = concentration(x)
    alerts = []
    if x.size >= 4096 and weights["draw_share"] is not None:
        if weights["draw_share"] >= 0.05:
            alerts.append("draw_dominates_variance")
        if weights["chain_share"] >= max(.1, 4 / m):
            alerts.append("chain_dominates_variance")
    out = dict(samples=x.size, chains=m, steps=n, concentration=weights, warnings=alerts)
    if m < 16 or (m // 2) * n < 4096:
        out.update(partitions=0, reason="need at least 16 chains and 4096 draws in each half")
        return out
    # The RNG is local. Only row membership changes. Temporal order within
    # each chain and the actual measurement arrays are left intact.
    seed = 204711
    rng = np.random.default_rng(seed)
    fits = []
    for _ in range(16):
        perm = rng.permutation(m)
        for group in (perm[:m//2], perm[m//2:]):
            fits.append(_fits(x[group]))
    out.update(seed=seed, partitions=16, pools=len(fits), half_sizes=[m//2*n, (m-m//2)*n])
    # Do not mix two different k rules if only one side of an odd split
    # has enough draws for the 0.1 percent fit.
    names = ["sqrt"] + (["pct0p1"] if (m//2) * n >= 50000 else [])
    rows = {}
    for name in names:
        a = [r[name] for r in fits if name in r]
        row = dict(valid=len(a), unresolved=len(fits)-len(a), below_two=sum(v < 2 for v in a))
        if a:
            row.update(zip(("p10", "median", "p90"), map(float, np.quantile(a, [.1, .5, .9]))))
        if row["unresolved"] >= 8:
            alerts.append(name + "_split_unresolved")
        if row["below_two"] >= 8:
            alerts.append(name + "_split_below_2")
        rows[name] = row
    out["hill"] = rows
    return out


def read_trace(report):
    """Load a local trace next to its report. Hashes detect mix-ups, not forged data."""
    import hashlib
    import json
    from pathlib import Path

    meta = json.loads(Path(report).read_text())
    info = meta.get("trace")
    if not info or not meta.get("blocks"):
        raise ValueError("report has no recorded trace")
    # Use the sibling file even when an archive moved to a new directory.
    with Path(str(report) + ".trace.npz").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("trace digest mismatch")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            trace = {k: z[k] for k in ("energy", "x", "logpsi", "chain", "step")}
            if "divisor" in z:
                div = float(z["divisor"].item())
                if not math.isfinite(div) or div <= 0:
                    raise ValueError("invalid per-site divisor")
                total = z["total"] if "total" in z else trace["energy"] * div
                if not np.array_equal(total / div, trace["energy"]):
                    raise ValueError("inconsistent per-site trace")
                trace.update(total=total, divisor=div)
            identity = json.loads(z["identity"].item())
            keys = ("instance_sha256", "state_file_sha256", "checkpoint_sha256", "entry_point", "framework")
            if (identity != {k: meta["provenance"].get(k) for k in keys}
                    or z["seed"].item() != meta["seed"]):
                raise ValueError("trace state or seed mismatch")
    y, spin = trace["energy"], trace["x"]
    blocks = meta["blocks"]
    count = 2 * len(blocks)
    if (y.shape != (meta["chains"], blocks[-1]["steps"]) or y.size != info["samples"]
            or y.dtype.kind != "f" or not np.isfinite(y).all()
            or spin.ndim != 2 or len(spin) != count or not spin.shape[1] or not np.isin(spin, (-1, 1)).all()
            or trace["logpsi"].shape != (count,) or not np.isfinite(trace["logpsi"]).all()
            or any(trace[k].shape != (count,) or trace[k].dtype.kind not in "iu" for k in ("chain", "step"))):
        raise ValueError("invalid trace contents")
    start = 0
    for i, b in enumerate(blocks):
        end = b["steps"]
        if not start < end <= y.shape[1] or b["samples"] != end * len(y):
            raise ValueError("invalid trace block length")
        new = y[:, start:end]
        a, j = np.unravel_index(np.abs(new - np.median(new)).argmax(), new.shape)
        if (trace["chain"][2*i:2*i+2].tolist() != [a, 0]
                or trace["step"][2*i:2*i+2].tolist() != [start + j, start]):
            raise ValueError("trace configuration indices disagree with recorded energies")
        start = end
    return trace


def verify_trace(report, card):
    """Check the passive trace against the associated score. Return the exact series."""
    import json
    from pathlib import Path
    from .stats import diagnose

    meta = json.loads(Path(report).read_text())
    trace = read_trace(report)
    y = trace["energy"]
    if (meta["provenance"] != card["research"] or meta["seed"] != card["seed"]
            or meta["variant"] != card["variant"] or meta["instance_id"] != card["instance_id"]
            or y.shape != (card["n_chains"], card["n_steps"]) or y.size != card["n_samples"]):
        raise ValueError("trace and score identify different measurements")
    divisor = trace.get("divisor", 1.)
    diag = diagnose(trace.get("total", y), per_site_divisor=divisor)
    if (not math.isclose(diag.mean / divisor, card["energy_per_site"], rel_tol=1e-12, abs_tol=1e-14)
            or not math.isclose(diag.sigma / divisor, card["sigma_per_site"],
                                rel_tol=1e-8, abs_tol=1e-14)):
        raise ValueError("trace disagrees with score mean or standard error")
    return trace


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Replay spin tail sensitivity from a local diagnostic report")
    parser.add_argument("report")
    args = parser.parse_args()
    print(json.dumps(assess(read_trace(args.report)["energy"]), indent=2, allow_nan=False))
