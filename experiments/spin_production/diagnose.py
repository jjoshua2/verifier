"""Diagnose 256-chain square-196 trajectories. No scorecard or pair."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qrec_verify import measure as metrics, spin_stability, stats
from controls import solver


def observables(x):
    a = x.reshape(*x.shape[:2], 14, 14).astype(float)
    i, j = np.indices((14, 14))

    def corr(dx, dy):
        return np.mean(a * np.roll(a, (dx, dy), axis=(-2, -1)), axis=(-2, -1))

    def m2(pattern):
        return np.mean(a * (-1.)**pattern, axis=(-2, -1))**2

    return dict(nn=(corr(1, 0)+corr(0, 1))/2,
                diagonal=(corr(1, 1)+corr(1, -1))/2,
                neel=m2(i+j), stripe=m2(i)+m2(j), stripe_difference=m2(i)-m2(j))


def summary(x):
    return dict(mean=float(x.mean()), minimum=float(x.min()), maximum=float(x.max()),
                **stats.sigma_estimates(x), **stats.ess(x), **stats.rhat(x),
                lag_one=float(np.corrcoef(x[:, 1:].ravel(), x[:, :-1].ravel())[0, 1]),
                halves_z=stats.halves_z(x))


def groups(x):
    # Group all chains sharing a pilot ladder. This also keeps all four
    # configurations from a given archived physical chain together.
    return x.reshape(-1, 16, x.shape[1]).mean(axis=(0, 2))


def short_windows(x):
    # For scale only. Adjacent stretches of an archived chain are dependent.
    return [summary(y.reshape(256, 32)) for y in np.split(x, 3, axis=1)]


def contrast(x, y):
    a, b = summary(x), summary(y)
    cluster_se = groups(x).std(ddof=1) / 4
    se = np.hypot(max(cluster_se, a["sigma"]), b["sigma"])
    return dict(hybrid=a, archived=b, hybrid_cluster_se=cluster_se,
                difference=a["mean"]-b["mean"], combined_se=se,
                archived_window_rhat=[s["rhat"] for s in short_windows(y)],
                difference_in_se=(a["mean"]-b["mean"])/se)


def analyze(samples, measured, heldout):
    x, lp, initial = samples["rows"], samples["lp"], samples["initial"]
    assert x.shape == (256, 32, 196) and lp.shape == measured.shape[:2] == x.shape[:2]
    errors = np.abs(measured[:, :, 0]*2 - lp)
    assert errors.max() < 1e-8
    e = measured[:, :, 2]
    pre = np.concatenate([initial[:, None], x[:, :-1]], axis=1)
    acc = np.any(x != pre, axis=-1)
    slot_changed = np.diff(samples["slots"], prepend=0, axis=1) != 0
    d = stats.diagnose(e, lp/2, acc).to_dict()
    a = dict(energy_per_site=e, **observables(x))
    b = dict(energy_per_site=heldout["o"][:, :, 4]/196., **observables(heldout["xs"]))
    return dict(measurement="screen, offline solver energies in S.S per site",
                retained=int(e.size), max_abs_2log_error=errors.max(),
                chains_never_changed=int((acc.sum(axis=1) == 0).sum()),
                chains_without_swap=int((slot_changed.sum(axis=1) == 0).sum()),
                physical_swaps=int(slot_changed.sum()), changes=int(acc.sum()),
                min_changes=int(acc.sum(axis=1).min()),
                mean_hamming_distance=float((x != pre).sum(axis=-1).mean()),
                overlap_with_start=(x*initial[:, None]).mean(axis=(0, 2)).tolist(),
                logabs=summary(lp/2), diagnostic=d, sensitivity=spin_stability.assess(e),
                archived_energy_windows=short_windows(b["energy_per_site"]),
                comparison={k: contrast(a[k], b[k]) for k in a})


def measure(args):
    rows = np.load(args.samples)["rows"][:, 16*args.block:16*(args.block+1)]
    assert rows.shape == (256, 16, 196)
    t = time.perf_counter()
    out = solver(args.entry, rows)
    print(args.block, "offline seconds", time.perf_counter()-t, flush=True)
    np.savez_compressed(args.out, controls=out, sha256=hashlib.sha256(rows.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--block", type=int, choices=[0, 1])
    parser.add_argument("--controls", type=Path, nargs=2)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--held-log", type=Path)
    args = parser.parse_args()
    if args.block is not None:
        return measure(args)
    samples = np.load(args.samples)
    parts = []
    for i, p in enumerate(args.controls):
        block = np.load(p)
        rows = samples["rows"][:, i*16:(i+1)*16]
        assert block["sha256"].item() == hashlib.sha256(rows.tobytes()).hexdigest()
        parts.append(block["controls"])
    heldout = np.load(args.heldout)
    result = analyze(samples, np.concatenate(parts, axis=1), heldout)
    if args.held_log is not None:
        logged = np.load(args.held_log)
        assert logged["sha256"].item() == hashlib.sha256(heldout["xs"].tobytes()).hexdigest()
        result["comparison"]["logabs"] = contrast(samples["lp"]/2, logged["logabs"])
    result["heldout_sha256"] = hashlib.sha256(args.heldout.read_bytes()).hexdigest()
    args.out.write_text(metrics.to_json(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
