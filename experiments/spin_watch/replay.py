"""Inspect unchanged measure_poly/measure2hc arrays in consecutive prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from qrec_verify.spin_watch import inspect_block


def walk(x):
    history, first, stop = [], {}, None
    n, steps = x.shape
    if n % 2:
        raise ValueError("expected equal groups")
    labels = ["stored"] * (n//2) + ["random"] * (n//2)
    for start in range(0, steps, 16):
        end = min(steps, start + 16)
        row, chains, flags = inspect_block(x[:, :end], end-start, labels, history)
        history.append(flags)
        for warning in row["warnings"]:
            first.setdefault(warning, end)
        if row["would_stop"] and stop is None:
            stop = row
    return first, stop, row


def summary(e):
    means = e.mean(axis=1)
    return dict(mean=means.mean(), chain_se=means.std(ddof=1) / np.sqrt(len(e)),
                variance=e.var())


def read(path, sites):
    obs = np.load(path, allow_pickle=False)
    x = obs[..., 4] / sites
    first, stop, row = walk(x)
    p = row["pooled"]
    h = len(x)//2
    i, j = p["chain"], p["draw"]-1
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                sites=sites, chains=len(x), steps=x.shape[1], all=summary(x),
                stored=summary(x[:h]), random=summary(x[h:]), var_over_n=x.var()*sites,
                host_at_largest_deviation=obs[i, j, 0] / sites,
                final_pool=p, first_warning_draw=first, first_stop=stop)


def calibrate():
    rng = np.random.default_rng(20261228)
    result = {}
    for rho in (0., 0.95):
        stops = alerts = low = 0
        for _ in range(100):
            z = rng.normal(size=(32, 256))
            if rho:
                for j in range(1, z.shape[1]):
                    z[:, j] = rho*z[:, j-1] + np.sqrt(1-rho**2)*z[:, j]
            warnings, stop, _ = walk(-.47 + .002*z)
            stops += int(stop is not None)
            alerts += int(bool(warnings))
            low += int(any(k.endswith("_below_2") for k in warnings))
        result[str(rho)] = dict(trials=100, stops=stops, any_warning=alerts, hill_below_two=low)
    for shape in [(256, 256), (1024, 64)]:
        x = rng.normal(-.47, .002, shape)
        elapsed = []
        for _ in range(5):
            t0 = time.perf_counter()
            walk(x)
            elapsed.append(time.perf_counter()-t0)
        result["median_compute_seconds_%dx%d" % shape] = np.median(elapsed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sq196", type=Path, nargs="*", default=[])
    parser.add_argument("--sq100", type=Path, nargs="*", default=[])
    parser.add_argument("--hc98", type=Path, nargs="*", default=[])
    parser.add_argument("--calibrate", action="store_true")
    a = parser.parse_args()
    data = dict(block=16, cases=[read(path, n) for n, files in (
        (196, a.sq196), (100, a.sq100), (98, a.hc98)) for path in files])
    if a.calibrate:
        data["calibration"] = calibrate()
    print(json.dumps(data, allow_nan=False, indent=2))
