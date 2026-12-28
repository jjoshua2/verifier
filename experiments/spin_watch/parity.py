"""Compare completed TFIsing pair outputs, or write the exact small fixture."""
import argparse
import json
from pathlib import Path

import numpy as np


def fixture(dest):
    dest.mkdir(exist_ok=False)
    (dest / "spin.py").write_text("""import jax.numpy as jnp
def build(instance):
    def apply(p, x):
        return p['b'] * jnp.sum(x * jnp.roll(x, 1, axis=1), axis=1, dtype=jnp.float64)
    return apply
""")
    x = 2 * np.random.default_rng(22).integers(0, 2, (512, 10), dtype=np.int8)-1
    np.savez(dest / "state.npz", b=np.float64(.12))
    np.savez(dest / "ref.npz", x=x, logpsi=.12 * (x * np.roll(x, 1, axis=1)).sum(axis=1))


def compare(stable, observed):
    def read(d, name):
        return json.loads((d / (name + ".json")).read_text())

    summary = read(stable, "summary")
    assert summary == read(observed, "summary") and summary["passed"]
    result = dict(summary=summary)
    skip = {"research", "verifier", "spin_screen", "aborted", "abort_report", "spin_advisories", "wall_s"}
    for label in ("first", "second"):
        a, b = read(stable, label), read(observed, label)
        changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        assert not (set(changed)-skip), changed
        assert a["n_samples"] == 65536 and a["n_burn"] == 4096
        assert b["qualified"] and b["full_budget"] and not b["spin_screen"]
        watch = read(observed, label + ".diagnostics")
        assert not any(row["would_stop"] for row in watch["blocks"])
        assert watch["mode"] == "observe" and watch["status"] == "finished"
        result[label] = dict(stable=a["research"]["verifier_commit"],
                             observed=b["research"]["verifier_commit"],
                             changed_fields=changed, warnings=b["spin_advisories"],
                             seed=b["seed"], samples=b["n_samples"], n_burn=b["n_burn"],
                             energy_per_site=b["energy_per_site"], sigma_per_site=b["sigma_per_site"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", type=Path)
    group.add_argument("--compare", nargs=2, type=Path, metavar=("STABLE", "OBSERVED"))
    a = p.parse_args()
    if a.fixture:
        fixture(a.fixture)
    else:
        print(json.dumps(compare(*a.compare), indent=2, allow_nan=False))
