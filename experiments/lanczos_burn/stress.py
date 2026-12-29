"""Deterministic sensitivity controls. Use PYTHONPATH=. from the verifier root."""
import json
from collections import Counter
import math
import numpy as np

from qrec_verify.spin_stability import _fits, assess

SHAPE = (64, 1024)
TRIALS = 96


def stream(name, rng):
    if name.startswith("student_"):
        return rng.standard_t(float(name.split("_")[1]), size=SHAPE)
    x = rng.normal(size=SHAPE)
    if name == "ar1":
        for i in range(1, SHAPE[1]):
            x[:, i] = .93*x[:, i-1] + math.sqrt(1-.93**2)*x[:, i]
    elif name == "spike":
        x[21, 157] += 100
    elif name == "cluster":
        x[42, 275:339] += 16
    return x


def main():
    results = {}
    for i, name in enumerate(("normal", "ar1", "student_3.5", "student_2.4",
                              "student_1.6", "spike", "cluster")):
        counts = Counter()
        for seed in range(TRIALS):
            x = stream(name, np.random.default_rng([701487, i, seed]))
            score_low = min(_fits(x).values()) < 2
            flags = assess(x)["warnings"]
            counts.update(flags)
            counts["any_new_advisory"] += bool(flags)
            counts["full_fit_below_two"] += score_low
            counts["advisory_with_full_fit_at_least_two"] += bool(flags) and not score_low
        results[name] = dict(counts)
    print(json.dumps(dict(shape=SHAPE, trials_per_case=TRIALS, results=results), indent=2))


if __name__ == "__main__":
    main()
