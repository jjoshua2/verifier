"""Tail rule stress test with known laws, including a rare but valid event."""
import json

import numpy as np

from qrec_verify.spin_watch import inspect_block


def simulate(trials, seed):
    rng = np.random.default_rng(seed)
    n, steps = 256, 256
    labels = ["random"] * n
    stats = {}
    for df in (1.8, 2.1, 3., None):
        hard = low = final_low = extreme = 0
        for _ in range(trials):
            if df:
                noise = .002 * rng.standard_t(df, (n, steps))
            else:
                noise = rng.uniform(-.002, .002, (n, steps))
                noise += 3 * (rng.random((n, steps)) < 1/65536)
            x = -.47 + noise
            stop = warn = isolated = False
            for end in range(16, steps+1, 16):
                row, _, _ = inspect_block(x[:, :end], 16, labels)
                stop |= row["would_stop"] is not None
                isolated |= "extreme_draw" in row["warnings"]
                now = any(s.endswith("_below_2") for s in row["warnings"])
                warn |= now
            hard += int(stop)
            low += int(warn)
            final_low += int(now)
            extreme += int(isolated)
        stats[f"t{df}" if df else "bounded_mixture"] = dict(
            hard=hard, ever_below_two=low, final_below_two=final_low, ever_extreme=extreme)
    return dict(seed=seed, trials_per_law=trials, chains=n, steps=steps, stats=stats)


if __name__ == "__main__":
    print(json.dumps(simulate(100, 817031), indent=2))
