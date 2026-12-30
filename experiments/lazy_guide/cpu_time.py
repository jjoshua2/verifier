"""Observe Linux VM CPU accounting for one minute. No access to the scorer."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

names = "user nice system idle iowait irq softirq steal".split()


def read():
    stats = {}
    for line in Path("/proc/stat").read_text().splitlines():
        key, *values = line.split()
        if key.startswith("cpu"):
            stats[key] = list(map(int, values[:len(names)]))
    return stats


if __name__ == "__main__":
    start = datetime.now(timezone.utc)
    begin = time.monotonic()
    a = read()
    time.sleep(60)
    b = read()
    delta = {k:dict(zip(names,[v-u for u,v in zip(a[k], b[k])])) for k in a}
    total = sum(delta["cpu"].values())
    print(json.dumps(dict(start=start.isoformat(), duration_s=time.monotonic()-begin,
                          load=os.getloadavg(), hz=os.sysconf("SC_CLK_TCK"),
                          steal_fraction=delta["cpu"]["steal"]/total,
                          ticks=delta),indent=2))
