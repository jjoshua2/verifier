"""Compares instance files with QMBL's published ones, byte by byte. Needs the network, so it is run by hand and is no pytest file.

    python tests/check_instances.py Holstein HubbardHolstein BoseHubbard

Prints what differs and one SHA-256 over all files compared. An older copy differs only in `rows` once QMBL lists new energies.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent / "instances"
SOURCE = "https://raw.githubusercontent.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard/main/data/"


def verdict(path):
    name = path.relative_to(ROOT).as_posix()
    try:
        with urllib.request.urlopen(SOURCE + name, timeout=60) as r:
            theirs = r.read()
    except urllib.error.HTTPError as exc:
        return name, f"HTTP {exc.code}", b""
    ours = path.read_bytes()
    if ours == theirs:
        return name, "same", ours
    a, b = json.loads(ours), json.loads(theirs)
    keys = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    return name, "other " + ", ".join(keys) if keys else "same content", ours


if __name__ == "__main__":
    files = sorted(f for m in sys.argv[1:] for f in (ROOT / m).glob("*.json"))
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(verdict, files))
    for name, what, _ in out:
        if what != "same":
            print(f"{name}: {what}")
    digest = hashlib.sha256(b"".join(n.encode() + b"\0" + d for n, _, d in out)).hexdigest()
    print(f"{sum(w == 'same' for _, w, _ in out)} of {len(out)} files equal QMBL's, sha256 {digest}")
    sys.exit(any(w not in ("same", "same content", "other rows") for _, w, _ in out))
