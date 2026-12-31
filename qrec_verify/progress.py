"""(v1.14.3) How far a measurement has come, for the maintainer's watchdog (open-problems maintainer/remeasure.sh,
2026-12-23): `op_verify.py score --progress FILE` makes each sampler write one line "<samples> <budget> <seconds>"
after every block (samples recorded so far, the samples it aims for, seconds since it started, burn-in included).
Nothing is written without --progress; the measurement does not depend on it."""
import os

_path = None


def start(path: str | None) -> None:
    global _path
    _path = path


def report(done: int, budget: int, seconds: float) -> None:
    if not _path:
        return
    tmp = f"{_path}.tmp"
    with open(tmp, "w") as f:
        f.write(f"{int(done)} {int(budget)} {seconds:.1f}\n")
    os.replace(tmp, _path)
