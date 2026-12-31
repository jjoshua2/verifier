"""Run one group of the test files, as the workflow in .github/workflows/tests.yml does.

    python tests/ci.py GROUP        a group below, or "rest": every test file that no group names, so a new file is never left out
    python tests/ci.py --list       the groups and their files

Long files are cut into parts. One process per CPU works through the parts, each on one thread.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

TESTS = Path(__file__).resolve().parent
GROUPS = {                                                       # about 10 to 20 minutes each on 4 CPUs
    "isolation": ["isolation"],
    "second": ["second"],
    "resume": ["resume"],
    "score": ["score"],
    "heg": ["heg_kernels", "heg_crowding"],
    "basis": ["gaussian", "defaults"],
    "space": ["atoms", "open_space_resume"],
    "pseudo": ["pseudopotentials", "solids"],
    "spins": ["spin_resume", "bosons", "last_lattices"],
    "continuum": ["continuum", "quantum_dot", "rowbatch"],
}
CUT = {f for files in GROUPS.values() for f in files}            # these are cut into parts
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false", JAX_PLATFORMS="cpu")


def files_of(group: str) -> list[Path]:
    files = {p.stem.removeprefix("test_"): p for p in sorted(TESTS.glob("test_*.py"))}
    if group == "rest":
        return [p for name, p in files.items() if name not in CUT]
    return [files[name] for name in GROUPS[group] if name in files]           # a file may be new on another branch


def parts(path: Path, cpus: int) -> list[list[str]]:
    """The commands that run a file."""
    if path.stem == "test_adapters":                             # a script of its own, which skips toolchains that are not there
        return [[sys.executable, str(path)]]
    run = [sys.executable, "-m", "pytest", "-q", "-rs"]
    if path.stem.removeprefix("test_") not in CUT:
        return [[*run, str(path)]]
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--collect-only", str(path)], cwd=TESTS.parent, env=ENV, text=True, capture_output=True)
    names = [line for line in r.stdout.splitlines() if "::" in line and not line.startswith(("ERROR", "FAILED"))]
    if r.returncode or not names:
        return [[*run, str(path)]]                               # shows what is wrong with it
    return [[*run, *names[k::2 * cpus]] for k in range(min(2 * cpus, len(names)))]


def main(group: str) -> int:
    cpus = os.cpu_count() or 1
    with ThreadPoolExecutor(cpus) as pool:
        files = files_of(group)
        jobs = [(p.name, c) for p, cs in zip(files, pool.map(lambda p: parts(p, cpus), files)) for c in cs]

        def one(job):
            t = time.time()
            r = subprocess.run(job[1], cwd=TESTS.parent, env=ENV, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            last = (r.stdout.strip().splitlines() or [""])[-1]
            print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {job[0]} {time.time() - t:.0f} s: {last}", flush=True)
            return job[0], r
        done = list(pool.map(one, jobs))
    bad = [(name, r) for name, r in done if r.returncode]
    for name, r in bad:
        print(f"\n===== {name} (exit {r.returncode})\n{r.stdout[-20000:]}")
    print(f"\n{group}: {len(files)} files in {len(done)} parts, {len(bad)} failed")
    return 1 if bad or not files and group == "rest" else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        for name in (*GROUPS, "rest"):
            print(name, *(p.name for p in files_of(name)))
    elif len(sys.argv) == 2 and sys.argv[1] in (*GROUPS, "rest"):
        sys.exit(main(sys.argv[1]))
    else:
        sys.exit(__doc__)
