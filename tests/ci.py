"""Run one group of the test files, as the workflow in .github/workflows/tests.yml does.

    python tests/ci.py GROUP        a group below, or "rest": every test file that no group names, so a new file is never left out
    python tests/ci.py --list       the groups and their files

"scripts" starts the files whose checks pytest does not all see as scripts.

Long files are cut into parts. One process per CPU works through the parts, each on one thread.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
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
# pytest does not see all of these: the rest of their checks runs only when the file is started by itself
SCRIPTS = {"mps_blocks": [], "mps": ["--netket", "--tenpy"], "physics": ["--netket", "--without-impurity"], "adapters": ["--cli"]}
# --only retains the Flax reference in each part. Stream these long CLI jobs
# separately so the final adapter cannot inherit a nearly exhausted clock.
ADAPTERS = {"adapter-jax": "jax", "adapter-host": "c,python,julia", "adapter-torch": "torch"}
SPLIT = {"mps": 6, "physics": 12}                              # these know --part
SAME = {"stats", "score", "impurity_oracle"}                     # started by themselves, these repeat their pytest tests and nothing else
CUT = {f for files in GROUPS.values() for f in files}            # these are cut into parts
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false", JAX_PLATFORMS="cpu")


def outside() -> list[Path]:
    """Test files that are not in tests/, such as those of an experiment. They run in "rest"."""
    r = subprocess.run(["git", "ls-files", "-z", "--", "*test_*.py"], cwd=TESTS.parent, text=True, capture_output=True, check=True)
    return [p for p in sorted(TESTS.parent / name for name in r.stdout.split("\0") if name) if p.name.startswith("test_") and p.parent != TESTS]


def files_of(group: str) -> list[Path]:
    files = {p.stem.removeprefix("test_"): p for p in sorted(TESTS.glob("test_*.py"))}
    if group == "scripts":
        return [files[name] for name in SCRIPTS if name != "adapters"]
    if group in ADAPTERS:
        return [files["adapters"]]
    if group == "rest":
        new = [name for name, p in files.items() if "__main__" in p.read_text() and name not in {*SCRIPTS, *SAME}]
        if new:
            sys.exit(f"tests/ci.py: do these run checks that pytest does not see? Name them in SCRIPTS or in SAME: {', '.join(new)}")
        return [p for name, p in files.items() if name not in CUT and name != "adapters"] + outside()      # adapters has no pytest test
    return [files[name] for name in GROUPS[group] if name in files]           # a file may be new on another branch


def parts(path: Path, cpus: int, script: bool = False) -> list[list[str]]:
    """The commands that run a file."""
    if script:
        name = path.stem.removeprefix("test_")
        run, m = [sys.executable, str(path), *SCRIPTS[name]], SPLIT.get(name)
        return [[*run, "--part", f"{k}/{m}"] for k in range(m)] if m else [run]
    run = [sys.executable, "-m", "pytest", "-q", "-rs"]
    if path.stem.removeprefix("test_") not in CUT:
        return [[*run, str(path)]]
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--collect-only", str(path)], cwd=TESTS.parent, env=ENV, text=True, capture_output=True)
    names = [line for line in r.stdout.splitlines() if "::" in line and not line.startswith(("ERROR", "FAILED"))]
    if r.returncode or not names:
        return [[*run, str(path)]]                               # shows what is wrong with it
    return [[*run, *names[k::2 * cpus]] for k in range(min(2 * cpus, len(names)))]


def main(group: str) -> int:
    if group in ADAPTERS:
        path, = files_of(group)
        return subprocess.call([sys.executable, "-u", str(path), "--cli", "--require-selected", "--only", ADAPTERS[group]],
                               cwd=TESTS.parent, env=ENV)
    cpus = os.cpu_count() or 1
    with ThreadPoolExecutor(min(cpus, 2) if group == "scripts" else cpus) as pool:          # one part takes 11.5 GB, and GitHub's machine has 16
        files = files_of(group)
        jobs = [(p.name, c) for p, cs in zip(files, pool.map(lambda p: parts(p, cpus, group == "scripts"), files)) for c in cs]

        def one(job):
            t = time.time()
            with tempfile.TemporaryFile("w+", errors="replace") as out:
                p = subprocess.Popen(job[1], cwd=TESTS.parent, env=ENV, stdout=out, stderr=subprocess.STDOUT)
                _, status, use = os.wait4(p.pid, 0)              # the runner stops everything without a word when its memory is full
                p.returncode = os.waitstatus_to_exitcode(status)
                out.seek(0)
                r = subprocess.CompletedProcess(job[1], p.returncode, out.read())
            last = (r.stdout.strip().splitlines() or [""])[-1]
            print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {job[0]} {time.time() - t:.0f} s, {use.ru_maxrss / 2 ** 20:.1f} GB: {last}", flush=True)
            return job[0], r
        done = list(pool.map(one, jobs))
        if group == "scripts":
            # Do not overlap the 11.5 GB impurity case with the 6+ GB chemistry case.
            path = TESTS / "test_physics.py"
            done.append(one((path.name, [sys.executable, str(path), "--netket", "--impurity-only"])))
    bad = [(name, r) for name, r in done if r.returncode]
    for name, r in bad:
        print(f"\n===== {name} (exit {r.returncode})\n{r.stdout[-20000:]}")
    print(f"\n{group}: {len(files)} files in {len(done)} parts, {len(bad)} failed")
    return 1 if bad or not files and group == "rest" else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        for name in (*GROUPS, "scripts", *ADAPTERS, "rest"):
            print(name, *(p.name for p in files_of(name)))
    elif len(sys.argv) == 2 and sys.argv[1] in (*GROUPS, "scripts", *ADAPTERS, "rest"):
        sys.exit(main(sys.argv[1]))
    else:
        sys.exit(__doc__)
