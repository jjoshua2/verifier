"""Run and retain one pair of full measurements. No automatic retries or seed selection."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import math
from pathlib import Path
import random
import subprocess
import sys

from qrec_verify import measure as Me, research as R

HERE = Path(__file__).resolve().parent


def upstream_caveat(inst, mps, netket):
    if mps or inst["model"] in R.I.HEG_MODELS or R.MOL.is_continuum_hydrogen(inst):
        return None
    if netket == "3.22.4":
        return ("The pinned upstream sampler can skip lattice burn-in with NetKet 3.22.4. "
                "A pass here only reproduces upstream. Check the same state with research-stable.")
    return None


def main(argv=None, *, scorer=HERE, upstream=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance-file", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--state")
    mode.add_argument("--mps")
    p.add_argument("--params")
    p.add_argument("--configs", help="FP64 reference x and logpsi for logpsi-check")
    p.add_argument("--kernel")
    p.add_argument("--chunk-size", type=int)
    p.add_argument("--host-chunk", type=int)
    p.add_argument("--heg-burnin-refresh", action="store_true")
    p.add_argument("--seeds", nargs=2, type=int, help="two distinct uint32 seeds, otherwise chosen before scoring")
    p.add_argument("--max-hours", type=float, default=4, help="per score, as in remeasure.sh")
    p.add_argument("--dir", required=True, type=Path, help="a NEW directory for the plan, logs and scorecards")
    a = p.parse_args(argv)
    if not math.isfinite(a.max_hours) or a.max_hours <= 0:
        p.error("expected a finite positive time budget")
    if any(value is not None and value < 1 for value in (a.chunk_size, a.host_chunk)):
        p.error("chunk sizes must be positive")
    if a.mps and any((a.params, a.kernel, a.configs, a.chunk_size, a.host_chunk, a.heg_burnin_refresh)):
        p.error("MPS evaluation needs only --mps, --instance-file, --dir and optionally --seeds")
    if upstream and a.heg_burnin_refresh:
        p.error("uniform redraw is a research option")
    seeds = a.seeds or random.SystemRandom().sample(range(2**32), 2)
    if seeds[0] == seeds[1] or not all(0 <= s < 2**32 for s in seeds):
        p.error("expected two different seeds from 0 to 4294967295")
    inst = json.loads(Path(a.instance_file).read_text())
    common = ["--instance-file", a.instance_file]
    inputs = ["--mps", a.mps] if a.mps else ["--state", a.state]
    for key in ("params", "kernel", "chunk_size", "host_chunk"):
        val = getattr(a, key)
        if val is not None:
            inputs.extend(["--" + key.replace("_", "-"), str(val)])
    a.cmd = "mps-score" if a.mps else "score"
    meta = R.provenance(inst, a)
    if upstream:
        for line in (scorer / "requirements.txt").read_text().splitlines():
            spec = line.split("#", 1)[0].strip()
            if "==" not in spec:
                continue
            name, required = spec.split("==")
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed = "missing"
            if installed != required:
                p.error(f"upstream pair needs {spec} (found {installed}). Use the upstream environment.")
        meta["verifier_commit"] = subprocess.check_output(
            ["git", "-C", str(scorer), "rev-parse", "HEAD"], text=True).strip()
        meta.pop("verifier_sha256")
    try:
        a.dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error(f"{a.dir} already exists, use a new directory")
    plan = dict(seeds=seeds, instance_id=inst["instance_id"], inputs=inputs, provenance=meta,
                instance_file=a.instance_file, reference_file=a.configs,
                reference_sha256=R.file_digest(a.configs) if a.configs else None,
                mode="local upstream" if upstream else "research", max_hours=a.max_hours)
    if upstream:
        caveat = upstream_caveat(inst, a.mps, meta["dependencies"]["netket"])
        if caveat:
            plan["sampling_warning"] = caveat
            print(caveat, file=sys.stderr)
    (a.dir / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")

    def run(label, cmd, args):
        command = [sys.executable, "-u", str(scorer / "op_verify.py"), cmd, *common, *args]
        print(f"[{label}] {a.dir / (label + '.log')}", flush=True)
        with (a.dir / (label + ".log")).open("w") as log:
            rc = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
        return rc

    def abort(label, code, reason):
        # A killed scorer may leave only a plan, a partial log and progress.
        # Preserve the attempt explicitly. Never manufacture a score or retry.
        summary = dict(mode=plan["mode"], passed=False, failed_stage=label, returncode=code,
                       problems=[reason], log=label + ".log")
        if "sampling_warning" in plan:
            summary["sampling_warning"] = plan["sampling_warning"]
        progress = a.dir / (label + ".progress")
        if progress.exists():
            summary["last_progress"] = progress.read_text().strip()
        text = Me.to_json(summary, indent=2)
        (a.dir / "summary.json").write_text(text + "\n")
        print(text, file=sys.stderr)
        return 1

    if a.configs:
        rc = run("logpsi", "logpsi-check", [*inputs, "--configs", a.configs])
        if rc:
            return abort("logpsi", rc, "reference check failed")
    paths = []
    for i, seed in enumerate(seeds):
        label = ("first", "second")[i]
        path = a.dir / (label + ".json")
        args = [*inputs, "--seed", str(seed), "--out", str(path)]
        if not a.mps:
            args.extend(["--max-hours", str(a.max_hours), "--progress", str(a.dir / (label + ".progress"))])
            if i:
                args.append("--second")
            if a.heg_burnin_refresh:
                args.append("--heg-burnin-refresh")
        rc = run(label, a.cmd, args)
        if rc not in (0, 3) or not path.is_file():
            return abort(label, rc, f"{label} did not produce a usable score")
        paths.append(path)

    entry = a.dir / "entry.json"
    rc = run("combine", "combine", [*map(str, paths), "--out", str(entry)])
    if not entry.is_file():
        return abort("combine", rc, "missing combined entry")
    try:
        result = json.loads(entry.read_text())
        cards = [json.loads(path.read_text()) for path in paths]
    except (OSError, ValueError) as exc:
        return abort("combine", rc, f"unreadable score or entry: {exc}")
    # Also check the unmodified upstream result independently of its exit code.
    problems = list(result["problems"])
    for i, c in enumerate(cards):
        if not (c.get("qualified") is True and c.get("instance_id") == inst["instance_id"]
                and c.get("state_hash") and c.get("seed") == seeds[i] and R.full_budget(inst, c)
                and (a.mps or c.get("variant") == ("first", "second")[i])):
            problems.append(f"score {i+1} is incomplete or unqualified")
    if not result.get("claim_ready"):
        problems.append("claim_ready is false")
    if cards[0].get("verifier") != cards[1].get("verifier"):
        problems.append("different verifier versions")
    current = R.provenance(json.loads(Path(a.instance_file).read_text()), a)
    if any(v != current.get(k) for k, v in meta.items() if k != "verifier_commit"):
        problems.append("inputs or runtime changed")
    if not upstream and any(c.get("research") != meta for c in cards):
        problems.append("score provenance does not match the preselected inputs")
    if a.configs and plan["reference_sha256"] != R.file_digest(a.configs):
        problems.append("reference changed")
    for card in [*cards, result]:
        if not R.valid_estimate(card):
            problems.append("invalid energy or uncertainty")
            break
    summary = dict(mode=plan["mode"], passed=not rc and result["verified"] and not problems,
                   problems=problems, energy_per_site=result.get("energy_per_site"),
                   sigma_per_site=result.get("sigma_per_site"), agreement_sigmas=result.get("agreement_sigmas"),
                   warnings=[[g["name"] for g in c.get("gates", []) + c.get("physics_gates", [])
                              if g.get("status") == "warn"] for c in cards])
    summary["unreliable_sigma_seeds"] = [c.get("seed") for c in cards if R.unreliable_sigma(c)]
    summary["nonfinite_fields_by_sampler"] = [c.get("nonfinite_fields", {}) for c in cards]
    if "sampling_warning" in plan:
        summary["sampling_warning"] = plan["sampling_warning"]
    if "exact_check" in result:
        summary["exact_check"] = result["exact_check"]
    text = Me.to_json(summary, indent=2)
    (a.dir / "summary.json").write_text(text + "\n")
    print(text)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
