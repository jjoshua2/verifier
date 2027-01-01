"""Run and retain one pair of full measurements. No automatic retries or seed selection.

A pair on a sampled lattice saves its progress. If it was killed, give the same command again: it continues in the
same directory, with the same seeds and the same result (qrec_verify/resume.py). A pair with a result never reopens."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import math
from pathlib import Path
import random
import subprocess
import sys

from qrec_verify import measure as Me, research as R, resume

HERE = Path(__file__).resolve().parent


def upstream_caveat(inst, mps, netket):
    if mps or inst["model"] in R.I.HEG_MODELS or R.MOL.is_continuum_hydrogen(inst):
        return None
    if netket == "3.22.4":
        return ("The pinned upstream sampler can skip lattice burn-in with NetKet 3.22.4. "
                "A pass here only reproduces upstream. Check the same state with research-stable.")
    return None


def check_score(inst, card, seed, label, mps, meta, upstream):
    """Check a completed run without conditioning on the energy or the target."""
    if not isinstance(card, dict):
        return ["expected a scorecard object"]
    problems = []
    if not (card.get("instance_id") == inst["instance_id"] and card.get("state_hash")
            and type(card.get("seed")) is int and card.get("seed") == seed
            and ((mps and card.get("kind") == "mps") or
                 (not mps and card.get("kind") != "mps" and card.get("variant") == label))):
        problems.append("score does not match the planned instance, seed or measurement type")
    if not R.valid_estimate(card):
        problems.append("invalid energy or uncertainty")
    if not (card.get("qualified") is True and card.get("status") in ("pass", "warn")
            and R.full_budget(inst, card, upstream=upstream)):
        problems.append("incomplete or unqualified score")
    if not upstream:
        if card.get("research") != meta:
            problems.append("score provenance differs from the plan")
        problems.extend(R.audit_card(inst, card, label, kernels=True))
    return problems


def failed_checks(card):
    names = []
    for key in ("gates", "physics_gates", "kernel_checks"):
        group = card.get(key)
        if isinstance(group, list):
            for g in group:
                if isinstance(g, dict) and (g.get("status") == "fail" or g.get("pass") is False):
                    names.append(g.get("name") or g.get("when") or key)
    if isinstance(card.get("repeat_check"), dict) and card["repeat_check"].get("pass") is False:
        names.append("repeat")
    return names


def crowded_starts(card, key="heg_crowding"):
    r = card.get(key)
    return {k: r.get(k) for k in ("verdict", "detail")} if isinstance(r, dict) else {"verdict": "missing"}


def stopped_pair(p, a):
    """The plan of a pair in --dir that was killed before it had a result, or None for a new directory."""
    if not a.dir.exists():
        return None
    try:
        plan = json.loads((a.dir / "plan.json").read_text())
    except (OSError, ValueError):
        p.error(f"{a.dir} already exists and holds no pair that could continue, use a new directory")
    if not plan.get("continues"):
        p.error(f"{a.dir} holds a pair that kept no progress, use a new directory")
    done = a.dir / "summary.json"
    if done.exists():
        old = json.loads(done.read_text())
        # Only a scorer ended by a signal may go on. Any verdict, also a failed one, is final.
        if not (old.get("passed") is False and type(old.get("returncode")) is int and old["returncode"] < 0
                and "score" not in old):
            p.error(f"{a.dir} already has its result in summary.json, use a new directory for another pair")
    return plan


def main(argv=None, *, scorer=HERE, upstream=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance-file", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--state")
    mode.add_argument("--mps")
    p.add_argument("--no-mps-variance", action="store_true",
                   help="research impurity MPS only: skip the optional second moment in both runs")
    p.add_argument("--params")
    p.add_argument("--configs", help="FP64 reference x and logpsi for logpsi-check")
    p.add_argument("--kernel")
    p.add_argument("--orbitals", help="research hydrogen in a basis: .npz with the orbitals the sampled state is written in")
    p.add_argument("--chunk-size", type=int)
    p.add_argument("--spin-diagnostics", action="store_true",
                   help="observe both research spin samplers without early stopping (on unless --plain)")
    p.add_argument("--spin-trace", action="store_true",
                   help="also retain the spin energy series and two configurations per block on each score")
    p.add_argument("--spin-guide", help="NPZ pairing matrix for corrected determinant-guided burn on both samplers")
    p.add_argument("--spin-hybrid", action="store_true",
                   help="with --spin-guide, use corrected PT, four physical guide refreshes and a full exchange sweep on the first score")
    p.add_argument("--spin-compact", action="store_true",
                   help="pack zero-weight spin padding on the second sampler only (on unless --plain)")
    p.add_argument("--spin-host-dedup", action="store_true",
                   help="evaluate runs of identical C host inputs once in the first NetKet energy callback, "
                                "if a first check agrees (on for C spin states unless --plain)")
    p.add_argument("--spin-batch", type=int,
                   help="bound proposal evaluation batches without changing the spin protocol")
    p.add_argument("--host-chunk", type=int)
    p.add_argument("--heg-workers", type=int,
                   help="concurrent HEG local-energy chunks on CPU (default: chosen from the cores and free memory)")
    p.add_argument("--heg-residuals", action="store_true",
                   help="report held-out HEG local-energy residuals on both scorecards")
    p.add_argument("--no-heg-crowding", action="store_true",
                   help="skip the crowded-start check that every research HEG score ends with")
    p.add_argument("--heg-burnin-refresh", action="store_true")
    p.add_argument("--seeds", nargs=2, type=int, help="two distinct uint32 seeds, otherwise chosen before scoring")
    p.add_argument("--max-hours", type=float, default=4, help="per score, as in remeasure.sh")
    p.add_argument("--plain", action="store_true",
                   help="ordinary code only: turn off everything that happens by itself (compiled gas kernels and workers, "
                        "saved lattice progress, automatic row batching, spin optimizations and reports, "
                        "automatic stops and MPS variance compression). A "
                        "pair with a compiled kernel is accelerated, never verified or claim ready")
    p.add_argument("--dir", required=True, type=Path,
                   help="a NEW directory for the plan, logs and scorecards, or that of the same pair if it was killed")
    p.add_argument("--pause-after-first", action="store_true",
                   help="on this audit branch, return 75 after the first validated card")
    a = p.parse_args(argv)
    if upstream:
        a.plain = True              # the upstream scorer has none of it, and no such option
    if a.spin_trace:
        a.spin_diagnostics = True
    if not math.isfinite(a.max_hours) or a.max_hours <= 0:
        p.error("expected a finite positive time budget")
    if any(value is not None and value < 1 for value in (a.chunk_size, a.host_chunk)):
        p.error("chunk sizes must be positive")
    if a.mps and any((a.params, a.kernel, a.configs, a.chunk_size, a.host_chunk, a.heg_burnin_refresh, a.heg_residuals,
                      a.no_heg_crowding)):
        p.error("MPS evaluation needs only --mps, --instance-file, --dir and optionally --seeds")
    if upstream and a.heg_burnin_refresh:
        p.error("uniform redraw is a research option")
    inst = json.loads(Path(a.instance_file).read_text())
    from qrec_verify import heg_resume
    a.checkpoint = not ((a.plain and inst["model"] not in heg_resume.MODELS) or upstream or a.mps
                        or not resume.keeps(inst))
    old_plan = stopped_pair(p, a) if a.checkpoint else None
    seeds = a.seeds or (old_plan or {}).get("seeds") or random.SystemRandom().sample(range(2**32), 2)
    if seeds[0] == seeds[1] or not all(0 <= s < 2**32 for s in seeds):
        p.error("expected two different seeds from 0 to 4294967295")
    if upstream and (inst["model"] == "QDot2D" or inst["model"] in R.I.BOSON_MODELS | R.I.ATOM_MODELS | R.I.SOLID_MODELS):
        p.error(f"the pinned upstream release lacks {inst['model']}. Use research mode")
    if a.no_mps_variance and (upstream or not a.mps or inst["model"] != "Impurity"):
        p.error("--no-mps-variance requires a research impurity MPS pair")
    if a.spin_guide is not None and (upstream or a.mps or inst["model"] not in ("Heisenberg", "J1J2")):
        p.error("--spin-guide requires a research exchange pair")
    if a.spin_hybrid and a.spin_guide is None:
        p.error("--spin-hybrid requires --spin-guide")
    if a.spin_compact and (upstream or a.mps or not R.SC.is_spin(inst)):
        p.error("--spin-compact requires a research spin pair")
    if a.spin_host_dedup:
        from qrec_verify.external import parse_spec
        if upstream or a.mps or not R.SC.is_spin(inst) or parse_spec(a.state)[0] != "c":
            p.error("--spin-host-dedup requires a research C spin pair")
    if a.spin_diagnostics and (upstream or a.mps or not R.SC.is_spin(inst)):
        p.error("--spin-diagnostics requires a research spin pair")
    if a.spin_batch is not None:
        from qrec_verify.external import parse_spec
        if (a.spin_batch < 1 or upstream or a.mps or not R.SC.is_spin(inst)
                or parse_spec(a.state)[0] not in ("flax", "jax")):
            p.error("--spin-batch requires a positive size and a research JAX or Flax spin pair")
    if a.heg_workers is not None and (a.heg_workers < 1 or upstream or a.plain or a.mps
                                      or inst["model"] not in R.I.HEG_MODELS):
        p.error("--heg-workers requires a research HEG pair and a positive count, without --plain")
    if a.heg_residuals and (upstream or inst["model"] not in R.I.HEG_MODELS):
        p.error("--heg-residuals requires a research HEG pair")
    if a.no_heg_crowding and (upstream or inst["model"] not in R.I.HEG_MODELS):
        p.error("--no-heg-crowding requires a research HEG pair")
    if a.orbitals and (upstream or a.mps or inst["model"] not in R.I.MOLECULE_MODELS):
        p.error("--orbitals requires a research pair of a sampled hydrogen state in a Gaussian basis")
    if not (upstream or a.mps):
        R.automatic(inst, a)
        a.spin_diagnostics |= R.SC.is_spin(inst) and not a.plain
    common = ["--instance-file", a.instance_file]
    inputs = ["--mps", a.mps] if a.mps else ["--state", a.state]
    for key in ("params", "kernel", "orbitals", "chunk_size", "host_chunk"):
        val = getattr(a, key)
        if val is not None:
            inputs.extend(["--" + key.replace("_", "-"), str(val)])
    a.cmd = "mps-score" if a.mps else "score"
    if a.no_mps_variance:
        a.variance = "no"
        inputs.extend(["--variance", a.variance])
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
    if old_plan is None:
        try:
            a.dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            p.error(f"{a.dir} already exists, use a new directory")
    plan = dict(seeds=seeds, instance_id=inst["instance_id"], inputs=inputs, provenance=meta,
                instance_file=a.instance_file, reference_file=a.configs,
                reference_sha256=R.file_digest(a.configs) if a.configs else None,
                mode="local upstream" if upstream else "research",
                max_hours=a.max_hours)
    if a.spin_guide is not None:
        plan["spin_guide"] = a.spin_guide
    if a.spin_hybrid:
        plan["spin_hybrid"] = True
    if a.spin_host_dedup:
        plan["spin_host_dedup"] = True
    if a.checkpoint:
        plan["continues"] = True                             # after a stop, by the same command
        plan["runtime"] = resume.runtime(devices=False)      # the scorer checks the devices itself
    if a.spin_diagnostics:
        plan["spin_diagnostics"] = True
    if a.spin_trace:
        plan["spin_trace"] = True
    if a.heg_residuals:
        plan["heg_residuals"] = True
    if a.no_heg_crowding:
        plan["heg_crowding"] = False
    if upstream:
        caveat = upstream_caveat(inst, a.mps, meta["dependencies"]["netket"])
        if caveat:
            plan["sampling_warning"] = caveat
            print(caveat, file=sys.stderr)
    held = None
    if a.checkpoint:
        # Handed on to the scorer, so the directory stays taken as long as either process lives.
        try:
            held = resume.lock(a.dir / ".lock")
        except resume.CannotContinue as exc:
            p.error(str(exc))
    if old_plan is not None:
        if plan != old_plan:
            p.error(f"{a.dir} holds another pair, nothing was changed (different: "
                    + ", ".join(resume.differences(old_plan, plan))
                    + "). Use its own command to continue it, or a new directory")
        print(f"[pair] continuing {a.dir} with seeds {seeds[0]} and {seeds[1]}", flush=True)
        if (a.dir / "summary.json").exists():
            n = len(list(a.dir.glob("summary-interrupted-*.json"))) + 1
            (a.dir / "summary.json").rename(a.dir / f"summary-interrupted-{n}.json")
    else:
        (a.dir / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")

    def run(label, cmd, args):
        command = [sys.executable, "-u", str(scorer / "op_verify.py"), cmd, *common, *args]
        print(f"[{label}] {a.dir / (label + '.log')}", flush=True)
        with (a.dir / (label + ".log")).open("a" if old_plan is not None else "w") as log:
            rc = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT,
                                 **({"pass_fds": (held.fileno(),)} if held is not None else {}))
        return rc

    def abort(label, code, reason, *, card=None):
        # A killed scorer may leave only a plan, a partial log and progress.
        # Preserve the attempt explicitly. Never manufacture a score or retry.
        summary = dict(mode=plan["mode"], passed=False, failed_stage=label, returncode=code,
                       problems=reason if isinstance(reason, list) else [reason], log=label + ".log")
        if label == "first":
            summary["second_skipped"] = True
        if isinstance(card, dict):
            summary.update(score=label + ".json", failed_checks=failed_checks(card),
                           stop=card.get("stop"), n_samples=card.get("n_samples"))
            if "heg_crowding" in card:
                summary["crowded_starts"] = [crowded_starts(card)]
            if "heg_spin_order" in card:
                summary["spin_order"] = [crowded_starts(card, "heg_spin_order")]
        if "sampling_warning" in plan:
            summary["sampling_warning"] = plan["sampling_warning"]
        progress = a.dir / (label + ".progress")
        if progress.exists():
            summary["last_progress"] = progress.read_text().strip()
        text = Me.to_json(summary, indent=2)
        (a.dir / "summary.json").write_text(text + "\n")
        print(text, file=sys.stderr)
        return 1

    started = [a.dir / "first.json", resume.beside(a.dir / "first.json")]
    if a.configs and not (old_plan is not None and any(x.exists() for x in started)):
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
            if a.heg_workers is not None:
                args.extend(["--heg-workers", str(a.heg_workers)])
            if a.heg_residuals:
                args.append("--heg-residuals")
            if a.no_heg_crowding:
                args.append("--no-heg-crowding")
            if a.heg_burnin_refresh:
                args.append("--heg-burnin-refresh")
            if a.spin_guide is not None:
                args.extend(["--spin-guide", a.spin_guide])
            if a.spin_hybrid:
                args.append("--spin-hybrid")
            if a.spin_compact:
                args.append("--spin-compact")
            if a.spin_host_dedup:
                args.append("--spin-host-dedup")
            if a.spin_diagnostics:
                args.extend(["--abort-report", str(a.dir / (label + ".diagnostics.json"))])
            if a.spin_trace:
                args.append("--spin-trace")
            if a.spin_batch is not None:
                args.extend(["--spin-batch", str(a.spin_batch)])
        if a.plain and not upstream:
            args.append("--plain")
        # A finished scorecard is kept and checked again below, never measured twice.
        rc = 0 if old_plan is not None and path.is_file() else run(label, a.cmd, args)
        if rc == resume.CANNOT_CONTINUE:
            print(f"[pair] {label} cannot continue here, see {a.dir / (label + '.log')}. The pair is unchanged.",
                  file=sys.stderr)
            return 1
        if rc not in (0, 3) or not path.is_file():
            return abort(label, rc, f"{label} did not produce a usable score")
        # Once the pair cannot pass, preserve the evidence and avoid spending
        # the second budget. Never stop on a poor energy or a warning alone.
        try:
            card = json.loads(path.read_text())
            issues = check_score(inst, card, seed, label, a.mps, meta, upstream)
            if a.spin_trace and not issues:
                from qrec_verify.spin_stability import verify_trace
                verify_trace(a.dir / (label + ".diagnostics.json"), card)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            return abort(label, rc, f"unreadable {label} score: {exc}")
        if rc or issues:
            return abort(label, rc, issues or [f"scorer rejected the {label} measurement"], card=card)
        paths.append(path)
        if a.checkpoint:
            resume.clear(path)                                 # left behind if the scorer died right after its card

        if i == 0 and a.pause_after_first:
            print("[pair] first accepted for handoff only. No pair verdict yet.")
            return 75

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
        problems.extend(check_score(inst, c, seeds[i], ("first", "second")[i], a.mps, meta, upstream))
    accelerated = not upstream and any(map(R.accelerated, cards))
    sound = any(k in result for k in ("listed_energies", "provisional"))            # verified and never a claim, for a stated reason
    if not result.get("claim_ready") and not accelerated and not sound:
        problems.append("claim_ready is false")
    if cards[0].get("verifier") != cards[1].get("verifier"):
        problems.append("different verifier versions")
    current = R.provenance(json.loads(Path(a.instance_file).read_text()), a)
    if any(v != current.get(k) for k, v in meta.items() if k != "verifier_commit"):
        problems.append("inputs or runtime changed")
    if a.configs and plan["reference_sha256"] != R.file_digest(a.configs):
        problems.append("reference changed")
    if not R.valid_estimate(result):
        problems.append("invalid combined energy or uncertainty")
    verdict = result.get("accelerated_pair") if accelerated else result["verified"]
    summary = dict(mode="accelerated" if accelerated else plan["mode"], passed=bool(not rc and verdict and not problems),
                   problems=problems, energy_per_site=result.get("energy_per_site"),
                   sigma_per_site=result.get("sigma_per_site"), agreement_sigmas=result.get("agreement_sigmas"),
                   warnings=[[g["name"] for g in c.get("gates", []) + c.get("physics_gates", [])
                              if g.get("status") == "warn"] for c in cards])
    if accelerated:
        summary.update(evidence="accelerated", verified=False, claim_ready=False, heg_kernel=result.get("heg_kernel"))
    if any("speedups" in c for c in cards):
        summary["speedups"] = [c.get("speedups") for c in cards]
    if any("heg_crowding" in c for c in cards):
        summary["crowded_starts"] = [crowded_starts(c) for c in cards]
    if any("heg_spin_order" in c for c in cards):
        summary["spin_order"] = [crowded_starts(c, "heg_spin_order") for c in cards]
    if a.spin_trace:
        summary["spin_advisories"] = [c["spin_advisories"] for c in cards]
    if any("heg_diagnostics" in c for c in cards):
        summary["heg_advisories"] = [c.get("heg_diagnostics", {}).get("kinetic", {}).get("alerts", [])
                                     for c in cards]
    summary["unreliable_sigma_seeds"] = [c.get("seed") for c in cards if R.unreliable_sigma(c)]
    summary["burn_cap_seeds"] = [c["seed"] for c in cards if c.get("burn_cap_reached")]
    summary["skipped_kernel_check_seeds"] = [
        c["seed"] for c in cards if any(g.get("skipped") for g in c.get("kernel_checks", []))]
    if a.mps:
        summary["sampling_cross_check_draws"] = [c.get("n_samples") or 0 for c in cards]
    summary["nonfinite_fields_by_sampler"] = [c.get("nonfinite_fields", {}) for c in cards]
    if "sampling_warning" in plan:
        summary["sampling_warning"] = plan["sampling_warning"]
    if "listed_energies" in result:
        summary.update(listed_energies=result["listed_energies"], claim_ready=False)
    if "provisional" in result:
        summary.update(provisional=result["provisional"], claim_ready=False)
    if "exact_check" in result:
        summary["exact_check"] = result["exact_check"]
    text = Me.to_json(summary, indent=2)
    (a.dir / "summary.json").write_text(text + "\n")
    print(text)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
