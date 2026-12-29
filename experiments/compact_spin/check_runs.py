"""Compare a compact full TFIsing pair and two dense/compact C host screen pairs."""
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def controls(card):
    checks = card["kernel_checks"]
    assert len(checks) == card["n_steps"] // 16 > 0
    for i, check in enumerate(checks):
        ctrl = check["control_check"]
        assert check["pass"] and ctrl["pass"]
        assert ctrl["n"] == check["n"] == (32 if i == 0 else 4)
    assert card["compact_work"]["samples"] == card["n_samples"]
    return dict(blocks=len(checks), max_control_error=max(c["control_check"]["max_rel"] for c in checks),
                max_energy_error=max(c["max_abs_diff"] for c in checks))


def full(folder):
    baseline = read(here.parent / "spin_watch" / "parity.json")
    summary = read(folder / "summary.json")
    assert summary == baseline["summary"] and summary["passed"]
    result = {"summary": summary}
    for label in ("first", "second"):
        card = read(folder / (label + ".json"))
        ref = baseline[label]
        assert card["full_budget"] and card["qualified"] and card["research"]["spin_compact"]
        assert card["n_burn"] == ref["n_burn"] == 4096
        assert card["n_samples"] == ref["samples"] == 65536
        assert card["spin_advisories"] == ref["warnings"]
        assert card["variant"] == label
        result[label] = {k: card[k] for k in ("energy_per_site", "sigma_per_site", "seed")}
        assert all(v == ref[k] for k, v in result[label].items())
        result[label].update(samples=card["n_samples"], burn=card["n_burn"],
                             advisories=card["spin_advisories"], commit=card["research"]["verifier_commit"])
        if label == "second":
            result[label].update(work=card["compact_work"], checks=controls(card))
        else:
            assert "compact_work" not in card
    return result


def host(folder, size):
    dense, compact = [read(folder / f"{size}-{mode}.json") for mode in ("dense", "compact")]
    assert dense["n_samples"] == 1024 and dense["n_burn"] == 64
    assert dense["evidence"] == "screen" and not dense["full_budget"]
    checks = controls(compact)
    changed = {k for k in dense.keys() | compact.keys() if dense.get(k) != compact.get(k)}
    assert changed <= {"abort_report", "compact_work", "host_calls", "kernel_checks",
                       "local_energy", "research", "wall_s"}, changed
    assert compact["research"] == dict(dense["research"], spin_compact=True)
    assert len(dense["kernel_checks"]) == checks["blocks"] == 4
    for a, b in zip(dense["kernel_checks"], compact["kernel_checks"]):
        assert dict(a, control_check=b["control_check"]) == b
    a, b = [read(folder / f"{size}-{mode}.diagnostics.json") for mode in ("dense", "compact")]
    assert b["provenance"] == dict(a["provenance"], spin_compact=True)
    for report in (a, b):
        assert report["status"] == "finished" and len(report["blocks"]) == checks["blocks"]
        report.pop("provenance")
        for row in report["blocks"]:
            row.pop("elapsed_s")
        for row in report["burn"]:
            for key in ("seconds", "elapsed_s", "cold_burn_finish_s"):
                row.pop(key)
    assert a == b
    assert compact["host_calls"]["configurations"] < dense["host_calls"]["configurations"]
    result = {k: dense[k] for k in ("instance_id", "seed", "n_chains", "n_burn", "n_samples",
                                      "status", "evidence", "stop", "spin_advisories", "energy_per_site", "sigma_per_site")}
    result.update(compact_provenance=compact["research"], checks=checks, work=compact["compact_work"],
                  pooled_hill_by_block=[r["pooled"]["hill_sqrt"] for r in a["blocks"]],
                  matching_gate_names=[g["name"] for g in dense["gates"]])
    for key, card in (("dense", dense), ("compact", compact)):
        result[key] = dict(card["host_calls"], wall_s=card["wall_s"])
    return result


if __name__ == "__main__":
    pair, screens = map(Path, sys.argv[1:])
    print(json.dumps({"tfising_10": full(pair), "host_screens": [host(screens, n) for n in (64, 96)]},
                     indent=2, allow_nan=False))
