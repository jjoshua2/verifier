"""Exercise combiner rules with synthetic evidence. No wavefunctions or energies are evaluated.

Usage: python tests/check_pair_matrix.py open-problems.json progress.csv
The inputs are the QMBL catalog and the team's data/progress.csv snapshot.
Use a fresh process for each verifier checkout. Only the scorer modules are switched.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import op_verify as OV
from qrec_verify import research as R
from research_cards import card


def exercise(records, targets):
    cases, rejected = Counter(), Counter()
    for row in records:
        if row["stage"] not in {"passed", "entered", "official"}:
            continue
        target = targets[row["instance_id"]]
        # Catalog rows give a count, not full reference data. Deliberately
        # test the no-target branch, without judging records or fitting data.
        inst = dict(target, rows=[])
        a, b = [card(inst, dict(seed=i, variant=v, state_hash="fixture", status="pass", qualified=True,
                               energy_per_site=-1., sigma_per_site=0.01))
                for i, v in enumerate(("first", "second"))]
        assert OV.combine(inst, a, b)["verified"], inst["instance_id"]
        cases["clean"] += 1
        changes = dict(seed=dict(seed=0), burn=dict(n_burn=1), missing_gates=dict(gates=[]),
                       total=dict(energy_total=b["energy_total"] * 2), uncertainty=dict(sigma_total=.002),
                       incomplete=dict(stop="time"), nonfinite=dict(energy_per_site=None),
                       wrong_state=dict(state_hash="other"), duplicate_sampler=dict(variant="first"))
        if inst["model"] in R.I.HEG_MODELS:
            changes["adaptive"] = dict(step_bohr=1e-4)
        if inst["model"] in R.I.HEG_MODELS or R.MOL.is_continuum_hydrogen(inst):
            changes["wrong_moves"] = dict(moves="all")
            changes["physics"] = dict(physics_gates=[])
        else:
            changes["dropped_block"] = dict(kernel_checks=b["kernel_checks"][:-1])
            changes["repeat"] = dict(repeat_check={})
        for name, change in changes.items():
            cases[name] += 1
            verdict = OV.combine(inst, a, dict(b, **change))
            if not any(verdict.get(k) for k in ("verified", "claim_ready", "first_state_candidate", "new_record")):
                rejected[name] += 1
    return cases, rejected


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    with open(sys.argv[2], newline="") as f:
        counts, failed = exercise(csv.DictReader(f), {t["instance_id"]: t for t in data["targets"]})
    n = counts.pop("clean")
    print(json.dumps(dict(version=R.VERSION, controls=n, cases=counts, rejected=failed,
                          total=sum(counts.values()), refused=sum(failed.values())), indent=2))
    sys.exit(0 if n and failed == counts else 1)
