"""Check both archived trajectories offline. This is a diagnostic, never a score."""
import argparse
import hashlib
from pathlib import Path
import json
import numpy as np

from diagnose import analyze, contrast
from qrec_verify import guided, research


def check(directory, heldout, held_log, refreshed):
    samples = np.load(directory / "full.npz")
    report = json.loads((directory / "full.json").read_text())
    parts = []
    for i in range(2):
        block = np.load(directory / f"control{i}.npz")
        rows = samples["rows"][:, 16*i:16*(i+1)]
        assert block["sha256"].item() == hashlib.sha256(rows.tobytes()).hexdigest()
        parts.append(block["controls"])
    controls = np.concatenate(parts, axis=1)
    result = analyze(samples, controls, heldout)
    result["comparison"]["logabs"] = contrast(samples["lp"]/2, held_log)
    saved = json.loads((directory / "diagnostics.json").read_text())
    for k, v in result["comparison"].items():
        old = saved["comparison"][k]
        for field in ("mean", "sigma", "rhat", "ess_bulk", "ess_tail"):
            np.testing.assert_allclose(v["hybrid"][field], old["hybrid"][field], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(v["difference_in_se"], old["difference_in_se"], atol=1e-10)
    p = report["production"]
    assert p["physical_swaps"] == result["physical_swaps"]
    assert p["checked_draws"] == result["retained"] == 8192
    assert p["physical_attempts"] == 8192*196 and p["min_physical_exchanges"] > 0
    assert p["reference_paths"] == p["sweeps"] == 32
    assert p["max_final_error"] <= 1e-8 and p["max_draw_error"] <= 1e-8
    if refreshed:
        meta = dict(spin_hybrid=guided.HYBRID, spin_guide_sha256=report["hashes"]["state.npz"])
        fields = dict(variant="first", n_chains=256, n_steps=32, n_samples=8192,
                      guided_production=p, production_protocol=guided.HYBRID)
        assert research.valid_hybrid(dict(model="J1J2", n_sites=196), fields, meta)
    else:
        assert "physical_refresh" not in p
    rows_per_draw = 196 + 2*16 + (2*4+1 if refreshed else 0)
    assert len(report["blocks"]) == 2
    assert all(b["rows"] == (rows_per_draw+1)*4096 for b in report["blocks"])
    assert np.isin(samples["rows"], [-1,1]).all() and not samples["rows"].sum(-1).any()
    netket = json.loads((directory / "netket.json").read_text())
    energy = controls[:, :, 2].ravel()
    idx = netket["indices"]
    assert len(idx) >= 32 and int(np.argmax(abs(energy-np.median(energy)))) in idx
    subset = samples["rows"].reshape(-1, 196)[idx]
    assert hashlib.sha256(subset.tobytes()).hexdigest() == netket["sha256"]
    np.testing.assert_allclose(energy[idx], netket["energy_per_site"], rtol=0, atol=1e-8)
    seconds = sum(b["seconds"] for b in report["blocks"])
    return report, result, seconds


def compare(root, heldout, held_log):
    assert hashlib.sha256(heldout["xs"].tobytes()).hexdigest() == held_log["sha256"].item()
    a, x, ta = check(root, heldout, held_log["logabs"], False)
    b, y, tb = check(root/"refreshed", heldout, held_log["logabs"], True)
    assert (a["seed"], b["seed"]) == (9634021, 9634022)
    assert a["start_sha256"] == b["start_sha256"] and a["hashes"] == b["hashes"]
    ratio = {k: (y["comparison"][k]["hybrid"]["ess_bulk"]/tb) /
                (x["comparison"][k]["hybrid"]["ess_bulk"]/ta)
             for k in x["comparison"]}
    gates = {g["name"]: g["status"] for g in y["diagnostic"]["gates"]}
    ok = ("fail" not in gates.values() and y["chains_never_changed"] == 0
          and abs(y["comparison"]["energy_per_site"]["difference_in_se"]) <= 3
          and ratio["logabs"] > 1)
    return dict(first_seconds=ta, revised_seconds=tb, bulk_ess_per_second_ratio=ratio,
                revised_gates=gates, diagnostic_criteria_met=ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("heldout", type=Path)
    p.add_argument("held_log", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(Path(__file__).parent, np.load(args.heldout),
                             np.load(args.held_log)), indent=2, allow_nan=False))
