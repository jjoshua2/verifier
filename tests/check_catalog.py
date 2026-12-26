"""Offline structural check with the QMBL open-problems.json feed. No state or score."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrec_verify import chem, chem_large, continuum as CT, hamiltonians as Hm, impurity, instance as I
from qrec_verify import molecule as MOL, tj


def structure(t):
    """Use the scorer's geometry and resource checks without building large operators."""
    model, n = t["model"], t["n_sites"]
    if model in I.HEG_MODELS:
        cell = CT.cell_from_instance(t)
        assert cell.n == n and cell.volume > 0
    elif MOL.is_continuum_hydrogen(t):
        assert MOL.molecule_of(t).n == n
    elif model in ("Hchain", "Hsheet"):
        p = chem.params(t)
        assert p["n_up"] == p["n_dn"]
        chem_large.preflight(t)
    elif model == "Hubbard":
        I.hubbard_params(t)
        if t["lattice"] == "square" and round(n ** 0.5) ** 2 != n and hasattr(Hm, "square_cluster"):
            assert Hm.square_cluster(t)[0] == n
        else:
            Hm.square_bonds(*I.lattice_dims(t), I.boundary_axes(t))
    elif model == "tJ":
        cl = tj.cluster(t)
        assert len(cl["pos"]) == n
        tj.hop_bonds(tj.params(t), cl)
    elif model == "Impurity":
        impurity.read(impurity.file_for(t))
    elif model == "TFIsing":
        assert Hm.tfising_bonds(t)[0] == n
    elif model in I.SPIN_MODELS:
        assert Hm.spin_lattice(t)["n"] == n
    else:
        raise ValueError(f"no scorer for {model}")
    assert I.per_site_divisor(t) > 0


def main(path):
    feed = json.loads(Path(path).read_text())
    targets = feed["targets"]
    assert len({t["instance_id"] for t in targets}) == len(targets)
    advertised, passed = Counter(), Counter()
    mismatches = []
    for t in targets:
        flag = t["verifier"]["supported"]
        if flag:
            advertised[t["model"]] += 1
        try:
            structure(t)
        except (ValueError, OSError, KeyError, AssertionError) as exc:
            if flag:
                mismatches.append([t["instance_id"], str(exc) or type(exc).__name__])
        else:
            passed[t["model"]] += 1
            if not flag:
                mismatches.append([t["instance_id"], "structure built despite unsupported flag"])
    print(json.dumps(dict(built=feed["built"], targets=len(targets), advertised=advertised,
                          structures=passed, mismatches=mismatches), indent=2))
    return int(bool(mismatches))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
