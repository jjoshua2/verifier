"""Writes tables.json from pyscf (2.15.0, Apache-2.0): the pseudopotentials that QMBL's instances take "from PySCF". Run once; the
verifier reads the file and needs no pyscf. A channel is a list of [power, exponent, coefficient]: c r^power exp(-a r^2), hartree.

eCEPP is not in pyscf. It comes from the QMCPACK pseudopotential library, github.com/QMCPACK/pseudopotentiallibrary at commit
ff8f002e7079, which copies the authors' tables (J. R. Trail and R. J. Needs, J. Chem. Phys. 146, 204107 (2017); their data set
at repository.cam.ac.uk/items/09dddc1a-3c6d-4d65-944f-fea0fd110a95 has the licence CC BY 4.0). "polarization" is [alpha, cutoff radius] in bohr.

    python make.py path/to/pseudopotentiallibrary
"""
import json
from pathlib import Path
import re
import sys

from pyscf import __version__
from pyscf.gto.basis import load_ecp

ELEMENTS = {"ccecp": "Li Be B C N O F Ne Na Mg Al Si P S Cl Ar Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Kr",
            "bfd": "Li Be B C N O F Ne Na Mg Al Si P S Cl", "stuttgart": "Li Be B C N O F Ne Na Mg Al Si P S Cl"}


def ecepp(folder: Path) -> dict:
    out = {}
    for e in "Li Be B C N O F".split():
        head, *lines = (folder / "recipes" / e / "eCEPP" / f"pp_eCEPP_{e}").read_text().strip().splitlines()
        _, symbol, core, lmax, _ = re.split(r"[,;\s]+", head.strip().rstrip(";"))
        blocks = []
        for line in lines:
            f = [x for x in re.split(r"[;,\s]+", line.split("!")[0]) if x]
            if len(f) == 1:
                blocks.append((int(f[0]), []))
            else:
                blocks[-1][1].append([int(f[0]) - 2, float(f[1]), float(f[2])])
        assert symbol == e and int(lmax) == len(blocks) - 1 and all(n == len(b) for n, b in blocks)
        _, first, second = (folder / "recipes" / e / "eCEPP" / f"{e}_cpp.casino").read_text().strip().splitlines()
        alpha, radius = map(float, first.split())
        assert set(map(float, second.split())) == {radius}                    # the same cutoff for every angular momentum
        out[e] = {"core": int(core), "channels": {"local" if k == 0 else str(k - 1): b for k, (_, b) in enumerate(blocks)},
                  "polarization": [alpha, radius]}
    return out


if __name__ == "__main__":
    out = {"source": f"pyscf {__version__} (Apache-2.0)",
           "source of ecepp": "J. R. Trail and R. J. Needs, J. Chem. Phys. 146, 204107 (2017), CC BY 4.0, "
                              "repository.cam.ac.uk/items/09dddc1a-3c6d-4d65-944f-fea0fd110a95, as copied by "
                              "github.com/QMCPACK/pseudopotentiallibrary at commit ff8f002e7079"}
    for name, elements in ELEMENTS.items():
        out[name] = {}
        for e in elements.split():
            core, channels = load_ecp(name, e)
            t = {"core": core, "channels": {}}
            for l, powers in channels:
                assert l <= 3 and not any(x for rows in powers for _, _, *so in rows for x in so)      # no spin-orbit part to lose
                terms = [[k - 2, float(a), float(c)] for k, rows in enumerate(powers) for a, c, *so in rows if c != 0]
                t["channels"]["local" if l < 0 else str(l)] = terms
            out[name][e] = t
    out["ecepp"] = ecepp(Path(sys.argv[1]))
    (Path(__file__).parent / "tables.json").write_text(json.dumps(out, indent=1) + "\n")
