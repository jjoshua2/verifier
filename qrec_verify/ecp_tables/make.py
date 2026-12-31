"""Writes tables.json from pyscf (2.15.0, Apache-2.0): the pseudopotentials that QMBL's instances take "from PySCF". Run once; the
verifier reads the file and needs no pyscf. A channel is a list of [power, exponent, coefficient]: c r^power exp(-a r^2), hartree."""
import json
from pathlib import Path

from pyscf import __version__
from pyscf.gto.basis import load_ecp

ELEMENTS = {"ccecp": "Li Be B C N O F Ne Na Mg Al Si P S Cl Ar Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Kr",
            "bfd": "Li Be B C N O F Ne Na Mg Al Si P S Cl", "stuttgart": "Li Be B C N O F Ne Na Mg Al Si P S Cl"}
if __name__ == "__main__":
    out = {"source": f"pyscf {__version__}"}
    for name, elements in ELEMENTS.items():
        out[name] = {}
        for e in elements.split():
            core, channels = load_ecp(name, e)
            t = {"core": core, "channels": {}}
            for l, powers in channels:
                terms = [[k - 2, float(a), float(c)] for k, rows in enumerate(powers) for a, c, *so in rows if c != 0]
                t["channels"]["local" if l < 0 else str(l)] = terms
            out[name][e] = t
    (Path(__file__).parent / "tables.json").write_text(json.dumps(out, indent=1) + "\n")
