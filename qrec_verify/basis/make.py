"""Writes the .nw files of this folder from the Basis Set Exchange (package basis-set-exchange 0.12, data BSD-3-Clause):
sets that QMBL's instances name and pyscf does not ship. Run once; the verifier reads the files and does not need the package."""
from pathlib import Path
import basis_set_exchange as bse

HERE = Path(__file__).parent
SETS = {"aug-cc-pcvqz": ("aug-cc-pCVQZ", "Li Be B C N O F Ne"), "aug-cc-pcv5z": ("aug-cc-pCV5Z", "B C N O F Ne"),
        "roos-aug-dz-ano": ("Roos Augmented Double Zeta ANO", "H He Li Be B C N O F Ne")}
if __name__ == "__main__":
    for name, (source, elements) in SETS.items():
        text = f"# {source}, Basis Set Exchange, package {bse.version()}, version {bse.get_metadata()[source.lower()]['latest_version']}\n"
        for e in elements.split():
            text += bse.get_basis(source, elements=[e], fmt="nwchem", header=False)
        (HERE / f"{name}.nw").write_text(text)
