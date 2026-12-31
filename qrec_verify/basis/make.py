"""Writes the .nw files of this folder from the Basis Set Exchange (package basis-set-exchange 0.12, data BSD-3-Clause):
sets that QMBL's instances name and pyscf does not ship. Run once; the verifier reads the files and does not need the package.

The Exchange has no aug-cc-pCV5Z for Li and Be (B. P. Prascher, D. E. Woon, K. A. Peterson, T. H. Dunning and A. K. Wilson, Theor. Chem.
Acc. 128, 69 (2011)). Those two are read from Psi4's copy, github.com/psi4/psi4 at commit 8c6431ac2436:

    python make.py path/to/psi4/share/psi4/basis/aug-cc-pcv5z.gbs
"""
from pathlib import Path
import re
import sys

import basis_set_exchange as bse

HERE = Path(__file__).parent
SETS = {"aug-cc-pcvqz": ("aug-cc-pCVQZ", "Li Be B C N O F Ne"), "aug-cc-pcv5z": ("aug-cc-pCV5Z", "B C N O F Ne"),
        "roos-aug-dz-ano": ("Roos Augmented Double Zeta ANO", "H He Li Be B C N O F Ne")}


def psi4(path: Path, element: str) -> str:
    """One element of a Gaussian-format file in NWChem's format, one block for each contraction."""
    body = re.search(rf"^{element} +0\n(.*?)^\*\*\*\*", path.read_text(), re.M | re.S)[1]
    rows = [line.split() for line in body.strip().splitlines()]
    return "".join(f"{element}    {r[0]}\n" if r[0].isalpha() else f"  {r[0]:>20} {r[1]:>20}\n" for r in rows)


if __name__ == "__main__":
    for name, (source, elements) in SETS.items():
        text = f"# {source}, Basis Set Exchange, package {bse.version()}, version {bse.get_metadata()[source.lower()]['latest_version']}\n"
        for e in elements.split():
            text += bse.get_basis(source, elements=[e], fmt="nwchem", header=False)
        if name == "aug-cc-pcv5z":
            text += 'BASIS "ao basis" SPHERICAL PRINT\n# Li and Be: Theor. Chem. Acc. 128, 69 (2011), from Psi4\n'
            text += "".join(psi4(Path(sys.argv[1]), e) for e in ("Li", "Be")) + "END\n"
        (HERE / f"{name}.nw").write_text(text)
