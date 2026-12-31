"""Write a TeNPy MPS to the verifier's file format (MPS_FORMAT.md). Needs physics-tenpy and h5py.

    from adapters.mps_tenpy import write_tenpy
    E = model.H_MPO.expectation_value(psi)          # in your model's units
    write_tenpy("state.h5", psi, site_order, energy=4 * E,   # spins: QMBL counts Pauli units
                instance_id="J1J2/square_16_P_0.5")

`site_order[k]` is the QMBL site (x * ly + y) of MPS site k. Supported sites: SpinHalfSite (any
`conserve`) and SpinHalfFermionSite (any `cons_N`, `cons_Sz`); the local states are taken by label
('up', 'down'; 'empty', 'up', 'down', 'full'), so TeNPy's charge-sorted order does not matter. TeNPy
orders fermions by MPS site with a site's up before its down mode (|full> = c+_up c+_dn |0>), which
is the format's order: no signs change. The MPS must be finite (bc 'finite').

Phonons and bosons: BosonSite alone, or one SpinHalfFermionSite or FermionSite and one BosonSite for every lattice site, in
any order along the chain (split a GroupedSite with psi.group_split() first). `site_order[k]` is the lattice site for both
kinds.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mps_numpy import write_mps  # noqa: E402

LABELS = {"spin-half": ("up", "down"), "fermion": ("empty", "full"), "electron": ("empty", "up", "down", "full")}


def _kind(site) -> str:
    from tenpy.networks.site import BosonSite, FermionSite, SpinHalfFermionSite, SpinHalfSite
    for cls, name in ((SpinHalfSite, "spin-half"), (SpinHalfFermionSite, "electron"), (FermionSite, "fermion"), (BosonSite, "boson")):
        if isinstance(site, cls):
            return name
    raise TypeError(f"site type {type(site).__name__}: use SpinHalfSite, SpinHalfFermionSite, FermionSite or BosonSite")


def _basis(kinds: list) -> str:
    """The format's local basis of a chain with these kinds of sites."""
    found = set(kinds)
    if found in ({"spin-half"}, {"electron"}, {"boson"}):
        return kinds[0]
    if found in ({"electron", "boson"}, {"fermion", "boson"}) and 2 * kinds.count("boson") == len(kinds):
        return ("electron" if "electron" in found else "fermion") + "-phonon-split"
    raise TypeError(f"sites of types {sorted(found)}: one type, or electrons and bosons in equal number")


def _labels(site, kind: str) -> list:
    return [str(m) for m in range(site.dim)] if kind == "boson" else LABELS[kind]


def tenpy_tensors(psi) -> tuple[list, str]:
    """Dense tensors (left, physical, right) in the format's local basis, and the basis name."""
    if psi.bc != "finite":
        raise ValueError("only finite MPS")
    kinds = [_kind(site) for site in psi.sites]
    out = []
    for k, (site, kind) in enumerate(zip(psi.sites, kinds)):
        perm = [site.state_labels[lab] for lab in _labels(site, kind)]
        B = psi.get_B(k, form="Th" if k == 0 else "B").transpose(["vL", "p", "vR"])
        a = B.to_ndarray()[:, perm, :]
        if k == 0:
            a = a * psi.norm
        out.append(a)
    return out, _basis(kinds)


def write_tenpy(path: str, psi, site_order, *, energy: float | None = None, instance_id: str | None = None,
                producer: str | None = None) -> str:
    import tenpy
    tensors, basis = tenpy_tensors(psi)
    if basis.endswith("-split"):                  # the format numbers the phonons L .. 2L - 1
        site_order = [int(i) + (len(tensors) // 2 if _kind(site) == "boson" else 0) for i, site in zip(site_order, psi.sites)]
    return write_mps(path, tensors, site_order, basis, energy=energy, instance_id=instance_id,
                     producer=producer or f"TeNPy {tenpy.__version__}")
