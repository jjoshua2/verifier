"""Write a block2 MPS (pyblock2's DMRGDriver) of hydrogen in a Gaussian basis to the verifier's file format.

    from adapters.mps_block2 import write_block2
    write_block2("state.h5", driver, ket, orbitals=C, energy=E, instance_id="Hchain/chain_10_O_R1.8_ccpvtz")

`driver` with symm_type SU2 or SZ, `ket` its MPS with one root, `orbitals` (n_ao, n_sites) the orbitals of the integrals
the DMRG was run with, in pyscf's atomic orbitals (None: the verifier's Loewdin orbitals, all of them). An SU(2) state is
expanded to one with definite (N_up, N_dn) on every bond; its bond dimension grows by a factor of 2 to 3. If the driver
reordered the orbitals, pass `site_order` = the orbital (column of `orbitals`) at each chain position. Tested with
block2 0.5.4. (On a chain in x -> -x, y -> -y irreps the point group of the driver is dropped: only the particle numbers
matter to the file.)
"""

from __future__ import annotations

import numpy as np

from .mps_numpy import write_mps

LOCAL = {(0, 0): 0, (1, 1): 1, (1, -1): 2, (2, 0): 3}        # block2 (N, 2 S_z) -> [empty, up, down, up+down]


def block2_tensors(driver, ket) -> list:
    """Dense tensors (left bond, 4, right bond) in the format's local basis."""
    from pyblock2.algebra.io import MPSTools
    from pyblock2.driver.core import SymmetryTypes
    ket = driver.copy_mps(ket, tag="QMBL-EXPORT")
    if ket.dot != 1:
        ket = driver.adjust_mps(ket, dot=1)[0]
    if SymmetryTypes.SU2 in driver.symm_type:
        ket = driver.mps_change_to_sz(ket, "QMBL-EXPORT-SZ")
    blocks = MPSTools.from_block2(ket).tensors
    n = len(blocks)

    def label(q):
        return int(q.n), int(q.twos), int(q.pg)

    offset, size, sites = [{} for _ in range(n + 1)], [0] * (n + 1), []
    for k, t in enumerate(blocks):
        site = []
        for b in t.blocks:
            a, q = np.asarray(b.reduced), [label(x) for x in b.q_labels]
            if k == 0 and a.ndim == 2:
                q, a = ["left end"] + q, a[None]
            elif k == n - 1 and a.ndim == 2:
                q, a = q + ["right end"], a[..., None]
            for bond, c, d in ((k, q[0], a.shape[0]), (k + 1, q[2], a.shape[2])):
                if c not in offset[bond]:
                    offset[bond][c] = size[bond]
                    size[bond] += d
            site.append((q, a))
        sites.append(site)
    out = []
    for k, site in enumerate(sites):
        A = np.zeros((size[k], 4, size[k + 1]))
        for q, a in site:
            i, j = offset[k][q[0]], offset[k + 1][q[2]]
            A[i:i + a.shape[0], LOCAL[q[1][:2]], j:j + a.shape[2]] = a[:, 0, :]
        out.append(A)
    return out


def write_block2(path: str, driver, ket, *, orbitals=None, site_order=None, energy: float | None = None,
                 instance_id: str | None = None, producer: str = "block2") -> str:
    tensors = block2_tensors(driver, ket)
    order = range(len(tensors)) if site_order is None else site_order
    return write_mps(path, tensors, order, "electron", energy=energy, instance_id=instance_id, producer=producer,
                     orbitals=orbitals)
