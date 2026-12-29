"""Cross-check of the impurity Hamiltonians (qrec_verify/impurity.py) by DMRG in TeNPy, against VarBench's forkTPS
ground-state energies on the instances without an exact row.

TeNPy builds the same Hamiltonian from the parameters with its own fermion operators (SpinHalfFermionSite, Jordan-
Wigner strings as in tests/test_mps.py), one TeNPy site per spatial orbital in the verifier's order
(impurity orbitals, then the bath orbitals of orbital a = 0 .. M-1); the first block ('down'/'ud_0') is TeNPy's
down spin. The particle number is conserved (N from the rows' dof) and S_z is free (cons_Sz=None) unless --sz is given.
`--hyb conj` uses V* d+ c + h.c. instead of V d+ c + h.c. (the convention question of the spin-orbit case).
With spin-orbit coupling the Kanamori terms take forkTPS's roles (orbital 0's up/down swapped relative to the blocks,
v1.10); `--roles blocks` builds v1.9's refused version (ud_1 = up for every orbital), for comparison.

    python tests/xcheck_impurity_tenpy.py INSTANCE_FILE [--chi 400] [--sweeps 20] [--hyb plain|conj] [--roles forktps|blocks]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run(inst: dict, chi: int = 400, sweeps: int = 20, hyb: str = "plain", log=print, par: dict | None = None,
        n_el: int | None = None, roles: str = "forktps", return_objects: bool = False,
        save_mps: str | None = None, real_soc: bool = False,
        block_parity: bool = False, opposite: bool = False, layout: str = "original",
        compute_variance: bool = True, grouped: bool = False, build_only: bool = False) -> dict:
    """DMRG of the instance's impurity Hamiltonian built in TeNPy (or of `par`, e.g. a truncated bath, with the
    instance's electron number, or n_el). roles: 'forktps' (forkTPS's Kanamori roles with spin-orbit coupling, the
    default) or 'blocks' (ud_1 = up, ud_0 = down for every orbital: v1.9's refused construction)."""
    from tenpy.algorithms import dmrg
    from tenpy.models.lattice import Chain
    from tenpy.models.model import CouplingModel, MPOModel
    from tenpy.networks.mps import MPS as TMPS
    from tenpy.networks.site import SpinHalfFermionSite
    from qrec_verify import impurity as IM
    par = par or IM.read(IM.file_for(inst))
    if hyb == "conj":
        par = dict(par, bath={b: [[(e, np.conj(V)) for e, V in sites] for sites in per] for b, per in par["bath"].items()})
    T = IM.one_body(par)
    M, nb = par["M"], par["Nb"]
    n = M * (1 + nb)
    if (real_soc or block_parity) and not par["soc"]:
        raise ValueError("the extra switches are for SOC")
    if opposite and not block_parity:
        raise ValueError("opposite sector needs block_parity")
    if real_soc:
        # Re(D^dagger H D) on real vectors. Both blocks of orbital 1 and
        # its bath acquire i. Each pair hop involving 1 changes sign.
        phase = np.array([1, 1j, 1] + [1]*nb + [1j]*nb + [1]*nb)
        T = {b: (phase.conj()[:, None] * h * phase[None, :]).real for b, h in T.items()}
    perm = list(range(n))
    if layout != "original":
        if M != 3:
            raise ValueError("alternate layouts require three impurity orbitals")
        energy = np.diag(T[par["blocks"][0]]).real
        baths = list(range(M,n))
        negative = sorted((k for k in baths if energy[k] < -1e-8),key=energy.__getitem__)
        positive = sorted((k for k in baths if energy[k] >= -1e-8),key=energy.__getitem__)
        if layout in ("strong", "alternate"):
            ranks = sorted(baths, key=lambda k: -sum(float(np.linalg.norm(h[:M,k]))**2 for h in T.values()))
            if layout == "strong":
                perm = [0,1,2] + ranks
            else:
                perm = ranks[::2][::-1] + [0,1,2] + ranks[1::2]
        elif layout == "energy":
            perm = negative + [0,1,2] + positive
        elif layout == "arms":
            arms = [sorted(range(M+a*nb,M+(a+1)*nb), key=lambda k: -abs(energy[k])) for a in range(M)]
            perm = arms[0] + [0,1] + arms[1][::-1] + [2] + arms[2][::-1]
        elif layout == "wings":
            def channel(k):
                return (k-M)//nb
            left = [k for k in baths if channel(k)==0 or (channel(k)==1 and k in negative)]
            right = [k for k in baths if k not in left]
            perm = sorted(left,key=lambda k:-abs(energy[k])) + [0,1,2] + sorted(right,key=lambda k:abs(energy[k]))
        else:
            raise ValueError(layout)
        assert sorted(perm)==list(range(n))
        T = {b:h[np.ix_(perm,perm)] for b,h in T.items()}
    pos = [perm.index(i) for i in range(M)]
    N = n_el or IM.n_electrons(inst)
    # SOC spin flips can transfer two between blocks. Their parities survive.
    # With both N and S_z conserved, TeNPy keeps the separate n_up/n_dn sector required by the verifier.
    site = SpinHalfFermionSite(cons_N="N", cons_Sz=("parity" if block_parity else None) if par["soc"] else "Sz")
    lat = Chain(n, site, bc="open", bc_MPS="finite")
    sp = {par["blocks"][0]: ("d", "Cdd", "Cd"), par["blocks"][1]: ("u", "Cdu", "Cu")}
    U, J, Up = par["U"], par["J"], par["Up"]

    class Model(CouplingModel, MPOModel):
        def __init__(self):
            CouplingModel.__init__(self, lat, explicit_plus_hc=False)
            for b, (s, cd, c) in sp.items():
                for i in range(n):
                    if abs(T[b][i, i]) > 0:
                        self.add_onsite_term(float(np.real(T[b][i, i])), i, "N" + s)
                    for j in range(n):
                        if i != j and abs(T[b][i, j]) > 1e-14:
                            # T_ij c+_i c_j, Jordan-Wigner string between i and j
                            # (as tests/test_mps.py: TeNPy 1.1's add_coupling_term inserts no string itself)
                            if i < j:
                                self.add_coupling_term(T[b][i, j], i, j, cd + " JW", c, op_string="JW")
                            else:                   # c+_i c_j = - c_j c+_i with j < i
                                self.add_coupling_term(-T[b][i, j], j, i, c + " JW", cd, op_string="JW")
            # Kanamori roles: TeNPy letter of the "up" and "down" role of impurity orbital m. Without spin-orbit
            # coupling up = block 'up' (TeNPy u), down = TeNPy d. With it, forkTPS's AIM_SpinOrbit.cpp places
            # ud_0[0], ud_1[0], ud_1[1], ud_0[1], ud_1[2], ud_0[2] on its impurity sites 1..6 and writes the
            # interaction by site position (odd = up, even = down), so orbital 0's roles are swapped:
            # up = ud_0 (TeNPy d) for m = 0, ud_1 (TeNPy u) for m = 1, 2.
            if par["soc"] and roles == "forktps":
                rup = ["d" if m == 0 else "u" for m in range(M)]
            else:
                rup = ["u"] * M
            rdn = ["d" if r == "u" else "u" for r in rup]

            def cd(s):
                return "Cdu" if s == "u" else "Cdd"

            def c(s):
                return "Cu" if s == "u" else "Cd"

            for m in range(M):
                self.add_onsite_term(U, pos[m], "NuNd")
            for m in range(M):
                for mp in range(M):
                    if m == mp:
                        continue
                    lo, hi = sorted((pos[m], pos[mp]))

                    def pair(J_, op_m, op_mp):
                        # op_m on m, op_mp on mp: both bosonic (even), so they commute and need no string
                        self.add_coupling_term(J_, lo, hi, op_m if lo == pos[m] else op_mp, op_mp if lo == pos[m] else op_m)
                    pair(Up, "N" + rup[m], "N" + rdn[mp])
                    if mp > m:
                        pair(Up - J, "N" + rup[m], "N" + rup[mp])
                        pair(Up - J, "N" + rdn[m], "N" + rdn[mp])
                    if J:
                        # -J d+_m,up d_m,dn d+_m',dn d_m',up ; +J d+_m,up d+_m,dn d_m',dn d_m',up
                        pair(-J, f"{cd(rup[m])} {c(rdn[m])}", f"{cd(rdn[mp])} {c(rup[mp])}")
                        Jpair = -J if real_soc and 1 in (m, mp) else J
                        pair(Jpair, f"{cd(rup[m])} {cd(rdn[m])}", f"{c(rdn[mp])} {c(rup[mp])}")
            if grouped:
                from experiments.impurity.star import grouped_mpo
                op = grouped_mpo(self, perm, M)
            else:
                op = self.calc_H_MPO()
            MPOModel.__init__(self, lat, op)

    t0 = time.perf_counter()
    model = Model()
    build_s = time.perf_counter() - t0
    if build_only:
        return model, perm
    # initial product state with N electrons: fill the lowest bath levels first
    T0 = T[par["blocks"][0]]
    order = np.argsort(np.real(np.diag(T0)))
    occ = ["empty"] * n
    k = 0
    for i in order:
        if k + 2 <= N:
            occ[i] = "full"
            k += 2
    for i in order:
        if k < N and occ[i] == "empty":
            occ[i] = "up"
            k += 1
    if opposite:
        if N % 2 or N == 0 or N == 2*n:
            raise ValueError("need an even, nontrivial charge sector")
        occ[order[N//2 - 1]] = "up"
        occ[order[N//2]] = "up"
    psi = TMPS.from_product_state(lat.mps_sites(), occ, bc="finite", dtype=complex if par["soc"] and not real_soc else float)
    params = {"mixer": True, "max_E_err": 1e-12, "trunc_params": {"chi_max": chi, "svd_min": 1e-12},
              "max_sweeps": sweeps, "min_sweeps": min(6, sweeps),
              "max_trunc_err": 1.0}   # TeNPy 1.1 aborts above 1e-4 by default; the variance reports the truncation
    tick = time.perf_counter()
    cpu = time.process_time()
    info = dmrg.run(psi, model, params)
    solve_s = time.perf_counter() - tick
    cpu_s = time.process_time() - cpu
    E = float(np.real(info["E"]))
    log(json.dumps({"instance": inst["instance_id"], "energy": E, "hyb": hyb, "stage": "dmrg done"}))
    if real_soc and any(np.issubdtype(psi.get_B(k).dtype, np.complexfloating) for k in range(n)):
        raise ValueError("real variational search produced complex tensors")
    if save_mps and real_soc:
        from adapters.mps_tenpy import tenpy_tensors
        from adapters.mps_numpy import write_mps
        tensors, basis = tenpy_tensors(psi)
        for k, z in enumerate(phase[perm]):
            if z != 1:
                tensors[k] = tensors[k] * np.array([1, z, z, z*z])[None, :, None]
        write_mps(save_mps, tensors, perm, basis, energy=float(model.H_MPO.expectation_value(psi).real),
                  instance_id=inst["instance_id"], producer=f"TeNPy real SOC chi{chi}, parity={block_parity}")
    elif save_mps:
        sys.path.insert(0, str(ROOT / "adapters"))
        from mps_tenpy import write_tenpy
        write_tenpy(save_mps, psi, perm, energy=E, instance_id=inst["instance_id"],
                    producer=f"TeNPy DMRG chi{chi}, {sweeps} sweeps, xcheck_impurity_tenpy.py")
        log(json.dumps({"instance": inst["instance_id"], "stage": "mps written", "path": save_mps}))
    H2 = model.H_MPO.variance(psi) if compute_variance and hasattr(model.H_MPO, "variance") else None
    out = {"instance": inst["instance_id"], "energy": E, "chi": chi, "variance": None if H2 is None else float(np.real(H2)),
           "N": float(np.sum(psi.expectation_value("Ntot"))), "Sz": float(np.real(np.sum(psi.expectation_value("Sz")))),
           "hyb": hyb, "roles": roles if par["soc"] else "spin", "wall_s": time.perf_counter() - t0,
           "varbench": sorted(r["energy"] for r in inst["rows"] if r.get("bound_type") == "variational")[:1]}
    out.update(grouped=grouped, width=max(model.H_MPO.chi), build_s=build_s, solve_s=solve_s, cpu_s=cpu_s,
               sweeps_done=int(info["sweep_statistics"]["sweep"][-1]))
    log(json.dumps(out))
    if return_objects:
        out["_objects"] = (model, psi)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance_file")
    ap.add_argument("--chi", type=int, default=400)
    ap.add_argument("--sweeps", type=int, default=20)
    ap.add_argument("--hyb", default="plain", choices=("plain", "conj"))
    ap.add_argument("--roles", default="forktps", choices=("forktps", "blocks"))
    ap.add_argument("--layout", choices=["original", "arms", "energy", "wings", "strong", "alternate"], default="original")
    ap.add_argument("--real-soc", action="store_true")
    ap.add_argument("--block-parity", action="store_true")
    ap.add_argument("--opposite", action="store_true")
    ap.add_argument("--save-mps", default=None)
    a = ap.parse_args()
    run(json.load(open(a.instance_file)), a.chi, a.sweeps, a.hyb, roles=a.roles, save_mps=a.save_mps, real_soc=a.real_soc,
        block_parity=a.block_parity, opposite=a.opposite, layout=a.layout)
