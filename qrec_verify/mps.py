"""Exact evaluation of a matrix product state (MPS) submitted as a file (format: MPS_FORMAT.md).

The verifier reads the tensors, builds the instance's Hamiltonian as a matrix product operator (MPO)
itself, from its own bond lists (`hamiltonians.square_bonds`, and since v1.9 `hamiltonians.spin_lattice` for
every spin lattice) and in the file's site order, with
Jordan-Wigner strings for fermions, and contracts <psi|H|psi> / <psi|psi> exactly. No energy, operator
or Hamiltonian from the submitter enters the result. Further gates: the state's particle numbers (or
total S^z) must be those of the instance's sector, a stated energy must be reproduced, and a sample
drawn from the MPS (perfect sampling) must give the same energy with NetKet's Hamiltonian
(`hamiltonians.build`), which uses its own fermion ordering. numpy and h5py only, except the sampling
check, which needs NetKet.

Conventions of the MPO (MPS_FORMAT.md states them for submitters):
- site k of the chain is lattice site order[k], i = x * ly + y;
- spin-half: local index 0 = up (S^z = +1/2, NetKet's +1), 1 = down;
- electron: local index n_up + 2 n_dn, i.e. [empty, up, down, up+down], with
  |up+down> = c+_up c+_dn |0>; a Fock state of the chain is
  c+_(0,up)^n c+_(0,dn)^n c+_(1,up)^n ... |0>, the creation operators ordered by chain position and,
  within a site, up before down.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import instance as I, mps_blocks as B, mps_bosons as MB
from .hamiltonians import square_bonds

FORMAT = "qmbl-mps"
FORMAT_VERSION = 1
BASES = {"spin-half": 2, "electron": 4}
LIMITS = {"max_gb": 48.0,          # peak memory of the contraction
          "max_tflop": 2000.0,     # floating-point operations of <H>, in 1e12
          "max_gb_variance": 24.0,  # <H^2> needs chi^2 D^2; above this it is skipped (not a gate)
          "max_gb_sampling": 8.0}   # the sampling cross-check holds all tensors and right environments
SECTOR_TOL = 1e-8                  # <(N - N0)^2>, summed over the conserved charges
CLAIM_RTOL = 1e-8                  # stated energy vs the verifier's, relative
SAMPLING_Z = 4.0                   # sampled mean vs exact energy, in standard errors
ROUNDING_SPREAD = 1e-11            # phonons and bosons: a relative spread of local energies below this counts as zero


def basis_for(inst: dict, found: str | None = None) -> str:
    """The local basis of an instance. Phonon models have two, and the file's choice `found` counts if it is one of them."""
    if inst["model"] in ("J1J2", "Heisenberg", "ShastrySutherland", "TFIsing"):
        return "spin-half"
    if inst["model"] in ("Hubbard", "tJ", "Impurity"):
        return "electron"
    if inst["model"] in I.MOLECULE_MODELS:       # Gaussian basis: mps_chem.py, no MPO
        from . import chem
        if chem.is_chem(inst):
            return "electron"
        raise ValueError("hydrogen without a basis (basis none) has no orbitals for an MPS")
    if inst["model"] in I.BOSON_MODELS:
        bases = MB.bases_for(inst)
        return found if found in bases else bases[0]
    raise ValueError(f"model {inst['model']} has no MPS route yet")


# ------------------------------------------------------------------ file

@dataclass
class MPSFile:
    path: str
    sha256: str
    basis: str
    n_sites: int
    order: np.ndarray                 # order[k] = lattice site of chain position k
    bond_dims: list                   # chi_0 = 1, ..., chi_N = 1
    dtype: str
    attrs: dict = field(default_factory=dict)
    orbitals: np.ndarray | None = None        # hydrogen: the state's own orbitals (n_ao, n_sites)
    stored_dims: list | None = None           # physical dimension of every tensor in the file
    pads: list | None = None                  # phonons and bosons: empty local states added to every tensor

    @property
    def local_dims(self) -> list:
        """Physical dimension of the tensors as `tensor` returns them."""
        dims = self.stored_dims or [BASES[self.basis]] * self.n_sites
        return [d + p for d, p in zip(dims, self.pads)] if self.pads else list(dims)

    def _ready(self, a: np.ndarray, k: int) -> np.ndarray:
        a = _as_working(a)
        return np.pad(a, ((0, 0), (0, self.pads[k]), (0, 0))) if self.pads and self.pads[k] else a

    def tensor(self, k: int) -> np.ndarray:
        import h5py
        with h5py.File(self.path, "r") as f:
            return self._ready(f["tensors"][str(k)][()], k)

    def read_gb(self, k: int) -> float:
        """Memory for `tensor(k)`, from the shapes: the numbers in the file, in double precision and with the empty states, and what the
        charges of its right bond need for a moment."""
        size = self.bond_dims[k] * self.bond_dims[k + 1] * (16 if self.dtype == "complex128" else 8)
        return (size * (2 * self.stored_dims[k] + self.local_dims[k]) + 150 * self.bond_dims[k + 1]) / 1e9

    def tensors(self) -> list:
        import h5py
        with h5py.File(self.path, "r") as f:
            return [self._ready(f["tensors"][str(k)][()], k) for k in range(self.n_sites)]

    @property
    def chi_max(self) -> int:
        return int(max(self.bond_dims))


def _as_working(a: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(a):
        return np.ascontiguousarray(a, dtype=np.complex128)
    return np.ascontiguousarray(a, dtype=np.float64)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _attr(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    return v


def load(path: str, inst: dict | None = None) -> MPSFile:
    """Open and validate a file; the tensors stay on disk (read site by site). Raises ValueError
    with the reason when the file does not follow MPS_FORMAT.md or does not fit the instance."""
    import h5py
    with h5py.File(path, "r") as f:
        attrs = {k: _attr(v) for k, v in f.attrs.items()}
        if attrs.get("format") != FORMAT:
            raise ValueError(f"attribute format must be {FORMAT!r}, found {attrs.get('format')!r}")
        if int(attrs.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(f"format_version must be {FORMAT_VERSION}")
        basis = attrs.get("local_basis")
        if basis not in BASES and basis not in MB.ELECTRONS:
            raise ValueError(f"local_basis must be one of {sorted(BASES) + sorted(MB.ELECTRONS)}, found {basis!r}")
        d = BASES.get(basis)                      # None: mps_bosons.check_dims
        if "site_order" not in f or "tensors" not in f:
            raise ValueError("the file needs a dataset 'site_order' and a group 'tensors'")
        order = np.asarray(f["site_order"][()]).astype(np.int64).ravel()
        n = len(order)
        if int(attrs.get("n_sites", n)) != n:
            raise ValueError("n_sites does not match the length of site_order")
        if sorted(order.tolist()) != list(range(n)):
            raise ValueError("site_order must be a permutation of 0..n_sites-1")
        g = f["tensors"]
        names = set(g.keys())
        if names != {str(k) for k in range(n)}:
            raise ValueError(f"group 'tensors' must hold datasets '0'..'{n - 1}'")
        dims, local, dtypes = [1], [], set()
        for k in range(n):
            ds = g[str(k)]
            if len(ds.shape) != 3:
                raise ValueError(f"tensor {k}: shape {ds.shape}, expected (left bond, physical, right bond)")
            cl, dk, cr = ds.shape
            if d is not None and dk != d:
                raise ValueError(f"tensor {k}: physical dimension {dk}, {basis} needs {d}")
            local.append(int(dk))
            if cl != dims[-1]:
                raise ValueError(f"tensor {k}: left bond {cl} does not match the right bond {dims[-1]} of tensor {k - 1}")
            dims.append(cr)
            kind = ds.dtype.kind
            if kind not in "fc" or ds.dtype.itemsize not in (4, 8, 16):
                raise ValueError(f"tensor {k}: dtype {ds.dtype}; use float64 or complex128")
            dtypes.add(str(ds.dtype))
        if dims[-1] != 1:
            raise ValueError(f"the last tensor's right bond is {dims[-1]}, must be 1")
        if d is None:
            MB.check_dims(basis, order, local)
        orbitals = np.asarray(f["orbitals"][()]) if "orbitals" in f else None
    if inst is not None:
        want = basis_for(inst, basis)
        if basis != want:
            raise ValueError(f"instance {inst['instance_id']} needs local_basis {want!r}, file has {basis!r}")
        if inst["model"] in I.MOLECULE_MODELS:
            from . import chem
            nao = int(chem.molecule(inst).nao)
            if n > chem.MAX_ORBITALS:
                raise ValueError(f"{n} orbitals; the verifier takes at most {chem.MAX_ORBITALS}: write the state in fewer "
                                 "orbitals of its own (dataset 'orbitals')")
            if orbitals is None and n != nao:
                raise ValueError(f"file has {n} sites, the basis has {nao} orbitals: a state in fewer orbitals needs the "
                                 "dataset 'orbitals'")
            if orbitals is not None:
                if orbitals.ndim != 2 or orbitals.shape[1] != n:
                    raise ValueError(f"dataset 'orbitals' has shape {orbitals.shape}, expected ({nao}, {n})")
                orbitals = chem.orthonormal_orbitals(orbitals, chem.molecule(inst).intor("int1e_ovlp"))
        elif orbitals is not None:
            raise ValueError("dataset 'orbitals' is for hydrogen in a Gaussian basis only")
        else:
            want_n = int(inst["n_sites"])
            if inst["model"] == "Impurity":
                from . import impurity as IM
                par = IM.read(IM.file_for(inst))
                want_n = int(par["M"] * (1 + par["Nb"]))     # spatial orbitals; each carries both blocks
            elif inst["model"] in I.BOSON_MODELS:
                want_n = MB.chain_length(inst, basis)
            if n != want_n:
                raise ValueError(f"file has {n} sites, instance {inst['instance_id']} needs {want_n}")
        iid = attrs.get("instance_id")
        if iid and iid != inst["instance_id"]:
            raise ValueError(f"file is for instance {iid!r}, not {inst['instance_id']!r}")
    dtype = "complex128" if any("complex" in t for t in dtypes) else "float64"
    return MPSFile(str(path), file_sha256(path), basis, n, order, dims, dtype, attrs, orbitals, local,
                   MB.pads(basis, order) if d is None else None)


# ------------------------------------------------------------------ local operators

def local_ops(basis: str) -> dict:
    """Matrices O[out, in] in the file's local basis."""
    if basis == "spin-half":
        sz = np.diag([1.0, -1.0])
        sp = np.array([[0.0, 1.0], [0.0, 0.0]])        # |up><down|
        return {"I": np.eye(2), "F": np.eye(2), "z": sz, "+": sp, "-": sp.T.copy(), "Sz": sz / 2,
                "x": sp + sp.T}
    a_up = np.zeros((4, 4))
    a_up[0, 1] = a_up[2, 3] = 1.0                       # |0><up|, |dn><updn|
    a_dn = np.zeros((4, 4))
    a_dn[0, 2] = a_dn[1, 3] = 1.0                       # |0><dn|, |up><updn|
    p_up, p_dn = np.diag([1.0, -1.0, 1.0, -1.0]), np.diag([1.0, 1.0, -1.0, -1.0])
    n_up, n_dn = np.diag([0.0, 1.0, 0.0, 1.0]), np.diag([0.0, 0.0, 1.0, 1.0])
    return {"I": np.eye(4), "F": p_up @ p_dn, "a_up": a_up, "a_dn": a_dn, "p_up": p_up, "p_dn": p_dn,
            "n_up": n_up, "n_dn": n_dn, "n": n_up + n_dn, "nn": n_up @ n_dn}


# ------------------------------------------------------------------ Hamiltonian as an MPO

@dataclass
class MPO:
    W: list                 # W[k][a, b] = operator (d x d, [out, in]); shape (Dl, Dr, d, d)
    start: int = 0          # left boundary picks row `start` of W[0]
    done: int = 1           # <H> is the `done` component at the right end, <psi|psi> the `start` one
    description: str = ""
    charge: MPO | None = None        # phonons and bosons: the operator of the sector, made with this one
    gb: float = 0.0                  # and the memory of both with their local operators

    @property
    def bond_dims(self) -> list:
        return [w.shape[0] for w in self.W] + [self.W[-1].shape[1]]


def hamiltonian_terms(inst: dict, overrides: dict | None = None) -> tuple[str, list, list]:
    """The instance's Hamiltonian as (basis, onsite, pairs) on lattice sites, from the verifier's
    bond lists. onsite: (i, op name, coef); pairs: (i, j, kind, coef), kind 'heis' (Pauli s_i.s_j),
    'hop' (sum_sigma c+_i c_j + h.c.) or 'nn' (n_i n_j). Spin models take their bonds from
    hamiltonians.spin_lattice, the same lists the sampled Hamiltonian is built from."""
    from . import hamiltonians as Hm
    model = inst["model"]
    overrides = overrides or {}
    if model in ("J1J2", "Heisenberg", "ShastrySutherland"):
        sl = Hm.spin_lattice(inst, overrides)
        pairs = [(i, j, "heis", sl["J1"]) for i, j, _ in sl["nn"]]
        if sl["J2"] != 0:
            pairs += [(i, j, "heis", sl["J2"]) for i, j, _ in sl["nnn"]]
        return "spin-half", [], pairs
    if model == "tJ":               # (v1.9) qrec_verify/tj.py: projected hops and J (S.S - n n / 4)
        from . import tj
        p = tj.params(inst)
        cl = tj.cluster(inst)
        pairs = [(i, j, "tjhop", -a) for i, j, a in tj.hop_bonds(p, cl)]
        if p["J"]:
            pairs += [(i, j, "tjJ", p["J"]) for i, j, _ in cl["nn"]]
        return "electron", [], pairs
    if model == "TFIsing":          # (v1.9) -sum sz sz - h sum sx, hamiltonians.tfising_bonds
        n, nn, h, _, _ = Hm.tfising_bonds(inst)
        h = overrides.get("h", h)
        onsite = [(i, "x", -h) for i in range(n)] if h != 0 else []
        return "spin-half", onsite, [(i, j, "zz", -1.0) for i, j, _ in nn]
    lx, ly = I.lattice_dims(inst)
    axes = I.boundary_axes(inst)
    nn, nnn = square_bonds(lx, ly, axes)
    if model == "Hubbard":
        hp = I.hubbard_params(inst)
        hp.update(overrides)
        pairs = []
        for bonds, t in ((nn, hp["t1"]), (nnn, hp["t2"])):
            if t != 0:
                pairs += [(i, j, "hop", -t * s) for i, j, s in bonds]     # hamiltonians.hubbard: -t s_b
        for bonds, V in ((nn, hp["V1"]), (nnn, hp["V2"])):
            if V != 0:
                pairs += [(i, j, "nn", V) for i, j, _ in bonds]
        onsite = [(i, "nn", hp["U"]) for i in range(lx * ly)] if hp["U"] != 0 else []
        return "electron", onsite, pairs
    raise ValueError(f"model {model} has no MPS route yet")


# Pair terms as sums of (left operator carried with a string, right operator, factor). With modes
# ordered (k, up), (k, dn), (k+1, up), ... and p < q chain positions:
#   c+_(p,up) c_(q,up) = [a+_up P_dn]_p F...F [a_up]_q        c+_(q,up) c_(p,up) = [a_up P_dn]_p F..F [a+_up]_q
#   c+_(p,dn) c_(q,dn) = [a+_dn]_p F...F [P_up a_dn]_q        c+_(q,dn) c_(p,dn) = [a_dn]_p F..F [P_up a+_dn]_q
# with F = P_up P_dn the site parity on every site strictly between p and q.
def _pair_channels(basis: str, ops: dict) -> dict:
    if basis == "spin-half":
        return {"heis": [("z", ops["z"], ops["z"], 1.0, False), ("+", ops["+"], ops["-"], 2.0, False),
                         ("-", ops["-"], ops["+"], 2.0, False)],
                "zz": [("zz", ops["z"], ops["z"], 1.0, False)]}
    au, ad, pu, pd = ops["a_up"], ops["a_dn"], ops["p_up"], ops["p_dn"]
    qu, qd = np.eye(4) - ops["n_up"], np.eye(4) - ops["n_dn"]
    sp = np.zeros((4, 4))
    sp[1, 2] = 1.0                                       # |up><dn|
    sz = 0.5 * (ops["n_up"] - ops["n_dn"])
    return {"hop": [("cu+", au.T @ pd, au, 1.0, True), ("cu-", au @ pd, au.T, 1.0, True),
                    ("cd+", ad.T, pu @ ad, 1.0, True), ("cd-", ad, pu @ ad.T, 1.0, True)],
            "nn": [("n", ops["n"], ops["n"], 1.0, False)],
            # (v1.9) t-J: the hops times the projector (1 - n_-s) on both sites (P c+_p c_q P; on the source site it
            # is 1 anyway), and J (S.S - n n / 4) with S+ = |up><dn| (bosonic, no string)
            "tjhop": [("tu+", qd @ au.T @ pd, qd @ au, 1.0, True), ("tu-", qd @ au @ pd, qd @ au.T, 1.0, True),
                      ("td+", qu @ ad.T, qu @ pu @ ad, 1.0, True), ("td-", qu @ ad, qu @ pu @ ad.T, 1.0, True)],
            "tjJ": [("S+", sp, sp.T, 0.5, False), ("S-", sp.T, sp, 0.5, False), ("Sz", sz, sz, 1.0, False),
                    ("nq", ops["n"], ops["n"], -0.25, False)]}


def _op_key(op: np.ndarray, fermionic: bool):
    """Hashable identity of one local channel operator (plus its parity class)."""
    a = np.ascontiguousarray(op)
    return fermionic, a.dtype.str, a.shape, a.tobytes()


def _physical_electron_ops(ops: dict) -> dict:
    """Physical one-site creation/annihilation matrices in the file's local up-before-down ordering.

    mps.local_ops gives bare matrices. The down operators need the up-parity factor: with
    |up+down> = c+_up c+_dn |0>, c_dn |up+down> = -|up>. Even local products built from these
    matrices have the correct signs inside a site; odd hopping channels use mps's established
    Jordan-Wigner decomposition instead.
    """
    au, ad, pu = ops["a_up"], ops["a_dn"], ops["p_up"]
    cu, cd = au, pu @ ad
    cud, cdd = au.T, pu @ ad.T
    return {"c_up": cu, "c_dn": cd, "cdag_up": cud, "cdag_dn": cdd,
            "n_up": cud @ cu, "n_dn": cdd @ cd}


def build_impurity_mpo(inst: dict, order, par: dict | None = None, *, group_bath: bool = True) -> MPO:
    """Finite-state-machine MPO of an Anderson impurity instance, one MPS site per spatial orbital.

    The two NetKet/forkTPS blocks are the two fermionic modes of a site: the first block
    (down/ud_0) is the file format's "down" mode and the second block (up/ud_1) its "up" mode.
    One-body terms use the same Jordan-Wigner channels as the Hubbard builder, but each directed
    term is emitted separately so complex Hermitian coefficients are represented exactly. Kanamori
    density, spin-flip and pair-hopping terms are even on each impurity orbital, so they carry no
    inter-site string; their one-site matrices are built in the canonical local mode ordering.
    """
    from . import impurity as IM

    par = par or IM.read(IM.file_for(inst))
    T = IM.one_body(par)
    M, nb = par["M"], par["Nb"]
    n = int(M * (1 + nb))
    order = np.asarray(order)
    if len(order) != n:
        raise ValueError(f"Impurity MPS order has {len(order)} sites; the instance needs {n} spatial orbitals")
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    ops = local_ops("electron")
    pop = _physical_electron_ops(ops)

    def physical_c(mode: str, create: bool) -> np.ndarray:
        return pop[("cdag_" if create else "c_") + mode]

    def number_op(mode: str) -> np.ndarray:
        return pop["n_" + mode]

    # Established odd hopping channels of _pair_channels. '+' represents c+_p c_q and '-' c+_q c_p
    # for chain positions p < q; coefficients are assigned per directed term below.
    au, ad, pu, pd = ops["a_up"], ops["a_dn"], ops["p_up"], ops["p_dn"]
    hop = {
        "up": {
            "+": (au.T @ pd, au),
            "-": (au @ pd, au.T),
        },
        "dn": {
            "+": (ad.T, pu @ ad),
            "-": (ad, pu @ ad.T),
        },
    }
    block_mode = {0: "dn", 1: "up"}      # first block is the file's down mode, second its up mode

    onsite_at = [np.zeros((4, 4), dtype=complex) for _ in range(n)]
    pair_channels = []       # (p, q, left op, right op, coefficient, fermionic)

    def add_even(i: int, j: int, op_i: np.ndarray, op_j: np.ndarray, coef: complex):
        pi, pj = int(pos[i]), int(pos[j])
        if pi == pj:
            raise ValueError("an impurity pair term joins an orbital to itself")
        if pi < pj:
            pair_channels.append((pi, pj, op_i, op_j, coef, False))
        else:
            pair_channels.append((pj, pi, op_j, op_i, coef, False))

    # One-body part: diagonal onsite, every directed off-diagonal term once. The matrices T[block]
    # are Hermitian, so the reverse-directed term carries the required conjugate coefficient.
    for s, b in enumerate(par["blocks"]):
        mode = block_mode[s]
        for i in range(n):
            if abs(T[b][i, i]) > 1e-14:
                onsite_at[int(pos[i])] += T[b][i, i] * number_op(mode)
            for j in range(n):
                if i == j or abs(T[b][i, j]) <= 1e-14:
                    continue
                pi, pj = int(pos[i]), int(pos[j])
                direction = "+" if pi < pj else "-"
                lop, rop = hop[mode][direction]
                p, q = sorted((pi, pj))
                pair_channels.append((p, q, lop, rop, T[b][i, j], True))

    # Kanamori interaction, exactly the ordered sums of qrec_verify.impurity.terms. Roles are block
    # indices; block 0/1 map to the file's down/up modes as above.
    U, J, Up = par["U"], par["J"], par["Up"]
    rup, rdn = IM.roles(par)

    def role_mode(role_block: int) -> str:
        return block_mode[role_block]

    for m in range(M):
        onsite_at[int(pos[m])] += U * (number_op(role_mode(rup[m])) @ number_op(role_mode(rdn[m])))
    for m in range(M):
        for mp in range(M):
            if m == mp:
                continue
            add_even(m, mp, number_op(role_mode(rup[m])), number_op(role_mode(rdn[mp])), Up)
            if mp > m:
                for rr in (rup, rdn):
                    add_even(m, mp, number_op(role_mode(rr[m])), number_op(role_mode(rr[mp])), Up - J)
            if J:
                # -J c+_(m,u) c_(m,d) c+_(mp,d) c_(mp,u)
                sf_m = physical_c(role_mode(rup[m]), True) @ physical_c(role_mode(rdn[m]), False)
                sf_mp = physical_c(role_mode(rdn[mp]), True) @ physical_c(role_mode(rup[mp]), False)
                add_even(m, mp, sf_m, sf_mp, -J)
                # +J c+_(m,u) c+_(m,d) c_(mp,d) c_(mp,u)
                pc_m = physical_c(role_mode(rup[m]), True) @ physical_c(role_mode(rdn[m]), True)
                pa_mp = physical_c(role_mode(rdn[mp]), False) @ physical_c(role_mode(rup[mp]), False)
                add_even(m, mp, pc_m, pa_mp, J)

    def nonzero_imag(x) -> bool:
        return bool(np.iscomplexobj(x) and np.any(np.imag(x) != 0.0))

    complex_needed = any(nonzero_imag(x) for x in onsite_at)
    complex_needed = complex_needed or any(nonzero_imag(lop) or nonzero_imag(rop) or nonzero_imag(coef)
                                           for _, _, lop, rop, coef, _ in pair_channels)
    dtype = np.complex128 if complex_needed else np.float64
    if not complex_needed:
        onsite_at = [np.asarray(x.real, dtype=float) for x in onsite_at]
        pair_channels = [(p, q, lop, rop, float(np.real(coef)), ferm)
                         for p, q, lop, rop, coef, ferm in pair_channels]
    # A bath to the left of an impurity has just one local source per
    # directed hop, but many sources share the same destination operator.
    # Sum their weighted openings, propagate F and close ONCE there.
    # Otherwise share one opening and weight each closing as before.
    # Keeping the two kinds separate prevents spurious cross terms.
    opening, closing, fermionic = {}, {}, {}
    for p, q, lop, rop, coef, ferm in pair_channels:
        if group_bath and ferm and order[p] >= M and order[q] < M:
            key = (q, 1, _op_key(rop, ferm))
            opening.setdefault(key, []).append((p, coef, lop))
            closing[key] = [(q, 1, rop)]
        else:
            key = (p, 0, _op_key(lop, ferm))
            opening[key] = [(p, 1, lop)]
            closing.setdefault(key, []).append((q, coef, rop))
        fermionic[key] = ferm
    first = {key: min(p for p, *_ in v) for key, v in opening.items()}
    last = {key: max(q for q, *_ in v) for key, v in closing.items()}
    keys = sorted(opening)
    cut = [[key for key in keys if first[key] <= k < last[key]] for k in range(n)]
    W = []
    for k in range(n):
        lch = cut[k - 1] if k > 0 else []
        rch = cut[k]
        li = {key: 2 + a for a, key in enumerate(lch)}
        ri = {key: 2 + a for a, key in enumerate(rch)}
        w = np.zeros((2 + len(lch), 2 + len(rch), 4, 4), dtype=dtype)
        w[0, 0] = ops["I"]
        w[1, 1] = ops["I"]
        w[0, 1] = onsite_at[k]
        for key in rch:
            for p, c, lop in opening[key]:
                if p == k:
                    w[0, ri[key]] += c * lop
        for key in lch:
            if key in ri:
                w[li[key], ri[key]] = ops["F"] if fermionic[key] else ops["I"]
            for q, c, rop in closing[key]:
                if q == k:
                    w[li[key], 1] += c * rop
        W.append(w)
    W[0] = W[0][:1]
    W[-1] = W[-1][:, :2]
    return MPO(W, 0, 1, f"{inst['instance_id']}: impurity MPO, {len(pair_channels)} directed/even pair terms, "
                        f"max D {max(w.shape[1] for w in W)}")


def mpo_for(inst: dict, mps: MPSFile, max_gb: float = LIMITS["max_gb"]) -> MPO:
    """The instance's MPO in the order and the local basis of a file. For phonons and bosons everything made for it and for the
    sector's operator may take max_gb (mps_bosons.Budget)."""
    if inst["model"] not in I.BOSON_MODELS:
        return build_mpo(inst, mps.order)
    budget, targets = MB.Budget(max_gb), MB.targets(inst)
    at = MB.sites(mps.basis, mps.order, mps.local_dims, budget)
    W = MB.build_mpo(inst, mps.basis, mps.order, at, budget)
    charge = deviation_mpo(MB.charge_operators(at, targets, budget), list(targets.values()), budget.take)
    return MPO(W, 0, 1, f"{inst['instance_id']}: {mps.basis}, max D {max(w.shape[1] for w in W)}", charge, budget.held / 1e9)


def assemble(onsite_at: list, closing: dict, left_op: dict, fermionic: dict, eye: list, string: list, room=None) -> list:
    """The finite-state machine of sum_k onsite_at[k] + sum over channels (p, name) of left_op at p times the closing operators
    [(q, coef, op)] at q > p. In between, a fermionic channel carries string[k], any other eye[k].

    With `room` equal tensors are one object, recognised by their parts before they are made, and room(bytes, more bytes for a
    moment) is called before each new one. The operators must then be the same objects at equal positions."""
    # open channels on the bond right of position k
    n = len(onsite_at)
    last = {key: max(q for q, *_ in v) for key, v in closing.items()}
    keys = sorted(closing)
    cut = [[key for key in keys if key[0] <= k < last[key]] for k in range(n)]
    W, made = [], {}
    for k in range(n):
        lch = cut[k - 1] if k > 0 else []
        rch = cut[k]
        li = {key: 2 + a for a, key in enumerate(lch)}
        ri = {key: 2 + a for a, key in enumerate(rch)}
        shape = (2 + len(lch), 2 + len(rch)) + onsite_at[k].shape
        if room is not None:
            parts = (k == 0, k == n - 1, shape, id(onsite_at[k]), id(eye[k]), id(string[k]),
                     tuple((ri[key], id(left_op[key])) for key in rch if key[0] == k),
                     tuple((ri.get(key), fermionic[key], tuple((c, id(op)) for q, c, op in closing[key] if q == k)) for key in lch))
            if parts in made:
                W.append(made[parts])
                continue
            room(8 * math.prod(shape), 16 * math.prod(shape[2:]))
        w = np.zeros(shape)
        w[0, 0] = eye[k]
        w[1, 1] = eye[k]
        w[0, 1] = onsite_at[k]
        for key in rch:
            if key[0] == k:
                w[0, ri[key]] = left_op[key]
        for key in lch:
            if key in ri:
                w[li[key], ri[key]] = string[k] if fermionic[key] else eye[k]
            for q, c, rop in closing[key]:
                if q == k:
                    w[li[key], 1] += c * rop
        # first and last tensors: boundary rows / columns kept (row 0 at the left; columns 0 and 1 at
        # the right give <psi|psi> and <psi|H|psi> in one pass)
        w = w[: 1 if k == 0 else None, : 2 if k == n - 1 else None]
        W.append(w)
        if room is not None:
            made[parts] = w
    return W


def build_mpo(inst: dict, order, overrides: dict | None = None) -> MPO:
    """Finite-state-machine MPO of the instance's Hamiltonian along the chain order[k]. Channels at a
    cut are (left site, operator) pairs with a partner beyond the cut; D = 2 + channels."""
    if inst["model"] == "Impurity":
        if overrides:
            raise ValueError("Impurity MPO overrides are not implemented")
        return build_impurity_mpo(inst, order)
    basis, onsite, pairs = hamiltonian_terms(inst, overrides)
    ops = local_ops(basis)
    d = BASES[basis]
    order = np.asarray(order)
    n = len(order)
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    chans = _pair_channels(basis, ops)
    # closing[(p, name)] = list of (q, coef, right op); a channel opened at p with partner q > p
    closing: dict = {}
    left_op, fermionic = {}, {}
    for i, j, kind, coef in pairs:
        p, q = sorted((int(pos[i]), int(pos[j])))
        if p == q:
            raise ValueError("a bond joins a site to itself")
        for name, lop, rop, fac, ferm in chans[kind]:
            key = (p, name)
            closing.setdefault(key, []).append((q, coef * fac, rop))
            left_op[key], fermionic[key] = lop, ferm
    onsite_at = [np.zeros((d, d)) for _ in range(n)]
    for i, name, coef in onsite:
        onsite_at[int(pos[i])] += coef * ops[name]
    W = assemble(onsite_at, closing, left_op, fermionic, [ops["I"]] * n, [ops.get("F", ops["I"])] * n)
    return MPO(W, 0, 1, f"{inst['instance_id']}: {len(pairs)} pair terms, {len(onsite)} on-site terms, "
                        f"max D {max(w.shape[1] for w in W)}")


def charge_mpo(basis: str, n: int, targets: dict) -> MPO:
    """MPO of sum_c (Q_c - target_c)^2 for the conserved charges (N_up, N_dn; or total S^z)."""
    ops = local_ops(basis)
    names = tuple(k for k in ("n_total", "n_up", "n_dn", "nn") if k in targets) if basis == "electron" else ("Sz",)
    return deviation_mpo([[ops["n"] if name == "n_total" else ops[name] for name in names]] * n,
                         [targets[name] for name in names])


def deviation_mpo(parts: list, targets: list, room=None) -> MPO:
    """MPO of sum_c (Q_c - targets[c])^2, Q_c the sum of parts[k][c] over the chain positions k. Positions with the same
    operators share one tensor. room as in `assemble`."""
    W, n, m, made = [], len(parts), len(targets), {}
    for mats in parts:
        same = tuple(id(mat) for mat in mats)
        if same in made:
            W.append(made[same])
            continue
        if room is not None:
            room(8 * (2 + m) ** 2 * len(mats[0]) ** 2, 32 * len(mats[0]) ** 2)
        eye = np.eye(len(mats[0]))
        w = np.zeros((2 + m, 2 + m) + eye.shape)
        w[0, 0] = w[1, 1] = eye
        for a, (mat, target) in enumerate(zip(mats, targets)):
            b = mat - target / n * eye
            w[0, 2 + a] = b
            w[2 + a, 2 + a] = eye
            w[2 + a, 1] = 2.0 * b
            w[0, 1] += b @ b
        W.append(made.setdefault(same, w))
    W[0] = W[0][:1]
    W[-1] = W[-1][:, :2]
    return MPO(W, 0, 1, "charge variance")


def sector_targets(inst: dict) -> dict:
    """The conserved charges of the instance's sector; empty for the transverse-field Ising model (v1.9)."""
    if inst["model"] == "TFIsing":
        return {}
    if inst["model"] in I.BOSON_MODELS:
        return MB.targets(inst)
    if inst["model"] == "tJ":       # (v1.9) also no double occupancy: <(sum_i n_i,up n_i,dn)^2> = 0
        p = inst["params"]
        return {"n_up": int(p["N_up"]), "n_dn": int(p["N_dn"]), "nn": 0.0}
    if inst["model"] == "Impurity":
        from . import impurity as IM
        par = IM.read(IM.file_for(inst))
        nd, nu = IM.sector(inst)
        return {"n_total": nd + nu} if par["soc"] else {"n_up": nu, "n_dn": nd}
    if basis_for(inst) == "electron":
        hp = I.hubbard_params(inst)
        return {"n_up": hp["n_up"], "n_dn": hp["n_dn"]}
    return {"Sz": 0.0}


# ------------------------------------------------------------------ contraction

def _env_step(L: np.ndarray, A: np.ndarray, W: np.ndarray, chunk: int) -> np.ndarray:
    """L(a, w, b) -> L'(a', w', b'): bra index a (conjugated), ket index b. Chunked over b'."""
    cl, d, cr = A.shape
    Ac = A.conj()
    Wt = W.transpose(0, 3, 1, 2)                       # (w, t, w', s)
    out = np.empty((cr, W.shape[1], cr), dtype=np.result_type(L, A, W))   # (a', w', b')
    for b0 in range(0, cr, chunk):
        Ab = A[:, :, b0:b0 + chunk]                    # (b, t, b'c)
        T1 = np.tensordot(L, Ab, axes=(2, 0))          # (a, w, t, b'c)
        T2 = np.tensordot(T1, Wt, axes=([1, 2], [0, 1]))   # (a, b'c, w', s)
        del T1
        T3 = np.tensordot(Ac, T2, axes=([0, 1], [0, 3]))   # (a', b'c, w')
        out[:, :, b0:b0 + chunk] = T3.transpose(0, 2, 1)
        del T2, T3
    return out


def _env_step2(L: np.ndarray, A: np.ndarray, W: np.ndarray, chunk: int) -> np.ndarray:
    """Two MPO layers: L(a, w1, w2, b) -> L'(a', w1', w2', b'), for <H^2>."""
    cl, d, cr = A.shape
    Ac = A.conj()
    Wt = W.transpose(0, 3, 1, 2)                       # (w, t, w', s)
    D = W.shape[1]
    out = np.empty((cr, D, D, cr), dtype=np.result_type(L, A, W))
    for b0 in range(0, cr, chunk):
        Ab = A[:, :, b0:b0 + chunk]
        T1 = np.tensordot(L, Ab, axes=(3, 0))          # (a, w1, w2, t, b'c)
        T2 = np.tensordot(T1, Wt, axes=([2, 3], [0, 1]))   # (a, w1, b'c, w2', u)
        del T1
        T3 = np.tensordot(T2, Wt, axes=([1, 4], [0, 1]))   # (a, b'c, w2', w1', s)
        del T2
        T4 = np.tensordot(Ac, T3, axes=([0, 1], [0, 4]))   # (a', b'c, w2', w1')
        out[:, :, :, b0:b0 + chunk] = T4.transpose(0, 3, 2, 1)
        del T3, T4
    return out


def _dense_work(cl, cr, Dl, Dr, d, itemsize, chunk_bytes, layers):
    """Return the column count and peak array bytes for one dense step.

    The two-layer step goes through Dl², Dl*Dr, then Dr² channels. Allow
    the input to each tensordot, its transposed copy and the result, including
    the final cr-row output. Even a one-column step may exceed the target.
    """
    left, right = Dl ** layers, Dr ** layers
    per_col = 3 * itemsize * max(cl * d * max(left, right), cr * right)
    chunk = int(max(1, min(cr, chunk_bytes // per_col)))
    # Both environments (or abs of the new one), site with conjugate and
    # possible copy, and a contiguous copy of the MPO tensor.
    fixed = max(cl * cl * left + cr * cr * right, 2 * cr * cr * right)
    fixed += 3 * cl * d * cr + Dl * Dr * d * d
    return chunk, fixed * itemsize + chunk * per_col


def contract(mps, mpo: MPO, layers: int = 1, chunk_bytes: float = 2e9, log=None) -> dict:
    """<psi|O|psi> and <psi|psi> (layers=1), or <psi|O O|psi> (layers=2), in one sweep. `mps` is an
    MPSFile (tensors read site by site) or a list of arrays. Environments are rescaled at every
    site; the scale is kept as a logarithm, so unnormalised states cannot overflow."""
    n = mps.n_sites if isinstance(mps, MPSFile) else len(mps)
    get = mps.tensor if isinstance(mps, MPSFile) else (lambda k: mps[k])
    L = np.ones((1,) + (1,) * layers + (1,))
    logscale = 0.0
    t0 = time.perf_counter()
    for k in range(n):
        A = get(k)
        W = mpo.W[k]
        cl, d, cr = A.shape
        chunk, _ = _dense_work(cl, cr, *W.shape[:2], d, np.result_type(L, A, W).itemsize, chunk_bytes, layers)
        L = (_env_step if layers == 1 else _env_step2)(L, A, W, chunk)
        del A
        s = float(np.max(np.abs(L)))
        if s == 0 or not math.isfinite(s):
            raise FloatingPointError(f"environment is {s} at site {k}: the state is zero or not finite")
        L /= s
        logscale += math.log(s)
        if log and (k % 8 == 7 or k == n - 1):
            log(f"[mps] contraction layers={layers}: site {k + 1}/{n}, {time.perf_counter() - t0:.1f} s")
    if layers == 1:
        norm, val = L[0, 0, 0], L[0, 1, 0]
    else:
        norm, val = L[0, 0, 0, 0], L[0, 1, 1, 0]
    ratio = val / norm
    return {"value": float(np.real(ratio)), "imag": float(np.imag(ratio)),
            "log_norm": float(np.log(np.abs(norm)) + logscale), "wall_s": time.perf_counter() - t0}


def free_gb() -> float:
    """Available decimal GB, including any tighter container limit."""
    from .rowbatch import free_memory
    available = free_memory()
    return math.inf if available is None else available / 1e9


def cost_estimate(bond_dims: list, mpo_dims: list, d: int | list, itemsize: int = 8, chunk_bytes: float = 2e9) -> dict:
    """Floating-point operations and peak memory of <H> (and of <H^2>). Leading terms per site:
    2 x chi_l^2 chi_r d D (two tensordots) for <H>, x D for <H^2>; memory two environments
    chi^2 D (chi^2 D^2) plus the site tensor and a chunk buffer."""
    flop, flop2, mem, mem2, mpsb = 0.0, 0.0, 0.0, 0.0, 0.0
    local = d if isinstance(d, list) else [d] * (len(bond_dims) - 1)
    for k, d in enumerate(local):
        cl, cr = bond_dims[k], bond_dims[k + 1]
        Dl, Dr = mpo_dims[k], mpo_dims[k + 1]
        flop += 2 * 2 * cl * cl * cr * d * Dl + 2 * 2 * cl * cr * cr * d * Dr + 2 * cl * cr * Dl * Dr * d * d
        flop2 += 2 * 2 * cl * cl * cr * d * Dl * Dl + 2 * 2 * cl * cr * cr * d * Dr * Dr \
            + 4 * cl * cr * Dl * Dl * Dr * d * d
        a = cl * d * cr * itemsize
        mpsb += a
        mem = max(mem, _dense_work(cl, cr, Dl, Dr, d, itemsize, chunk_bytes, 1)[1])
        mem2 = max(mem2, _dense_work(cl, cr, Dl, Dr, d, itemsize, chunk_bytes, 2)[1])
    return {"tflop_energy": flop / 1e12, "tflop_variance": flop2 / 1e12, "gb_energy": mem / 1e9,
            "gb_variance": mem2 / 1e9, "gb_mps": mpsb / 1e9, "chi_max": int(max(bond_dims)),
            "mpo_D_max": int(max(mpo_dims)), "scaling": "flop ~ 4 N chi^3 d D (<H>), 4 N chi^3 d D^2 (<H^2>); "
                                                          "memory ~ 2 chi^2 D (<H>), 2 chi^2 D^2 (<H^2>)"}


# ------------------------------------------------------------------ amplitudes and sampling

def amplitudes(tensors: list, idx: np.ndarray) -> np.ndarray:
    """psi(n) for configurations idx (n_configs, N) of local indices in chain order."""
    idx = np.asarray(idx)
    m = idx.shape[0]
    v = np.ones((m, 1), dtype=np.result_type(*tensors))
    for k, A in enumerate(tensors):
        new = np.zeros((m, A.shape[2]), dtype=v.dtype)      # a local state beyond the tensor has amplitude 0
        for s in range(A.shape[1]):
            sel = idx[:, k] == s
            if np.any(sel):
                new[sel] = v[sel] @ A[:, s, :]
        v = new
    return v[:, 0]


def right_canonical(tensors: list | MPSFile) -> tuple[list, float]:
    """Right-canonical copy (QR from the right) and log of the norm."""
    # Read one input site at a time so the file and its QR copy need not coexist.
    if isinstance(tensors, MPSFile):
        n, read, dtype = tensors.n_sites, tensors.tensor, np.dtype(tensors.dtype)
    else:
        n, read, dtype = len(tensors), tensors.__getitem__, np.result_type(*tensors)
    out = [None] * n
    carry = np.ones((1, 1), dtype=dtype)
    lognorm = 0.0
    for k in range(n - 1, -1, -1):
        A = np.tensordot(read(k), carry, axes=(2, 0))        # (cl, d, cr')
        cl, d, cr = A.shape
        M = A.reshape(cl, d * cr)
        q, r = np.linalg.qr(M.conj().T)                         # M^dagger = q r  ->  M = r^dagger q^dagger
        B = q.conj().T.reshape(-1, d, cr)
        carry = r.conj().T                                      # (cl, chi')
        if not np.isfinite(carry).all() or not np.any(carry):
            raise FloatingPointError(f"invalid QR norm at site {k}")
        if k == 0:
            s = complex(carry[0, 0]) if np.iscomplexobj(carry) else float(carry[0, 0])
            lognorm += math.log(abs(s))
            B = B * (s / abs(s))
        else:
            nrm = np.linalg.norm(carry)
            carry = carry / nrm
            lognorm += math.log(nrm)
        out[k] = B
    return out, lognorm


def perfect_samples(tensors_rc: list, n: int, rng: np.random.Generator) -> np.ndarray:
    """Independent samples of |psi|^2 from a right-canonical MPS (Ferris and Vidal 2012)."""
    v = np.ones((n, 1), dtype=tensors_rc[0].dtype)
    out = np.empty((n, len(tensors_rc)), dtype=np.int64)
    for k, B in enumerate(tensors_rc):
        w = np.einsum("nb,bsc->nsc", v, B)
        p = np.sum(np.abs(w) ** 2, axis=2)
        p /= p.sum(axis=1, keepdims=True)
        c = np.cumsum(p, axis=1)
        s = np.minimum((rng.random(n)[:, None] > c).sum(axis=1), B.shape[1] - 1)
        out[:, k] = s
        v = w[np.arange(n), s]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    return out


# ------------------------------------------------------------------ NetKet's basis

class NetKetMap:
    """Maps between chain configurations (local indices in chain order) and the verifier's NetKet
    configurations, with the fermion sign between the two orderings: for occupied modes listed in
    chain order (site k up, site k down, site k+1 up, ...), psi_netket(x) = psi_chain(n) x (-1)^inv,
    inv = the number of pairs of occupied modes whose NetKet orbital indices are out of order.
    (NetKet's own ascending/descending product order changes only a global sign at fixed N.)"""

    def __init__(self, system, order: np.ndarray, basis: str):
        self.basis, self.order, self.n = basis, np.asarray(order), len(order)
        if basis == "electron":
            from .hamiltonians import orbital_table
            orb = orbital_table(system.hilbert, self.n)
            self.cols = np.array([[orb[(int(i), 0.5)], orb[(int(i), -0.5)]] for i in self.order])  # (N, 2)
            key = self.cols.reshape(-1)                         # NetKet orbital of mode (k, up/dn)
            a = np.arange(len(key))
            self.G = ((a[:, None] < a[None, :]) & (key[:, None] > key[None, :])).astype(np.float64)

    def to_chain(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x)
        if self.basis == "spin-half":
            return np.where(x[:, self.order] > 0, 0, 1), np.ones(len(x))
        occ = np.rint(x[:, self.cols.reshape(-1)]).astype(np.int64)        # (m, 2N) modes in chain order
        idx = occ[:, 0::2] + 2 * occ[:, 1::2]
        o = occ.astype(np.float64)
        inv = np.einsum("ma,ab,mb->m", o, self.G, o)
        return idx, 1.0 - 2.0 * (np.rint(inv).astype(np.int64) % 2)

    def to_netket(self, idx: np.ndarray, dtype=np.float64) -> np.ndarray:
        idx = np.asarray(idx)
        m = idx.shape[0]
        if self.basis == "spin-half":
            x = np.empty((m, self.n), dtype=dtype)
            x[:, self.order] = np.where(idx == 0, 1.0, -1.0)
            return x
        x = np.zeros((m, 2 * self.n), dtype=dtype)
        x[:, self.cols[:, 0]] = idx % 2
        x[:, self.cols[:, 1]] = idx // 2
        return x


def _netket_rows(system, nmap: NetKetMap, idx: np.ndarray) -> np.ndarray:
    # Fermion occupation numbers are binary. Even tracing random_state on
    # t-J enters NetKet's generic, constrained rejection-sampling fallback.
    if nmap.basis == "electron":
        return nmap.to_netket(idx, dtype=np.int8)
    import jax
    shape = jax.eval_shape(lambda key: system.hilbert.random_state(key, 1), jax.random.PRNGKey(0))
    return nmap.to_netket(idx, dtype=shape.dtype)


def _sample_moments(values):
    """Avoid reduction roundoff on a repeated, bit-identical local energy."""
    if np.all(values == values[0]):
        return float(values[0]), 0.0
    return float(values.mean()), float(values.std(ddof=1))


def single_flip_amplitudes(rc, base, connected, psi0, offset=0):
    """Reuse prefixes and suffixes for NetKet rows with at most one changed spin."""
    m, n = base.shape
    changed = connected != base[:, None, :]
    count = changed.sum(axis=-1)
    if np.any(count > 1) or connected.shape[1] == 0:
        return None
    which = np.where(count, changed.argmax(axis=-1), n)
    table = np.empty((m, n + 1), dtype=psi0.dtype)
    table[:, n] = psi0
    right = [None] * (n + 1)
    right[n] = np.ones((m, 1), dtype=psi0.dtype)
    for k in range(n - 1, 0, -1):
        t = rc[k]
        right[k] = np.empty((m, t.shape[0]), dtype=psi0.dtype)
        for spin in (0, 1):
            take = base[:, k] == spin
            right[k][take] = right[k + 1][take] @ t[:, spin, :].T
    left = np.ones((m, 1), dtype=psi0.dtype)
    for k, t in enumerate(rc):
        new = np.empty((m, t.shape[2]), dtype=psi0.dtype)
        for spin in (0, 1):
            take = base[:, k] == spin
            sub = left[take]
            new[take] = sub @ t[:, spin, :]
            other = sub @ t[:, 1 - spin, :]
            table[take, k] = np.einsum("ij,ij->i", other, right[k + 1][take])
        left = new
    # Check a different site on every row in amplitude-ratio units.
    probe = base.copy()
    rows, sites = np.arange(m), (np.arange(m) + offset) % n
    probe[rows, sites] ^= 1
    ref = amplitudes(rc, probe)
    if (not np.isfinite(table).all() or not np.isfinite(ref).all()
            or not np.all(np.abs(table[rows, sites] - ref) <= 1e-10 * (np.abs(ref) + np.abs(psi0)))):
        return None
    return table[rows[:, None], which]



class SpinRowLimit(Exception):
    """The memory budget cannot fit a single padded spin connection list."""


def spin_check_memory(plan, n_samples, room_gb):
    """Leading array sizes for spin-half block sampling, in decimal GB.

    Keep both the original and QR tensors. A reduced QR can only shrink
    the bond in each sector. Rows in a batch are partitioned by charge
    and each active row carries a vector in only one sector. The peak at
    QR is separate from the peak during sampling or connected amplitudes.
    """
    widths = [[len(ix) for ix in cut.values()] for cut in plan.sectors]
    width = max(map(max, widths))
    squares = max(sum(d*d for d in cut) for cut in widths)
    # Two carries, their scaled copies, and one QR with at most two
    # outgoing spin blocks, including concatenation and work arrays.
    qr = 16 * (4 * squares + 20 * width**2)
    # Live vectors, two branches, selection, regrouping and scratch.
    # Count the indices and both padded and mapped configurations too.
    per_row = 16 * (8 * width + 4 * plan.n + 16)
    # A complex carry from the right promotes even real blocks to complex128.
    # Reduced QR cannot increase block dimensions, but can double item size.
    stored = plan.stored_gb()
    canonical = (16 * sum(b.size for site in plan.blocks for b in site.values()) / 1e9
                 if plan.complex else stored)
    held = stored + canonical
    rows = 32768
    while rows > n_samples and held + max(qr, rows * per_row) / 1e9 > room_gb:
        rows = max(n_samples, rows // 2)
    gb = held + max(qr, max(rows, n_samples) * per_row) / 1e9
    return dict(gb=gb, max_rows=rows, sector_width=width, qr_scratch_gb=qr / 1e9)


def sampling_check(inst: dict, mps: MPSFile, e_exact: float, n_samples: int, seed: int,
                   system=None, chunk: int = 64, log=None, plan=None, fast=True, spin_rows=None) -> dict:
    """Perfect samples from the MPS, local energies with the verifier's NetKet Hamiltonian and the
    MPS amplitudes in NetKet's basis; their mean must agree with the exact energy."""
    import jax.numpy as jnp
    from . import hamiltonians as Hm
    t0 = time.perf_counter()
    if system is None and inst["model"] == "Impurity":
        # A sparse star has few nonzero hops. The generic NetKet operator pads by the
        # number of terms. On these stars that is smaller than padding by occupied pairs.
        from . import impurity as IM
        hi, op, graph, meta = IM.build(inst, jax_operator=False)
        n = meta["n_orbitals"]
        system = Hm.System(inst["instance_id"], hi, op, graph, n, n, 1, meta)
    system = system or Hm.build(inst)
    sparse = inst["model"] == "Impurity" or inst["model"] in I.BOSON_MODELS      # much padding: amplitudes of the live rows only
    if spin_rows is not None:
        # One padded configuration must fit. Decide before allocating QR tensors.
        connections = int(system.hamiltonian.max_conn_size)
        if not 0 < connections <= spin_rows:
            raise SpinRowLimit(f"one padded row needs {connections} configurations, limit {spin_rows}")
        chunk = min(chunk, spin_rows // connections)
        sparse = True
    rng = np.random.default_rng(seed)
    rc = None
    if plan is not None and plan.names and not plan.rotated:
        by_blocks = B.Sampler(plan)
        qr_norm = by_blocks.log_norm_squared
        idx, psi = by_blocks.sample(n_samples, rng), by_blocks.amplitudes
    else:
        rc, qr_log = right_canonical(mps)
        qr_norm = 2 * qr_log
        idx, psi = perfect_samples(rc, n_samples, rng), lambda i: amplitudes(rc, i)
    if inst["model"] in I.BOSON_MODELS:
        nmap = MB.RowMap(inst, mps.basis, mps.order)
        x = nmap.to_netket(idx)
        chunk = max(1, min(chunk, (1 << 28) // (4 * x.shape[1] * system.hamiltonian.max_conn_size)))
    else:
        nmap = NetKetMap(system, mps.order, mps.basis)
        x = _netket_rows(system, nmap, idx)
    reuse = fast and inst["model"] == "TFIsing" and rc is not None and len(rc) >= 8
    if reuse:
        # At most 64 MiB of right environments.
        chunk = min(chunk, max(1, (1 << 26) // (rc[0].dtype.itemsize * sum(t.shape[2] for t in rc))))
    reused = 0
    e_loc = np.empty(n_samples, dtype=complex)
    H = system.hamiltonian
    import netket as nk
    jax_op = isinstance(H, nk.operator.DiscreteJaxOperator)     # numba operators take numpy arrays
    for a in range(0, n_samples, chunk):
        xb = x[a:a + chunk]
        xp, mels = H.get_conn_padded(jnp.asarray(xb) if jax_op else xb)
        xp, mels = np.asarray(xp), np.asarray(mels)
        m, c, _ = xp.shape
        if spin_rows is not None and m * c > spin_rows:
            raise SpinRowLimit("operator exceeded its advertised connection count")
        i0, s0 = nmap.to_chain(xb)
        psi0 = psi(i0) * s0
        if sparse:
            live = mels != 0
            i1, s1 = nmap.to_chain(xp[live])
            psi1 = np.zeros(mels.shape, dtype=np.complex128)
            if len(i1):
                psi1[live] = psi(i1) * s1
        else:
            i1, s1 = nmap.to_chain(xp.reshape(m * c, -1))
            same = single_flip_amplitudes(rc, i0, i1.reshape(m, c, -1), psi0, a) if reuse else None
            if same is None:
                psi1 = (psi(i1) * s1).reshape(m, c)
            else:
                reused += m
                psi1 = same * s1.reshape(m, c)
        e_loc[a:a + chunk] = np.sum(mels * psi1, axis=1) / psi0
    if not np.all(np.isfinite(e_loc)):
        raise FloatingPointError("nonfinite local energies in MPS sampling check")
    # A Hermitian H constrains the expectation, not the imaginary part at
    # each configuration. Perfect samples are independent here.
    im = np.imag(e_loc)
    im_mean, im_sd = _sample_moments(im)
    im_se = im_sd / math.sqrt(n_samples)
    e = np.real(e_loc)
    mean, sd = _sample_moments(e)
    if inst["model"] in I.BOSON_MODELS and sd <= ROUNDING_SPREAD * max(1.0, abs(mean)):
        sd = 0.0                       # an eigenstate: its energies differ by rounding alone, and so does their mean
    se = sd / math.sqrt(n_samples)
    z = (mean - e_exact) / se if se > 0 else (0.0 if abs(mean - e_exact) < 1e-9 * max(1, abs(e_exact)) else math.inf)
    if log:
        log(f"[mps] sampling check: {n_samples} perfect samples, mean {mean:.8f} +- {se:.2g} vs exact {e_exact:.8f} (z {z:+.2f})")
    return {"n_samples": n_samples, "seed": seed, "mean_total": mean, "stderr_total": se,
            "qr_log_norm_squared": qr_norm, "single_flip_rows": reused,
            "imag_mean": im_mean, "imag_stderr": im_se,
            "sample_variance_total": sd ** 2, "z": z, "imag_max": float(np.max(np.abs(np.imag(e_loc)))),
            "wall_s": time.perf_counter() - t0}


# ------------------------------------------------------------------ the scorecard

def evaluate(inst: dict, path: str, *, seed: int = 0, n_samples: int = 512, limits: dict | None = None,
             variance: str = "auto", log=print, fast: bool = True) -> dict:
    """Score one MPS file on one instance: exact <H>, sector, stated energy, sampling cross-check
    and, where it fits, the variance. Returns a scorecard for `op_verify.py combine`."""
    lim = dict(LIMITS, **(limits or {}))
    t0 = time.perf_counter()
    div = I.per_site_divisor(inst)
    gates = []

    def gate(name, status, detail):
        gates.append({"name": name, "status": status, "detail": detail})

    card = {"instance_id": inst["instance_id"], "kind": "mps", "deterministic": True, "seed": seed,
            "state": str(path)}
    try:
        mps = load(path, inst)
    except (ValueError, OSError, KeyError) as exc:
        gate("format", "fail", str(exc))
        return _finish(card, gates, None, div, t0, inst)
    card.update({"state_hash": mps.sha256, "chi_max": mps.chi_max, "bond_dims": mps.bond_dims,
                 "dtype": mps.dtype, "site_order": mps.order.tolist(), "local_basis": mps.basis,
                 "producer": mps.attrs.get("producer")})
    gate("format", "pass", f"{mps.n_sites} sites, {mps.basis}, chi_max {mps.chi_max}, {mps.dtype}")

    def stated(E):
        claim = mps.attrs.get("energy")
        if claim is None:
            gate("stated energy", "warn", "the file states no energy; site order and basis conventions are "
                 "checked only through a stated energy")
        else:
            claim = float(claim)
            dev = abs(E - claim) / max(1.0, abs(claim))
            card["stated_energy_total"] = claim
            gate("stated energy", "pass" if dev <= CLAIM_RTOL else "fail",
                 f"verifier {E:.12f}, file {claim:.12f}, relative difference {dev:.2e} (limit {CLAIM_RTOL:g}); "
                 + ("" if dev <= CLAIM_RTOL else "a wrong site order, local basis or fermion ordering, or a "
                    "different Hamiltonian, gives this"))

    if inst["model"] in I.MOLECULE_MODELS:       # Gaussian basis: no MPO
        from . import mps_chem
        E = mps_chem.score(inst, mps, card, gate, lim, n_samples, seed, log)
        if E is None:
            return _finish(card, gates, None, div, t0, inst)
        stated(E)
        card["variance_total"] = None
        card["variance_skipped"] = "no <H^2> for the two-electron Hamiltonian"
        return _finish(card, gates, E, div, t0, inst)

    try:
        mpo = mpo_for(inst, mps, min(lim["max_gb"], 0.8 * free_gb()))
    except MB.OperatorTooLarge as exc:
        gate("size", "fail", str(exc))
        return _finish(card, gates, None, div, t0, inst)
    local = mps.local_dims
    bosons = inst["model"] in I.BOSON_MODELS
    if bosons:
        cut = MB.cutoffs(mps.basis, mps.order, mps.stored_dims)
        card.update(boson_cutoffs=cut, boson_cutoff_min=min(cut), boson_cutoff_max=max(cut))
    item = 16 if mps.dtype == "complex128" or any(np.iscomplexobj(w) for w in mpo.W) else 8
    # Keep the estimate and both contractions on the same scratch budget.
    room = min(lim["max_gb"] - (mpo.gb if bosons else 0.), 0.8 * free_gb(), lim["max_gb_variance"])
    chunk_bytes = min(2e9, max(0., room * 1e9 / 4))
    cost = cost_estimate(mps.bond_dims, mpo.bond_dims, local, item, chunk_bytes=chunk_bytes)
    groups = MB.charge_groups(mps.basis, mps.order, local) if bosons else mps.basis
    try:
        plan = B.Plan(mps.tensor, mps.n_sites, mpo.W, groups, need_charge=True,
                      **(dict(room=min(lim["max_gb"] - mpo.gb, 0.8 * free_gb()), dense=mps.read_gb) if bosons else {}))
    except MemoryError as exc:
        gate("size", "fail", f"{exc}, and the operators {mpo.gb:.3g} GB (limit {lim['max_gb']} GB)")
        return _finish(card, gates, None, div, t0, inst)
    if plan.names:
        # Real tensors can still have a complex Hamiltonian (SOC). Count
        # complex environments as such, just as in the dense estimate.
        if item == 16 and not plan.complex:
            plan.complex = True
        small = plan.cost()
        cost.update(tflop_dense=cost["tflop_energy"], gb_dense=cost["gb_energy"], charges=plan.names,
                    tflop_energy=small["tflop"], gb_energy=small["gb"])
    if bosons:                                      # wide sites: the operator counts as well
        cost["gb_operator"] = mpo.gb
        cost["gb_energy"] += mpo.gb + plan.entries_gb() if plan.names else mpo.gb
    card["cost"] = cost
    card["mpo"] = mpo.description
    log(f"[mps] {inst['instance_id']}: {mpo.description}; chi_max {mps.chi_max}; <H> needs "
        f"{cost['tflop_energy']:.3g} Tflop, {cost['gb_energy']:.3g} GB; file {cost['gb_mps']:.3g} GB"
        + (f"; blocks of {', '.join(plan.names)} (dense: {cost['tflop_dense']:.3g} Tflop)" if plan.names else ""))
    if cost["gb_energy"] > lim["max_gb"] or cost["tflop_energy"] > lim["max_tflop"]:
        gate("size", "fail", f"<H> needs {cost['gb_energy']:.3g} GB and {cost['tflop_energy']:.3g} Tflop; "
             f"limits {lim['max_gb']} GB, {lim['max_tflop']} Tflop (raise them with --max-gb / --max-tflop)")
        return _finish(card, gates, None, div, t0, inst)
    gate("size", "pass", f"{cost['gb_energy']:.3g} GB, {cost['tflop_energy']:.3g} Tflop")

    r = B.contract(plan, log=log) if plan.names else contract(mps, mpo, log=log, chunk_bytes=chunk_bytes)
    E = r["value"]
    card["contraction_wall_s"] = r["wall_s"]
    card["log_norm"] = r["log_norm"]
    tol_im = 1e-10 * max(1.0, abs(E))
    gate("real", "pass" if abs(r["imag"]) <= tol_im else "fail", f"Im <H>/<psi|psi> = {r['imag']:.2e}")
    if not math.isfinite(E):
        gate("finite", "fail", "the energy is not finite")
        return _finish(card, gates, None, div, t0, inst)

    if not sector_targets(inst):
        card["sector_deviation"] = None
        gate("sector", "pass", "the Hamiltonian conserves no charge the instance fixes (transverse-field Ising)")
    else:
        want = sector_targets(inst)
        charge = mpo.charge if bosons else charge_mpo(mps.basis, mps.n_sites, want)
        # The diagonal Sz check uses the original unrotated spin sectors.
        # Share the tensors without sharing the Hamiltonian's contraction.
        if (bosons and plan.names) or (fast and mps.basis == "spin-half" and plan.names == ["Sz"] and not plan.rotated):
            q = B.contract(plan.other(charge.W))
        else:
            q = B.contract(B.Plan(mps.tensor, mps.n_sites, charge.W, groups)) if plan.names else contract(mps, charge, chunk_bytes=chunk_bytes)
        card["sector_deviation"] = q["value"]
        what = "<(N_up - n_up)^2> + <(N_dn - n_dn)^2>" if mps.basis == "electron" else "<(S^z_total)^2>"
        if "n_total" in sector_targets(inst):
            what = "<(N - n_total)^2>"
        if bosons:
            what = " + ".join(f"<({name} - {target})^2>" for name, target in want.items())
        if "nn" in sector_targets(inst):
            what += " + <(number of doubly occupied sites)^2>"
        gate("sector", "pass" if abs(q["value"]) <= SECTOR_TOL else "fail",
             f"{what} = {q['value']:.2e} (limit {SECTOR_TOL:g}; the instance's sector is {sector_targets(inst)})")

    stated(E)
    if bosons:
        from .bosons import floor_gate
        low = floor_gate(inst, E, 0.0)
        gate("floor", "pass" if low["pass"] else "fail", low["detail"])

    # sampling cross-check with NetKet's Hamiltonian
    blocks = bool(plan.names) and not plan.rotated
    gb_s = (2 * plan.stored_gb() if blocks else 2 * cost["gb_mps"]) + 1e-9 * 16 * n_samples * mps.chi_max * 64
    spin_rows = None
    sampling_limit = lim["max_gb_sampling"]
    if fast and blocks and mps.basis == "spin-half" and n_samples > 0:
        sampling_limit = min(sampling_limit, lim["max_gb"], plan.stored_gb() + 0.8 * free_gb())
        bounded = spin_check_memory(plan, n_samples, sampling_limit)
        cost["spin_sampling"] = dict(bounded, limit_gb=sampling_limit)
        gb_s, spin_rows = bounded["gb"], bounded["max_rows"]
    if n_samples <= 0:
        gate("sampling", "warn", "skipped (n_samples = 0)")
    elif gb_s > sampling_limit:
        gate("sampling", "warn", f"skipped: needs about {gb_s:.3g} GB > {sampling_limit} GB")
    else:
        try:
            s = sampling_check(inst, mps, E, n_samples, seed, log=log, plan=plan, fast=fast, spin_rows=spin_rows)
            card["sampling"] = s
            # Independent square-root propagation in the opposite direction
            # exposes cancellation that can survive a statistical energy test.
            delta = abs(s["qr_log_norm_squared"] - card["log_norm"])
            gate("gauge", "pass" if math.isfinite(delta) and delta <= 1e-8 else "fail",
                 f"absolute log squared-norm disagreement with independent QR {delta:.3g} (limit 1e-8)")
            im_limit = max(1e-10 * max(1.0, abs(E)), SAMPLING_Z * s["imag_stderr"])
            ok = (abs(s["z"]) <= SAMPLING_Z and abs(s["imag_mean"]) <= im_limit
                  and math.isfinite(s["imag_stderr"]) and math.isfinite(s["stderr_total"]))
            gate("sampling", "pass" if ok else "fail",
                 f"{s['n_samples']} perfect samples, NetKet local energies: {s['mean_total']:.8f} +- "
                 f"{s['stderr_total']:.2g} vs exact {E:.8f}, z {s['z']:+.2f} (limit {SAMPLING_Z}), "
                 f"imaginary mean {s['imag_mean']:+.2g} (limit {im_limit:.2g})")
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            gate("sampling", "fail", str(exc))
        except (ImportError, SpinRowLimit) as exc:
            gate("sampling", "warn", f"skipped: {exc}")

    square, too_large = None, None
    if bosons and plan.names and variance != "no":
        # Wide sites: the square of the operator can outgrow the state, so its memory is judged before it is made.
        # The operators, their entries and the blocks of the state stay in memory next to it.
        held = mpo.gb + plan.entries_gb() + plan.stored_gb()
        room = min(lim["max_gb"], 0.8 * free_gb() + held, math.inf if variance == "yes" else lim["max_gb_variance"])
        needs = cost["gb_square_operator"] = held + plan.square_gb()
        if needs > room:
            too_large = f"the operator of <H^2> needs up to {needs:.3g} GB (limit {room:.3g} GB)"
    if plan.names and variance != "no" and not too_large:
        # The blocks of the energy are used again. fast: channels of H^2 that carry the same operator are merged, and
        # the cost of the blocks decides, not that of dense tensors.
        square = plan.squared(compact=fast)
        small = square.cost()
        cost["variance_operator"] = square.note
        card["speedups"] = {"variance_operator": {"used": square.merged, "channels": square.note}} if fast else "off"
        if fast:
            cost.update(tflop_variance_dense=cost["tflop_variance"], gb_variance_dense=cost["gb_variance"],
                        tflop_variance=small["tflop"], gb_variance=small["gb"])
            lim["max_gb_variance"] = min(lim["max_gb_variance"], 0.8 * free_gb() + square.stored_gb())
    if bosons and variance != "no" and not too_large:      # the operators and their entries stay next to the environments
        held, stored = mpo.gb + (square.entries_gb() if square else 0.0), square.stored_gb() if square else 0.0
        needs, room = (small["gb"] if square else cost["gb_variance"]) + held, min(lim["max_gb"], 0.8 * free_gb() + stored)
        cost["gb_variance"] = needs if fast else cost["gb_variance"] + held
        lim["max_gb_variance"] = min(lim["max_gb_variance"], room)
        if needs > room:                            # no --variance yes past the hard limit
            too_large, square = f"<H^2> needs {needs:.3g} GB (limit {room:.3g} GB)", None
    del plan
    want = not too_large and (variance == "yes" or variance == "auto" and cost["gb_variance"] <= lim["max_gb_variance"]
                                 and cost["tflop_variance"] <= lim["max_tflop"])
    if want:
        h2 = B.contract(square, log=log) if square is not None else contract(mps, mpo, layers=2, log=log, chunk_bytes=chunk_bytes)
        var = h2["value"] - E * E
        card["variance_total"] = var
        card["variance_wall_s"] = h2["wall_s"]
        dof, einf = I.expected_dof(inst), I.expected_einf(inst)
        delta2 = (E - einf) ** 2 if einf is not None else None
        card["v_score"] = dof * var / delta2 if dof and delta2 else None
        if delta2 == 0:
            card["v_score_reason"] = ("energy equals the infinite-temperature reference" if E == einf
                                      else "squared energy difference underflows")
        card["einf"], card["dof"] = einf, dof
        gate("variance", "pass" if var >= -1e-8 * max(1.0, E * E) else "fail", f"<H^2> - <H>^2 = {var:.6e}")
    else:
        card["variance_total"] = None
        card["variance_skipped"] = "disabled by caller" if variance == "no" else too_large or (f"<H^2> needs {cost['gb_variance']:.3g} GB, {cost['tflop_variance']:.3g} Tflop "
                                    f"(limit {lim['max_gb_variance']} GB)")
    return _finish(card, gates, E, div, t0, inst)


def _finish(card: dict, gates: list, E, div, t0, inst) -> dict:
    status = "fail" if any(g["status"] == "fail" for g in gates) else \
        "warn" if any(g["status"] == "warn" for g in gates) else "pass"
    card["gates"] = gates
    card["status"] = status
    card["qualified"] = status != "fail"
    card["energy_total"] = E
    card["sigma_total"] = 0.0
    card["energy_per_site"] = None if E is None else E / div
    card["sigma_per_site"] = 0.0
    card["method"] = "exact MPS contraction"
    card["wall_s"] = time.perf_counter() - t0
    card["n_samples"] = card.get("sampling", {}).get("n_samples")
    rec = None if I.provisional(inst) else I.target(inst)
    if rec is not None and E is not None:
        card["record"] = {"energy_total": rec["energy"], "energy_per_site": rec["energy"] / div,
                          "method": rec.get("method"), "bound_type": rec.get("bound_type")}
        card["margin_per_site"] = (rec["energy"] - E) / div
        ex = I.exact_record(inst)
        if ex is not None:
            card["exact_check"] = I.exact_check(ex, E, 0.0)
            if card["exact_check"]["below"]:
                card["plausibility"] = "BELOW EXACT: bug until shown otherwise"
    return card
