"""Writes the example certificates of this directory. Not part of the verifier: nothing here is trusted, and
`op_verify.py lower-check` never runs it. It turns the published coefficients of two proofs into certificate data.

    python certificates/lower/make_examples.py

Sources (jjoshua2/open-problems, pinned commits):
- hubbard: research/certified-hubbard-gauge-v4 at 5ae3cd298cc6b08b7ebcc814c0596cb1c4c3a181 (cert_gauge_joint.py)
- pyrochlore: research/certified-lattice-bounds at 37b5729c128f3d7b56ddce2715a85dd9fdd7a004 (pyrochlore_lower.py)
- j1j2: the whole 4 x 4 torus as one cluster, a calibration against QMBL's exact energy
"""

import itertools
import json
import pathlib
import sys
from fractions import Fraction as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from qrec_verify import hamiltonians as Hm, instance as I  # noqa: E402
from qrec_verify import lower as LB  # noqa: E402


def write(instance_id, clusters, total, about, name=None):
    raw = (ROOT / "instances" / f"{instance_id}.json").read_bytes()
    cert = LB.binding(raw, "lattice-cluster")
    div = F(cert["problem"]["units"]["per_site_divisor"])
    cert["claim"] = {"energy_total": str(total), "energy_per_site": str(total / div)}
    cert["proof"]["clusters"] = clusters
    cert["about"] = about
    path = HERE / f"{name or instance_id.replace('/', '_')}.json"
    path.write_text(json.dumps(cert, separators=(",", ":")).replace('{"n_sites"', '\n{"n_sites"')
                    .replace(',"maps"', ',\n"maps"') + "\n")
    print(path.name, total, float(total / div))


def hubbard_3x3(lx, ly):
    """Weighted open 3 x 3 cluster with pair terms that cancel over the translations."""
    q = 100000
    hop, U, mu = (172406, 63797), (248041, 568986, 1531892), (-10623, 176267, 405418)
    gauge = {"nn": (6865, -4979, -25284), "ss": (2350, -5100, -2758), "hop": (0, 5105, -1553),
             "pair": (25750, 35913, 11076)}
    pos = [divmod(i, 3) for i in range(9)]
    cls = [(x == 1) + (y == 1) for x, y in pos]              # 0 corner, 1 edge, 2 center
    terms = {}
    for i in range(9):
        terms["docc", i], terms["n", i] = U[cls[i]], -mu[cls[i]]
    for i, j in itertools.combinations(range(9), 2):
        d = tuple(sorted(abs(a - b) for a, b in zip(pos[i], pos[j])))
        center = 4 in (i, j)
        if d == (0, 1):
            k, g = 0, 2 if center else -1
            terms["hop", i, j] = hop[0 if center else 1]
        elif d == (1, 1):
            k, g = 1, 1 if center else -1
        elif d == (0, 2):
            k, g = 2, -2 if cls[i] == cls[j] == 1 else 1
        else:
            continue
        for kind, w in gauge.items():
            if w[k]:
                terms[kind, i, j] = terms.get((kind, i, j), 0) + g * w[k]
    maps = [[(x + dx) % lx * ly + (y + dy) % ly for dx, dy in pos] for x in range(lx) for y in range(ly)]
    c = F(-1509650, q)
    cluster = {"n_sites": 9, "weight": "1/6", "lower": str(c),
               "terms": [[*t, str(F(v, q))] for t, v in terms.items()],
               "symmetries": [[(2 - x) * 3 + y for x, y in pos], [x * 3 + 2 - y for x, y in pos]], "maps": maps}
    return cluster, F(len(maps), 6) * c, F(4 * mu[0] + 4 * mu[1] + mu[2], 6 * q)


def pyrochlore_star(inst):
    """A tetrahedron (weight 3) and its four neighbours (weight 1): every bond is covered 7 times."""
    sl = Hm.spin_lattice(inst)
    near = {i: set() for i in range(sl["n"])}
    for i, j, _ in sl["nn"]:
        near[i].add(j)
        near[j].add(i)
    tetra = {tuple(sorted((a, b, c, d))) for a in near for b in near[a] for c in near[a] & near[b]
             for d in near[a] & near[b] & near[c]}
    maps = []
    for t in sorted(tetra):
        arms = [next(u for u in tetra if u != t and i in u) for i in t]
        maps.append([*t, *(s for i, u in zip(t, arms) for s in u if s != i)])
    arm = [[i, 4 + 3 * i, 5 + 3 * i, 6 + 3 * i] for i in range(4)]
    terms = [["ss", i, j, 3] for i, j in itertools.combinations(range(4), 2)]
    terms += [["ss", i, j, 1] for a in arm for i, j in itertools.combinations(a, 2)]
    swaps = []
    for a in arm:                                            # exchange two outer sites of one arm
        p = list(range(16))
        p[a[1]], p[a[2]] = p[a[2]], p[a[1]]
        swaps.append(p)
    c = F(-839188, 100000) * 4                               # S.S -> Pauli
    return {"n_sites": 16, "weight": "1/7", "lower": str(c), "terms": terms, "symmetries": swaps, "maps": maps}, \
        F(len(maps), 7) * c


def whole_torus(inst, J2, lower):
    """The 4 x 4 torus as one cluster: the bound is the exact energy, rounded down."""
    sl = Hm.spin_lattice(inst)
    terms = [["ss", min(i, j), max(i, j), J] for b, J in ((sl["nn"], "1"), (sl["nnn"], J2)) for i, j, _ in b]
    sym = [[f(x, y) for x in range(4) for y in range(4)] for f in (
        lambda x, y: (x + 2) % 4 * 4 + y, lambda x, y: x * 4 + (y + 2) % 4,
        lambda x, y: -x % 4 * 4 + y, lambda x, y: x * 4 + -y % 4)]
    return {"n_sites": 16, "weight": "1", "lower": lower, "terms": terms, "symmetries": sym, "maps": [list(range(16))]}


def main():
    src = "https://github.com/jjoshua2/open-problems/tree/"
    for iid, lx, ly, n in (("Hubbard/square_64_P_28_8", 8, 8, 56), ("Hubbard/rectangular-8x16_128_P_56_8", 8, 16, 112)):
        cl, base, m = hubbard_3x3(lx, ly)
        write(iid, [cl], base + m * n, {"method": "weighted 3x3 cluster with cancelling pair operators",
              "source": src + "5ae3cd298cc6b08b7ebcc814c0596cb1c4c3a181/research/certified-hubbard-gauge-v4"})
    iid = "Heisenberg/pyrochlore-2x2x3_48_P"
    cl, total = pyrochlore_star(I.load(iid))
    write(iid, [cl], total, {"method": "weighted star of five tetrahedra",
          "source": src + "37b5729c128f3d7b56ddce2715a85dd9fdd7a004/research/certified-lattice-bounds"})
    iid = "J1J2/square_16_P_0.5"
    write(iid, [whole_torus(I.load(iid), "1/2", "-338320/10000")], F(-338320, 10000),
          {"method": "calibration: the whole cell as one cluster"})


if __name__ == "__main__":
    main()
