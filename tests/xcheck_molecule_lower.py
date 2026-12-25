"""Optional independent replay of the public 18/213 archived proof set.

No author program runs; only declarative JSON is extracted from the two
hash-pinned author tarballs. Provide trusted official QMBL data directory.
See MOLECULE_LOWER.md. This script is not used by the grading path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from fractions import Fraction as Q
from time import monotonic

from qrec_verify import molecule_lower as lower

MOLECULE_SHA="8d111fde46fdbb44bcc8bed1137e1de88b739181b04d6eb548fa50f1b60f4382"
ATOM_SHA="1c327a92267deae3fdf68a2ebdd58d88b3c69a6abd38dfe410aac40251f0a56a"
WITNESS_FIELDS={"method","Z","N","spin","k","q","levels","kappa","nodes","k0","angular_nodes"}


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def load_archive(path,digest,names):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,"proof archive SHA-256 differs")
    with tarfile.open(path,"r:gz") as t:
        return {name:json.load(t.extractfile(next(m for m in t.getmembers() if m.name.removeprefix('./')==name and m.isfile()))) for name in names}


def formal_atom(best,spin):
    atom={k:v for k,v in best.items() if k in WITNESS_FIELDS}
    atom["levels"]=[x[:3] for x in atom["levels"]]
    atom["spin"]=spin
    return atom


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("molecules",type=Path);p.add_argument("atoms",type=Path)
    p.add_argument("official_data",type=Path,help="trusted pinned catalogue data root")
    a=p.parse_args(argv);t=monotonic()
    pack=load_archive(a.molecules,MOLECULE_SHA,["atomic_floors.json","united_registered.json"])
    at=load_archive(a.atoms,ATOM_SHA,["batch_results.json"])
    by_id={x["id"]:x for x in at["batch_results.json"]}
    floor={};counts=0
    for row in pack["atomic_floors.json"]:
        z,n,s=row["Z"],row["N"],row["spin"]
        best=(row.get("witness") or by_id[row["source_id"]])["best"]
        require(best["spin"][0]-best["spin"][1]==row["atomic_spin"],"original witness sector mismatch")
        w=formal_atom(best,best["spin"])
        got,k=lower.atomic_spectrum(w,z,n)
        require(got==Q(row["bound"]),f"historical atomic floor mismatch: {(z,n,s)}")
        direct_spin=[(n+s)//2,(n-s)//2]
        target=formal_atom(best,direct_spin)
        got2=got if target==w else lower.atomic_spectrum(target,z,n)[0]
        require(got2>=got,"direct target spin is weaker than registered floor")
        floor[z,n,s]=(row,target,got2)
        counts+=k
        print(f"atomic PASS Z={z} N={n} spin={s} original={got} direct={got2} checks={k}",flush=True)
    require(len(floor)==18,"expected 18 original atomic-sector records")
    seen=set();improved=0
    rows=pack["united_registered.json"]
    for row in rows:
        i=row["id"];require(i not in seen,"duplicate molecule")
        seen.add(i)
        raw=(a.official_data/(i+".json")).read_bytes()
        require(lower.binding(raw)==row["source_sha"],f"official byte hash mismatch: {i}")
        spin=row["spins"];z,n=row["Z"],row["N"]
        f,atom,expected=floor[z,n,spin[0]-spin[1]]
        require(f==row["atomic_floor"],"registered radial witness identity differs")
        cert={"proof_type":lower.PROOF_TYPE,"instance_id":i,"source_sha":row["source_sha"],
              "source_sha256":hashlib.sha256(raw).hexdigest(),"unit":"hartree-total",
              "lower_total":row["lower_total"],"atom":atom}
        # Do not bypass grading or memoize a trusted scalar floor: call the
        # actual verifier to replay the radial certificate in every instance.
        result=lower.verify(raw,json.dumps(cert).encode())
        require(result["verified"],f"not verified: {i}")
        nuc=Q(result["nuclear_lower"]);claim=Q(row["lower_total"]);proved=Q(result["proved_lower_total"])
        require(nuc==Q(row["nuclear_lower_exact"]) and claim==Q(f["bound"])+nuc and
                claim/n==Q(row["lower_per_electron"]) and Q(result["atomic_lower"])==expected and
                proved>=claim,f"arithmetic mismatch: {i}")
        improved+=int(proved>claim)
        print(f"molecule PASS {i} claim={claim} proved={proved}",flush=True)
    require(len(seen)==213,"expected 213 molecule records")
    print(f"PASS atomic_rows={len(floor)} historical_exact_counts={counts} molecules={len(seen)} "
          f"strictly_better_direct_spin={improved} seconds={monotonic()-t:.2f}",flush=True)


if __name__=="__main__":
    main()

