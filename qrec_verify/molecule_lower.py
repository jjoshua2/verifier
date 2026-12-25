"""Data-only verifier for a limited all-electron molecular lower certificate.

The theorem and exact radial recurrence were independently derived in
jjoshua2/open-problems, research/audit-molecule-united-atom/audit/audit_atoms.py
(Claude, Opus 5.6, audit of 062eb319 and 21f1ca18; Apache-2.0).
See MOLECULE_LOWER.md for assumptions and constraints. No submitted code runs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha1, sha256
import json
from math import factorial, isqrt
from pathlib import Path
import re
import sys

PROOF_TYPE = "molecule-united-atom-v1"
E_LOW = Q(2718, 1000)
MAX_SOURCE = 2 * 1024 * 1024
MAX_CERT = 64 * 1024
SYMBOLS = dict(zip("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split(), range(1,19)))
BASES = {"none", "augccpcvqz", "augccpcv5z", "6311g", "roosaugdzano"}
PARAMS = {"formula", "name", "charge", "N_up", "N_dn", "basis", "geometry",
          "geometry_source", "geometry_label"}
REQUIRED_PARAMS = {"charge", "N_up", "N_dn", "basis", "geometry"}
LEVELS = {(l,j) for l in range(4) for j in range(4-l)}
RATIONAL = re.compile(r"-?[0-9]{1,48}(?:/[1-9][0-9]{0,47})?\Z")
CERT_FIELDS = {"proof_type", "instance_id", "source_sha", "source_sha256", "unit", "lower_total", "atom"}


class Refused(ValueError):
    """Malformed input or failed certificate; never accepted under python -O."""


def need(ok, message):
    if not ok:
        raise Refused(message)


def fields(obj, required, optional=frozenset()):
    need(type(obj) is dict and required <= obj.keys() <= required | optional, "unexpected or missing fields")


def int_field(value, lo, hi):
    need(type(value) is int and lo <= value <= hi, "integer outside supported domain")
    return value


def rat(value):
    need(type(value) is str and RATIONAL.fullmatch(value) is not None, "expected bounded exact rational string")
    return Q(value)


def read_limited(path, maximum):
    with Path(path).open("rb") as fh:
        raw = fh.read(maximum+1)
    need(len(raw) <= maximum, "file exceeds proof size limit")
    return raw


def parse(data):
    def pairs(ls):
        out = {}
        for k, v in ls:
            need(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    def integer(s):
        need(len(s) <= 32, "JSON integer too long")
        return int(s)
    def decimal(s):
        need(len(s) <= 100, "JSON decimal too long")
        d = Decimal(s)
        need(d.is_finite() and abs(d.as_tuple().exponent) <= 100 and abs(d.adjusted()) <= 100,
             "JSON decimal exponent outside supported domain")
        return d
    def constant(s):
        raise Refused(f"unsupported JSON constant {s}")
    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_int=integer,
                      parse_float=decimal, parse_constant=constant)


def binding(raw):
    return sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()


def coords(x):
    need(type(x) in (int,Decimal), "coordinate must be an exact JSON decimal")
    y = Q(x)
    need(abs(y) <= 1000000, "coordinate outside supported geometry")
    return y


def molecule(instance):
    # Trust origin of instance bytes to caller, not to certificate. Refuse
    # unknown Hamiltonian or electron-model parameters rather than guessing.
    fields(instance, {"instance_id","model","lattice","boundary","n_electrons","n_sites","params","rows"},
           {"coverage"})
    need((instance["model"],instance["lattice"],instance["boundary"])==("Molecule","molecule","O"),
         "only open all-electron Molecule instances are supported")
    p=instance["params"]
    fields(p,REQUIRED_PARAMS,PARAMS-REQUIRED_PARAMS)
    match=re.fullmatch(r"Molecule/[^/]+_q(-?\d+)_s(\d+)_([a-z0-9]+)",instance["instance_id"]) if type(instance["instance_id"]) is str else None
    need(match is not None, "unsupported molecule id or variant")
    basis=p["basis"]
    need(type(basis) is str, "basis must be a string")
    name=re.sub(r"[^a-z0-9]","",basis.lower())
    need(name in BASES and name==match[3], "unsupported basis or variant")
    up=int_field(p["N_up"],0,18);dn=int_field(p["N_dn"],0,18)
    n=int_field(up+dn,1,18)
    need(up>=dn and int_field(instance["n_electrons"],1,18)==n and int(match[2])==up-dn,
         "electron sector mismatch")
    g=p["geometry"]
    need(type(g) is list and int_field(instance["n_sites"],2,18)==len(g), "nuclear count mismatch")
    xyz=[]; charges=[]
    for a in g:
        fields(a,{"el","r"})
        need(type(a["el"]) is str and a["el"] in SYMBOLS, "unsupported nucleus")
        charges.append(SYMBOLS[a["el"]])
        r=a["r"];need(type(r) is list and len(r)==3,"expected Cartesian xyz in bohr")
        xyz.append(tuple(coords(x) for x in r))
    z=int_field(sum(charges),1,18)
    need(int_field(p["charge"],-18,18)==int(match[1])==z-n, "charge mismatch")
    # Compute each inverse-distance lower bound directly from exact Bohr
    # coordinates, not from certificate metadata or an embedded pair list.
    nuclear=Q(0); scale=10**12
    distances=[]
    for i in range(len(g)):
        for j in range(i):
            d=sum((a-b)**2 for a,b in zip(xyz[i],xyz[j]))
            need(d>0, "coincident nuclei")
            k=isqrt(scale*scale*d.denominator//d.numerator)
            need(k*k*d<=scale*scale<(k+1)**2*d, "inverse distance floor failed")
            nuclear+=Q(charges[i]*charges[j]*k,scale)
            distances.append((i,j,d))
    # Check the catalogue's redundant named R / g-hash conventions on
    # actual input coordinates. Other labels remain trusted catalogue text.
    label=instance["instance_id"].rsplit("_q",1)[0].split("/",1)[1].split("-",1)
    need(len(label)==2,"missing geometry label")
    label=label[1]
    if re.fullmatch(r"R[0-9]+(?:\.[0-9]+)?",label):
        need(len(g)==2,"diatomic R label with wrong nucleus count")
        r=Q(label[1:]);tol=Q(1,10000);sq=distances[0][2]
        need(max(Q(0),r-tol)**2 < sq < (r+tol)**2,"diatomic R label disagrees with Bohr coordinates")
    elif re.fullmatch(r"g[0-9a-f]{6}",label):
        words=[]
        for i,j,d in distances:
            # Round sqrt(d) to 4 decimal places exactly, nearest/even.
            q=isqrt(10**8*d.numerator//d.denominator)
            lhs=4*10**8*d;rhs=(2*q+1)**2
            if lhs>rhs or lhs==rhs and q%2:q+=1
            names="-".join(sorted((g[i]["el"],g[j]["el"])))
            words.append(f"{names}:{q//10000}.{q%10000:04d}")
        need(sha256(";".join(sorted(words)).encode()).hexdigest()[:6]==label[1:],"geometry label hash mismatch")
    return z,n,(up,dn),nuclear


def integer_cuberoot(x):
    need(x>=0,"negative cube root")
    lo,hi=0,1 << ((x.bit_length()+2)//3+1)
    while lo+1<hi:
        mid=(lo+hi)//2
        if mid**3<=x:lo=mid
        else:hi=mid
    need(lo**3==x,"non-rational angular interval endpoint")
    return lo


def cube_root(x):
    return Q(integer_cuberoot(x.numerator),integer_cuberoot(x.denominator))


def one_body(w):
    # Rebuild potential and scalar from checked scalar/vector pair
    # inequalities, including all interval weights and tangent nodes.
    V=defaultdict(Q); C=Q(0)
    need(sum(Q(1,factorial(i)) for i in range(8))>E_LOW,"invalid e lower bound")
    def scalar(weight,t,q):
        nonlocal C
        need(weight>0 and t>0 and q>=Q(1,2),"invalid scalar pair term")
        V[t,0]+=weight*q;V[2*t,0]-=weight/2;C-=weight*q*q/2
    def vector(weight,t,q):
        nonlocal C
        need(weight>0 and t>0 and q>=Q(1,2),"invalid angular pair term")
        V[t,1]+=weight*q/t;V[2*t,2]-=weight;C-=weight*q*q/(2*t*t)
    method=w["method"]
    if method=="single":
        scalar(E_LOW*rat(w["kappa"]),rat(w["kappa"]),rat(w["q"]))
        return V,C
    qs=w["q"]
    nodes=w["nodes" if method=="multi" else "angular_nodes"]
    need(type(qs) is list and type(nodes) is list and 1<=len(nodes)<=8, "unsupported interval count")
    qs=[rat(q) for q in qs]
    if method=="angular":
        need(len(qs)==len(nodes)+1,"pair multipliers mismatch")
        t=rat(w["k0"]);scalar(E_LOW*t,t,qs[0]);qs=qs[1:]
    need(len(nodes)==len(qs),"pair multipliers mismatch")
    a=Q(0)
    for pair,q in zip(nodes,qs):
        need(type(pair) is list and len(pair)==2,"expected weight/node pair")
        weight,t=map(rat,pair)
        need(weight>0 and t>0,"nonpositive pair quadrature")
        if method=="multi":
            b=a+weight;need(t==(a+b)/2,"invalid scalar interval mean")
            scalar(weight,t,q)
        else:
            b=cube_root(a**3+6*weight)
            need(t==(b**4-a**4)/(8*weight),"invalid angular interval mean")
            vector(weight,t,q)
        need(b>a,"invalid interval partition");a=b
    return V,C


def neg_count(matrix):
    """Exact symmetric congruence inertia, including zero/singular pivots.
    A nonzero diagonal pivot isolates its sign. If all diagonals vanish but
    an off-diagonal b is nonzero, [[0,b],[b,0]] contributes one negative
    eigenvalue. All remaining zero directions contribute none.
    """
    a=[list(row) for row in matrix];nneg=0
    need(all(a[i][j]==a[j][i] for i in range(len(a)) for j in range(len(a))),"non-symmetric Schur matrix")
    while a:
        n=len(a)
        i=next((i for i in range(n) if a[i][i]),None)
        if i is not None:
            pivot=a[i][i];nneg+=int(pivot<0)
            rest=[j for j in range(n) if j!=i]
            a=[[a[j][k]-a[j][i]*a[i][k]/pivot for k in rest] for j in rest]
        else:
            ij=next(((i,j) for i in range(n) for j in range(i) if a[i][j]),None)
            if ij is None:break
            i,j=ij; b=a[i][j]; nneg+=1
            rest=[k for k in range(n) if k not in (i,j)]
            a=[[a[k][l]-(a[k][i]*a[j][l]+a[k][j]*a[i][l])/b for l in rest] for k in rest]
    return nneg


def atomic_spectrum(w, Z, N):
    need(type(w) is dict and type(w.get("method")) is str, "missing atomic proof method")
    method=w["method"];common={"Z","N","spin","k","method","q","levels"}
    extras={"single":{"kappa"},"multi":{"nodes"},"angular":{"k0","angular_nodes"}}
    need(method in extras, "unsupported atomic proof")
    fields(w,common|extras[method])
    need(int_field(w["Z"],1,18)==Z and int_field(w["N"],1,18)==N,"united atom mismatch")
    need(int_field(w["k"],5,5)==5, "v1 uses five exact radial levels")
    spin=w["spin"]
    need(type(spin) is list and len(spin)==2,"invalid atomic sector")
    up,dn=(int_field(v,0,18) for v in spin)
    need(up>=dn and up+dn==N,"invalid atomic sector")
    V,C=one_body(w)
    VV=defaultdict(Q)
    for (t,p),a in V.items():
        for (u,q),b in V.items():VV[t+u,p+q]+=a*b
    levels=w["levels"]
    need(type(levels) is list and len(levels)==10,"missing atomic endpoints")
    given={}
    for row in levels:
        need(type(row) is list and len(row)==3,"bad atomic endpoint")
        l,j=int_field(row[0],0,3),int_field(row[1],0,3)
        need((l,j) in LEVELS and (l,j) not in given,"duplicate or unsupported atomic endpoint")
        given[l,j]=rat(row[2])
    need(set(given)==LEVELS,"incomplete atomic spectrum")

    # Fresh local (not cross-submission) caches. Unnormalised radial
    # hydrogenic polynomials from the exact differential-equation recurrence.
    @lru_cache(None)
    def radial(n,l):
        c=[Q(1)]
        for i in range(n-l-1):
            c.append(c[-1]*Q(2*Z,n)*(i+l+1-n)/((i+1)*(i+2*l+2)))
        return c
    @lru_cache(None)
    def moment(n,m,l,t,p):
        a=Q(Z,n)+Q(Z,m)+t
        return sum(x*y*factorial(2*l+2+i+j+p)/a**(2*l+3+i+j+p)
                   for i,x in enumerate(radial(n,l)) for j,y in enumerate(radial(m,l)))
    def bare(n):return -Q(Z*Z,2*n*n)
    spectrum=[];checks=0;k=5
    for l in range(4):
        ns=range(l+1,l+k+1)
        S=[[moment(n,m,l,Q(0),0) for m in ns] for n in ns]
        need(all(S[i][j]>0 if i==j else S[i][j]==0 for i in range(k) for j in range(k)),
             "hydrogenic overlap failed")
        def mat(W):
            res=[[Q(0)]*k for _ in range(k)]
            for i,n in enumerate(ns):
                for j in range(i,k):
                    res[i][j]=res[j][i]=sum(c*moment(n,ns[j],l,t,p) for (t,p),c in W.items() if c)
            return res
        v,vv=mat(V),mat(VV)
        # Complement of the exact 5-dimensional hydrogenic block is
        # bounded below by q0 because V is everywhere nonnegative.
        q0=bare(l+k+1)
        B=[[vv[i][j]-sum(v[i][h]*v[h][j]/S[h][h] for h in range(k))
            for j in range(k)] for i in range(k)]
        for j in range(4-l):
            x=given[l,j]
            if x>bare(l+1+j):
                need(x<q0,"atomic endpoint above complement floor")
                M=[[v[a][b]+((bare(ns[a])-x)*S[a][a] if a==b else 0)-B[a][b]/(q0-x)
                    for b in range(k)] for a in range(k)]
                need(neg_count(M)<=j,"atomic endpoint not certified by Schur count")
                checks+=1
            spectrum.extend([x]*(2*l+1))
    spectrum=sorted(spectrum+[-Q(Z*Z,50)]*N)
    # Endpoints in each spin component, degeneracy 2l+1; no SU(2)
    # transfer assumed. Lower-spin proposal data may be reused by directly
    # evaluating occupations in the actual target sector.
    return sum(spectrum[:up])+sum(spectrum[:dn])+C,checks


def verify(instance_raw, certificate_raw):
    need(len(instance_raw)<=MAX_SOURCE and len(certificate_raw)<=MAX_CERT,"file exceeds proof size limit")
    instance=parse(instance_raw);cert=parse(certificate_raw)
    fields(cert,CERT_FIELDS)
    need(cert["proof_type"]==PROOF_TYPE and cert["unit"]=="hartree-total", "unknown proof type or units")
    z,n,spin,nuclear=molecule(instance)
    need(cert["instance_id"]==instance["instance_id"] and cert["source_sha"]==binding(instance_raw) and cert["source_sha256"]==sha256(instance_raw).hexdigest(),
         "instance id or actual source bytes do not match certificate")
    need(type(cert["atom"]) is dict and cert["atom"].get("spin")==list(spin),"atomic proof must use exact molecular spin sector")
    claimed=rat(cert["lower_total"])
    atomic,checks=atomic_spectrum(cert["atom"],z,n)
    total=atomic+nuclear
    need(claimed<=total,"claimed molecular lower exceeds certified total")
    return {"verified":True,"code":"proved","proof_type":PROOF_TYPE,
            "instance_id":instance["instance_id"],"source_sha":binding(instance_raw),
            "source_sha256":sha256(instance_raw).hexdigest(),"certificate_sha256":sha256(certificate_raw).hexdigest(),
            "unit":"hartree-total","atomic_lower":str(atomic),"nuclear_lower":str(nuclear),
            "proved_lower_total":str(total),"claimed_lower_total":str(claimed),"schur_checks":checks,
            "spin":list(spin)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance-file",required=True,help="trusted official input JSON file")
    p.add_argument("--certificate",required=True,help="untrusted declarative certificate JSON")
    a=p.parse_args(argv)
    try:
        result=verify(read_limited(a.instance_file,MAX_SOURCE),read_limited(a.certificate,MAX_CERT))
    except (Refused, ValueError, TypeError, KeyError, ArithmeticError, OSError, RecursionError) as e:
        result={"verified":False,"code":"refused","reason":str(e) if isinstance(e,Refused) else type(e).__name__}
    print(json.dumps(result,sort_keys=True))
    return 0 if result["verified"] else 1


if __name__=="__main__":
    sys.exit(main())

