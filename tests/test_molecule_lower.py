"""Independent molecule lower-check entry point, including optimized Python."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as Q

from qrec_verify import molecule_lower as lower

ROOT=Path(__file__).resolve().parent.parent
DATA=Path(__file__).resolve().parent/"data"


class MoleculeLowerTests(unittest.TestCase):
    def fixture(self,method):
        return ((DATA/f"molecule_lower_{method}_instance.json").read_bytes(),
                json.loads((DATA/f"molecule_lower_{method}_cert.json").read_text()))

    def cli(self,raw,cert,optimized=False):
        with tempfile.TemporaryDirectory() as dir:
            source=Path(dir)/"instance.json";source.write_bytes(raw)
            claim=Path(dir)/"claim.json"
            claim.write_bytes(cert if type(cert) is bytes else json.dumps(cert).encode())
            cmd=[sys.executable]+(["-O"] if optimized else [])+[
                "-m","qrec_verify.molecule_lower","--instance-file",str(source),"--certificate",str(claim)]
            ret=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=45)
        self.assertEqual(ret.stderr,"")
        return ret.returncode,json.loads(ret.stdout)

    def test_positive_all_methods_and_fixed_sector(self):
        for meth in ("single","multi","angular"):
            with self.subTest(method=meth):
                raw,cert=self.fixture(meth)
                code,r=self.cli(raw,cert)
                self.assertEqual(code,0);self.assertTrue(r["verified"])
                self.assertEqual(r["source_sha"],cert["source_sha"])
                self.assertEqual(r["source_sha256"],hashlib.sha256(raw).hexdigest())
                self.assertEqual(Q(r["claimed_lower_total"]),Q(cert["lower_total"]))
                self.assertGreaterEqual(Q(r["proved_lower_total"]),Q(cert["lower_total"]))
                if meth=="angular":
                    self.assertEqual(r["spin"],[6,4])
                    self.assertEqual(r["proved_lower_total"],"-8465841855157/60750000000")
                else:self.assertEqual(r["proved_lower_total"],cert["lower_total"])

    def test_single_optimized(self):
        raw,cert=self.fixture("single")
        code,r=self.cli(raw,cert,True)
        self.assertEqual(code,0);self.assertTrue(r["verified"])

    def test_malformed_witnesses(self):
        raw,base=self.fixture("single")
        cases=[]
        def changed(f):
            x=copy.deepcopy(base);f(x);cases.append(x)
        changed(lambda b:b.update(source_sha="0"*40))
        changed(lambda b:b.update(source_sha256="0"*64))
        changed(lambda b:b.update(unit="hartree-per-electron"))
        changed(lambda b:b.update(proof_type="arbitrary-python"))
        changed(lambda b:b.update(instance_id="Molecule/other_q1_s0_none"))
        changed(lambda b:b.update(nuclear_lower="999999"))
        changed(lambda b:b["atom"].update(Z=4))
        changed(lambda b:b["atom"].update(spin=[2,0]))
        changed(lambda b:b["atom"].update(q="1/3"))
        changed(lambda b:b["atom"].update(kappa="0"))
        changed(lambda b:b["atom"].update(k=100))
        changed(lambda b:b["atom"]["levels"][0].__setitem__(2,"1"))
        changed(lambda b:b["atom"]["levels"].__setitem__(0,b["atom"]["levels"][1]))
        changed(lambda b:b.update(lower_total=str(Q(b["lower_total"])+Q(1,10**12))))
        for optimized in (False,True):
            for i,x in enumerate(cases):
                with self.subTest(i=i,optimized=optimized):
                    code,r=self.cli(raw,x,optimized)
                    self.assertNotEqual(code,0);self.assertFalse(r["verified"])

    def test_bad_interval_and_schur_counts(self):
        for method,key in (("multi","nodes"),("angular","angular_nodes")):
            raw,cert=self.fixture(method)
            cert["atom"][key][0][1]="999"
            code,r=self.cli(raw,cert,True)
            self.assertNotEqual(code,0);self.assertFalse(r["verified"])

    def test_malformed_instance_despite_rebound_hashes(self):
        raw,base=self.fixture("single")
        def alter(f):
            obj=json.loads(raw);f(obj)
            cert=copy.deepcopy(base);bad=json.dumps(obj).encode()
            cert.update(source_sha=lower.binding(bad),source_sha256=hashlib.sha256(bad).hexdigest())
            return bad,cert
        for f in (lambda a:a["params"].update(ecp="unsupported"),
                  lambda a:a["params"].update(charge=2),
                  lambda a:a["params"].update(N_up=2,N_dn=0),
                  lambda a:a["params"]["geometry"][1].update(r=[0,0,0]),
                  lambda a:a["params"]["geometry"][1].update(r=[0,0,2]),
                  lambda a:a["params"].update(basis="ccpvdz-ecp"),
                  lambda a:a.update(boundary="P")):
            raw2,cert=alter(f)
            code,r=self.cli(raw2,cert,True)
            self.assertNotEqual(code,0);self.assertFalse(r["verified"])
        # Same physics is not enough: binding covers exact official bytes.
        code,r=self.cli(raw+b"\n",base,True)
        self.assertNotEqual(code,0);self.assertFalse(r["verified"])

    def test_duplicates_and_nonfinite_json(self):
        raw,cert=self.fixture("single")
        bad=b'{"unit":"hartree-total",'+json.dumps(cert).encode()[1:]
        code,r=self.cli(raw,bad,True)
        self.assertNotEqual(code,0);self.assertFalse(r["verified"])
        raw2=raw.replace(b'"n_electrons": 2',b'"n_electrons": NaN')
        code,r=self.cli(raw2,cert,True)
        self.assertNotEqual(code,0);self.assertFalse(r["verified"])

    def test_congruence_handles_zero_diagonal_and_singular(self):
        for a,n in [([[0,1],[1,0]],1),([[0,0],[0,0]],0),([[1,1],[1,1]],0),
                    ([[-1,-1],[-1,-1]],1),([[2,1,0],[1,0,1],[0,1,-3]],2)]:
            self.assertEqual(lower.neg_count([[Q(x) for x in row] for row in a]),n)


if __name__=="__main__":
    unittest.main()

