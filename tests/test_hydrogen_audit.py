"""The pair audit must retain the orbital dimensions and independent checks."""
from copy import deepcopy

import jax
import numpy as np

from adapters.mps_numpy import write_mps
from qrec_verify import chem, instance as I, mps, research as R

jax.config.update("jax_enable_x64", True)


def test_hydrogen_mps_evidence(tmp_path):
    inst = I.load("Hchain/chain_10_O_R1.8_ccpvtz")
    # Retain the twelve best-conditioned directions of the 140-function basis.
    s, u = np.linalg.eigh(chem.molecule(inst).intor("int1e_ovlp"))
    frame = u[:, -12:] / np.sqrt(s[-12:])
    tensors = [np.eye(4)[i].reshape(1, 4, 1) for i in [3, 0] * 5 + [0, 0]]
    path = write_mps(str(tmp_path / "chain.h5"), tensors, range(12), "electron", orbitals=frame)
    c = mps.evaluate(inst, path, seed=2, n_samples=32, log=lambda *_: None)
    meta = dict(instance_sha256=R.fingerprint(inst), verifier_sha256=R.source_digest(),
                checkpoint_sha256=R.file_digest(path), dependencies={"test": "1"})
    R.stamp(inst, c, meta)
    assert c["orbitals"] == dict(n=12, basis_functions=140, kind="the file's own")
    assert c["cut"] == 6 and c["second_cut"]["cut"] == 4 and c["sampling"]["n_samples"] == 32
    assert c["qualified"] and c["full_budget"] and not R.audit_card(inst, c, "A")

    missing = deepcopy(c)
    missing["gates"] = [g for g in c["gates"] if g["name"] != "second cut"]
    assert R.audit_card(inst, missing, "A")

    # If cost precludes the cut, the independent sample must still be sufficient.
    del c["second_cut"]
    next(g for g in c["gates"] if g["name"] == "second cut").update(status="warn", detail="skipped on cost")
    R.stamp(inst, c, meta)
    assert c["full_budget"] and not R.audit_card(inst, c, "A")
    short = dict(c, n_samples=31, sampling=dict(c["sampling"], n_samples=31))
    R.stamp(inst, short, meta)
    assert not short["full_budget"] and R.audit_card(inst, short, "A")
    assert R.audit_card(inst, dict(c, orbitals=dict(c["orbitals"], n=129)), "A")
    del c["orbitals"]
    assert R.audit_card(inst, c, "A")
