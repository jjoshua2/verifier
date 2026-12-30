"""The pair audit must retain the orbital dimensions and the independent cut report."""
from qrec_verify import instance as I, research as R
from research_cards import card


def test_hydrogen_mps_evidence():
    inst = I.load("Hchain/chain_10_O_R1.8_ccpvtz")
    c = card(inst, dict(energy_per_site=-.1, sigma_per_site=0., seed=2,
                        status="warn", qualified=True, state_hash="h"), mps=True)
    c["orbitals"] = dict(n=12, basis_functions=140, kind="the file's own")
    assert R.audit_card(inst, c, "A")
    c["gates"].append(dict(name="second cut", status="pass"))
    assert not R.audit_card(inst, c, "A")
    c["gates"][-1].update(status="warn", detail="skipped on cost")
    assert not R.audit_card(inst, c, "A")
    c["orbitals"]["n"] = 129
    assert R.audit_card(inst, c, "A")
    del c["orbitals"]
    assert R.audit_card(inst, c, "A")
