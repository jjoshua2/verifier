"""Cross-check the scorer's plan against metadata from the new evaluation paths."""
from types import SimpleNamespace

import pytest

from qrec_verify import instance as I, research as R
from op_verify import combine
from research_cards import card


def two(mps=False):
    inst = I.load("J1J2/square_16_P_0.5")
    a, b = (card(inst, dict(energy_per_site=-.1, sigma_per_site=0. if mps else .01,
                            status="pass", seed=i, qualified=True, state_hash="h", variant=v), mps=mps)
            for i, v in enumerate(("first", "second")))
    return inst, a, b


@pytest.mark.parametrize("mps", [False, True])
@pytest.mark.parametrize("plain", [False, True])
def test_local_speedups_are_not_heg(mps, plain):
    inst, a, b = two(mps)
    for c in (a, b):
        c["speedups"] = ("off" if plain else
                         {"variance_operator": {"used": True, "channels": "12 of 20"}} if mps else
                         {"energy_check": {"used": True, "rows_per_call": 64, "stopped_growing": "memory"}})
    result = combine(inst, a, b)
    assert result["verified"] and not R.accelerated(a), result["problems"]
    b["speedups"] = {"heg_kernel": {"used": False}}
    assert not combine(inst, a, b)["verified"]
    b["speedups"] = {"energy_check" if mps else "variance_operator": {"used": True}}
    assert not combine(inst, a, b)["verified"]


def test_hydrogen_orbital_evidence(tmp_path):
    inst = I.load("Hchain/chain_10_O_R1.8_sto6g")
    path = tmp_path/"frame.npz"
    path.write_bytes(b"test orbital checksum")
    args = SimpleNamespace(cmd="score", state=f"jax:{path}:build", params=None,
                           orbitals=path, plain=False, heg_burnin_refresh=False, kernel=None)
    plan = R.provenance(inst, args)
    # The score attaches the normalized orbital matrix after reading the instance.
    attached = dict(inst, state_orbitals={"C": [[1.0]]})
    assert R.provenance(attached, args) == plan
    c = card(inst, dict(energy_per_site=-.1, sigma_per_site=.01, status="pass", seed=4,
                        qualified=True, state_hash="h", variant="first"))
    from qrec_verify import chem
    c["orbitals"] = {"sha256": R.file_digest(path), "n": 10}
    c["integral_checks"] = chem.integrals(inst)["integral_checks"]
    R.stamp(inst, c, plan)
    for i, g in enumerate(c["kernel_checks"]):
        g.update(n=R.SC.KERNEL_CHECK["n" if not i else "n_block"], rtol=R.SC.KERNEL_CHECK["rtol"],
                 max_abs_diff=0., max_rel=0.)
    assert not R.audit_card(inst, c, "A")
    assert R.audit_card(inst, dict(c, research={k: v for k, v in plan.items() if k != "orbitals_sha256"}), "A")
    odd = dict(plan, orbitals_sha256="z" * 64)
    assert R.audit_card(inst, dict(c, research=odd, orbitals={"sha256": "z" * 64, "n": 10}), "A")
    assert R.audit_card(inst, dict(c, orbitals=dict(c["orbitals"], n=11)), "A")                 # more than the basis has
    c["orbitals"]["sha256"] = "other"
    assert R.audit_card(inst, c, "A")
