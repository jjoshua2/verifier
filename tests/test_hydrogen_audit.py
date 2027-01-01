"""The pair audit must retain the orbital dimensions and the independent cut report."""
from qrec_verify import chem, chem_large, instance as I, research as R
from research_cards import card


def test_hydrogen_mps_evidence():
    inst = I.load("Hchain/chain_10_O_R1.8_ccpvtz")
    c = card(inst, dict(energy_per_site=-.1, sigma_per_site=0., seed=2,
                        status="warn", qualified=True, state_hash="h"), mps=True)
    c["orbitals"] = dict(n=12, basis_functions=140, kind="the file's own")
    c["integral_checks"] = dict(overlap_min=.25, overlap_max=2., coefficient_norm=2., orthogonality_error=1e-13, columns=[0, 1, 2],
                                tolerance=chem.INTEGRAL_TOL, max_coulomb_error=0., max_exchange_error=0., min_self=0., max_asymmetry=0.)
    sample = dict(seed=2, n_samples=64, connected_per_sample=chem_large.n_connected(12, 5, 5), mean_total=c["energy_total"],
                  stderr_total=0., sample_variance_total=0., imag_mean=0., imag_stderr=0., imag_max=0., z=0.)
    c.update(cut=6, second_cut=dict(cut=4, energy_total=c["energy_total"]), n_samples=64, sampling=sample)
    gates = [g for g in c["gates"] if g["name"] != "second cut"]

    def errors(status, **change):
        """Of the card, scored again, with this verdict on the second cut"""
        new = dict(c, gates=gates + ([dict(name="second cut", status=status)] if status else []), **change)
        if status == "warn":
            del new["second_cut"]
        R.stamp(inst, new, new["research"])
        return R.audit_card(inst, new, "A")

    assert errors(None)
    assert not errors("pass")
    assert not errors("warn")
    assert errors("warn", sampling=None)
    assert errors("pass", orbitals=dict(c["orbitals"], n=129))
    assert errors("pass", orbitals=None)
