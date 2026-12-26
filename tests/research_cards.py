"""Minimal full-budget research cards for decision-rule unit tests."""
from qrec_verify import research as R


def card(inst, fields, *, mps=False):
    meta = dict(instance_sha256=R.fingerprint(inst), verifier_sha256=R.source_digest(),
                state_file_sha256="test-code", checkpoint_sha256="h", dependencies={"test": "1"})
    c = dict(instance_id=inst["instance_id"], variant="first", **({} if mps else
             {"stop": "budget", "budget_samples": R.budget(inst), "n_samples": R.budget(inst)}))
    if mps:
        c.update(kind="mps", method="exact MPS contraction", deterministic=True)
    c.update(fields)
    if not mps:
        chains = R.standard_chains(inst, c["variant"])[0]
        c.update(n_burn=R.burn_floor(inst, c["variant"]), n_chains=chains, n_steps=R.budget(inst)//chains)
    R.stamp(inst, c, meta)
    return c
