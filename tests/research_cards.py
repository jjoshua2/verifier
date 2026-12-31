"""Minimal full-budget research cards for decision-rule unit tests."""
from qrec_verify import research as R


def spin_record(inst, verdict, chains=128):
    """Numbers of the spin check that lead to this verdict"""
    from qrec_verify import heg_spins as HS
    n, up = inst["n_sites"], inst["params"]["N_up"]
    first, look = HS.cycles_of(n)
    t = {HS.BORDERLINE: -4.0, HS.UNSETTLED: 9.0}.get(verdict, 1.5)
    q = dict(recorded=10.0, after=10.0 + 0.5 * t, standard_error=0.5, t=t)
    return dict(verdict=verdict, detail="test", chains=chains, needed=min(up, n - up) / 2, exchanged=0.0 if verdict == HS.UNDECIDED else 60.0,
                tried=(first + HS.LOOKS * look) * (HS.PARTS if verdict in (HS.BORDERLINE, HS.UNDECIDED) else 1), worst_t=abs(t),
                neighbours=q, long_waves=dict(q, after=10.0, t=0.0), log_psi=dict(q, after=10.0, t=0.0))


def evidence(inst, c, name, verdict):
    """Another verdict of heg_crowding or heg_spin_order, with its gate"""
    from qrec_verify import heg_crowding as HC, heg_spins as HS
    c[name] = dict(verdict=verdict, detail="test") if name == "heg_crowding" else spin_record(inst, verdict, c["n_chains"])
    gate = (HC if name == "heg_crowding" else HS).gate(c[name])
    c["physics_gates"] = [g for g in c["physics_gates"] if g["name"] != gate["name"]] + [gate]


def exchanges(c, n):
    """The spin exchanges of a run without --plain, for n electrons"""
    from qrec_verify import heg_spins as HS
    first = HS.warm_up(c["n_burn"], n, c["moves"])
    c["spin_swaps"] = dict(warm_up=dict(tried=first, accepted=first // 4), per_sample=HS.SWAPS, protocol=HS.PROTOCOL,
                           all=dict(tried=first + HS.SWAPS * c["n_steps"], accepted=first // 4 + 2.5 * c["n_steps"]))
    c["research"]["heg_spin_swaps"] = True


def card(inst, fields, *, mps=False):
    meta = dict(instance_sha256=R.fingerprint(inst), verifier_sha256=R.source_digest(),
                state_file_sha256="test-code", checkpoint_sha256="h", dependencies={"test": "1"})
    c = dict(instance_id=inst["instance_id"], variant="first", **({} if mps else
             {"stop": "budget", "budget_samples": R.budget(inst), "n_samples": R.budget(inst)}))
    if mps:
        c.update(kind="mps", method="exact MPS contraction", deterministic=True)
    c.update(fields)
    for field in ("energy", "sigma"):
        per_site = c.get(field + "_per_site")
        if per_site is not None:
            c.setdefault(field + "_total", per_site * (R.I.per_site_divisor(inst) or 1.0))
    if not mps:
        chains = R.standard_chains(inst, c["variant"])[0]
        c.update(n_burn=R.burn_floor(inst, c["variant"]), n_chains=chains, n_steps=R.budget(inst)//chains)
        if R.SC.is_spin(inst) and c["variant"] == "second":
            c.setdefault("sweeps_per_sample", R.SC.SECOND_SWEEPS)
    names = ("format", "size", "real", "sector", "stated energy", "sampling") if mps else ("chains", "acceptance", "modes", *sorted(R.SPREAD_GATES))
    c["gates"] = [dict(name=name, status="pass") for name in names]
    if not mps:
        if inst["model"] in R.I.HEG_MODELS or R.MOL.is_continuum_hydrogen(inst):
            names = ["kinetic_paths", "kinetic_estimators", "continuity", "gradient", "compression", "antisymmetry"]
            names += ["madelung", "twist", "repeat"] if inst["model"] in R.I.HEG_MODELS else ["coulomb", "decay"]
            c["physics_gates"] = [{"name": name, "pass": True} for name in names]
            if inst["model"] in R.I.HEG_MODELS:
                from qrec_verify import heg_crowding as HC, heg_spins as HS
                one = 0 in (inst["params"].get("N_up"), inst["params"].get("N_dn"))
                evidence(inst, c, "heg_crowding", HC.CLEAR)
                evidence(inst, c, "heg_spin_order", HS.ONE_SPIN if one else HS.SETTLED)
                meta.update(heg_crowding=True, heg_spin_order=True, heg_spin_swaps=False)       # as with --plain
                c["values"] = dict(e_rhat=1.0, logabs_rhat=1.0, ess_bulk=3e4, ess_tail=3e4, sigma_ratio_max_min=1.0, geweke_z=0.0, halves_z=0.0,
                                   mser_cut_fraction=0.0, mser_cut_z=0.0, alpha=4.0, mode_weight=0.0, high_chain_delta_logabs=0.0,
                                   acceptance_mean=0.5, acceptance_last_over_first=1.0, chains_frozen_last_quarter=0)
            c.update(moves="one" if c["variant"] == "second" else "all", step_bohr=100.)
        else:
            block = (R.SC.SPIN if R.SC.is_spin(inst) else R.SC.FERMION)["block"]
            c["kernel_checks"] = [{"when": f"block {i}", "pass": True} for i in range(c["n_steps"] // block)]
            c["repeat_check"] = {"pass": True, "n": 8}
    R.stamp(inst, c, meta)
    return c
