"""Research CPU worker isolation, ordering and evidence."""
import json
import subprocess

import numpy as np
import pytest

import run_pair
from qrec_verify import continuum as C, research as R
from qrec_verify.heg_bands import BandProbe
from research_cards import card


def instance():
    return dict(instance_id="HEG2D/square_5_P_5_0_10", model="HEG2D", lattice="square",
                boundary="P", n_sites=5, params=dict(N_up=5, N_dn=0, rs=10, twist="Gamma"), rows=[])


@pytest.mark.parametrize("method,moves", [("revrev", "all"), ("fdpsi", "one")])
def test_workers_keep_every_sample_and_last_chunk(method, moves):
    import jax
    if jax.default_backend() != "cpu":
        pytest.skip("CPU only")
    jax.config.update("jax_enable_x64", True)
    cell = C.cell_from_instance(instance())
    model = C.slater_model(cell)
    opts = dict(seed=1234, n_chains=8, n_burn=50, thin=5, block=8, method=method, moves=moves,
                min_samples=128, chunk=11, max_seconds=600, log=lambda *_:None)
    left, right = BandProbe(cell), BandProbe(cell)
    baseline = C.collect(model, {}, cell, **opts, band_probe=left)
    threaded = C.collect(model, {}, cell, **opts, band_probe=right, heg_workers=3)
    for k, v in baseline.items():
        if isinstance(v, np.ndarray):
            assert v.tobytes()==threaded[k].tobytes(), k
    assert baseline['repeat_check']==threaded['repeat_check']
    assert left.report()==right.report()
    assert right.count==16


@pytest.mark.parametrize("upstream,model,n", [(True,"HEG3D",2),(False,"Hubbard",2),(False,"HEG2D",0)])
def test_pair_refuses_unsupported_workers(tmp_path, upstream, model, n):
    path = tmp_path/"i.json"
    path.write_text(json.dumps(dict(model=model)))
    with pytest.raises(SystemExit, match="2"):
        run_pair.main(["--instance-file",str(path),"--state","s","--dir",str(tmp_path/"scores"),
                       "--heg-workers",str(n)],upstream=upstream)
    assert not (tmp_path/"scores").exists()


def test_pair_records_and_forwards_workers(tmp_path, monkeypatch):
    inst = instance()
    path, state, dest = tmp_path/"i.json", tmp_path/"s.py", tmp_path/"pair"
    path.write_text(json.dumps(inst))
    state.write_text("# test fixture")
    seen = []
    def run(cmd, **kwargs):
        assert cmd[cmd.index("--heg-workers")+1]=="3"
        seen.append("--second" in cmd)
        if seen[-1]:
            return -9
        c = card(inst, dict(energy_per_site=-0.1, sigma_per_site=.01, status="warn",
                            seed=234, qualified=True, state_hash="x", heg_workers=3))
        c["research"] = json.loads((dest/"plan.json").read_text())["provenance"]
        c["speedups"] = {"heg_kernel": {"used": False, "why_not": "no kernel"}, "heg_workers": 3}
        from qrec_verify import heg_crowding as HC
        assert c["research"]["heg_crowding"] is True
        c["heg_crowding"] = dict(verdict=HC.CLEAR, detail="test")
        c["physics_gates"].append(HC.gate(c["heg_crowding"]))
        from qrec_verify import heg_spins as HS
        polarized = 0 in (inst["params"]["N_up"], inst["params"]["N_dn"])
        c["heg_spin_order"] = dict(verdict=HS.ONE_SPIN if polarized else HS.SETTLED, detail="test")
        c["physics_gates"].append(HS.gate(c["heg_spin_order"]))
        assert c["research"]["heg_spin_swaps"] is True
        if not polarized:
            c["spin_swaps"] = dict(warm_up=dict(tried=9, accepted=2.), all=dict(tried=99, accepted=20.), per_sample=HS.SWAPS)
        assert c["research"]["heg_workers"]==3
        (dest/"first.json").write_text(json.dumps(c))
        return 0
    monkeypatch.setattr(subprocess, "call", run)
    result = run_pair.main(["--instance-file",str(path),"--state",f"jax:{state}:build",
                            "--dir",str(dest),"--heg-workers","3","--seeds","234","235"])
    assert result==1 and seen==[False,True]


def test_missing_or_mismatched_counts_fail_audit():
    inst = instance()
    c = card(inst, dict(energy_per_site=-.1,sigma_per_site=.01,status="pass",qualified=True,
                        seed=11,state_hash="x",heg_workers=4))
    assert R.audit_card(inst,c,"test")
    c["research"]["heg_workers"] = 4
    assert not R.audit_card(inst,c,"test")
    for value in (None,0,True,4.,3):
        assert R.audit_card(inst,dict(c,heg_workers=value),"test")
    del c["heg_workers"]
    assert R.audit_card(inst,c,"test")
