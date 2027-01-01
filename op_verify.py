"""QMBL: Open Problems re-measurement: the command line around qrec_verify.

qrec_verify is QMBL's scorer (v1.7). This file reads the instance from a QMBL instance file
(`data/<model>/<instance>.json` of a QMBL checkout, so the energy to beat is QMBL's live one) and
adds `combine`, which turns two measurements of one state into one entry.

A state is a function returning log psi in the canonical basis (any sign rule belongs to the
state) plus its parameter file, written in any framework: `--state` names the adapter
(qrec_verify/external.py, adapters/README.md). The default is `build_model()` returning a flax
module plus a flax msgpack of its variables. For big fermion systems a state may add a bounded
local-energy kernel, used only after it agrees with NetKet's generic estimator on the verifier's
own samples.

    --state file.py:build_model --params state.msgpack     flax (default; also flax:file.py:build_model)
    --state torch:file.py:NAME  --params state.pt          PyTorch module + state_dict
    --state jax:file.py:NAME    --params state.npz         JAX function apply_fn(params, x) + pytree
    --state julia:state.jl     [--params FILE]             Julia logpsi(x::Matrix{Int8})
    --state c:libstate.so      [--params FILE]             C ABI logpsi (adapters/qmbl_state.h)
    --state python:file.py:NAME [--params FILE]            numpy host function

    python op_verify.py info        --instance-file F
    python op_verify.py neel-check  --instance-file F          (spins: Neel state at full size; t-J: one configuration)
    python op_verify.py fermi-sea   --instance-file F          (fermions: Fermi sea at full size)
    python op_verify.py logpsi-check --instance-file F --state model.py:build_model --params state.msgpack --configs x.npz
    python op_verify.py compare-evaluators --instance-file F --state ... --params ... --configs candidate.npz
    python run_pair.py --instance-file F --state ... --params ... --configs x.npz --dir fresh-output
    python op_verify.py ed-gate     --instance-file F --state ... --params ... --small SPEC --seed S
    python op_verify.py score       --instance-file F --state ... --params ... --seed S --out score_S.json [--second]
    python op_verify.py combine     --instance-file F score_A.json score_B.json [--out entry.json]
    python op_verify.py mps-score   --instance-file F --mps state.h5 --seed S --out score_S.json
    python op_verify.py lower-check --instance-file F --certificate C.json [--out result.json]
    python op_verify.py lower-bind  --instance-file F [--proof-type lattice-cluster]

An MPS can instead be submitted as an HDF5 file (MPS_FORMAT.md); `mps-score` evaluates it exactly by
contraction (sigma 0) and writes a scorecard of the same shape, so `combine` and the entry rule are the
same; its two measurements differ only in the seed of the sampling cross-check.

`lower-check` is separate from all of this: it checks a proof that E_lower <= E0 (LOWER_BOUNDS.md), exactly, and its
result is no entry, no target and no record. `lower-bind` prints the problem block such a certificate must carry.

Since v1.12 the submitted code runs in a child process (qrec_verify/isolate.py): a flax or JAX state comes back as a
compiled function (jax.export), any other state serves log psi over a pipe; the child cannot change the verifier,
the instance or the score files. Research combine requires one first and one second measurement
for sampled states. The second uses another sampler and another local-energy code (DESIGN.md).
Deterministic MPS contractions retain the separate agreement check.

Every energy printed per site is in QMBL's per-site units (S.S per site for spins, i.e. the Pauli
total / 4N; total / N for fermions).

The entry rule (2026-10-08 and 2026-10-12): every entry is listed wherever its energy
lands. A state is measured twice with independent sampler seeds, each with a fixed sample budget
(no precision target: sigma is reported as reached). The entry verifies when both measurements
qualify (every gate passes or only warns) and agree within 2.5 sigma combined; otherwise it is
listed with its problems as flags and takes no record mark. The entry's energy is their
inverse-variance mean. Its gap is (E - E_target) / |E_target|, where the target is QMBL's best
variational energy; it is a new record when it lies below the target by more than 2 sigma
combined (QMBL's tie rule, RULES.md 6). Where the instance has no variational energy yet, the
first verified entry sets the target and takes the mark; combine leaves that to the page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qrec_verify import instance as I          # noqa: E402
from qrec_verify import score as SC            # noqa: E402
from qrec_verify import external as EX         # noqa: E402
from qrec_verify import continuum as CT       # noqa: E402

from qrec_verify import research as R          # noqa: E402

VERSION = R.VERSION
AGREE_SIGMAS = 2.5
RECORD_SIGMAS = 2.0
DETERMINISTIC_RTOL = 1e-11      # two exact evaluations of one state (sigma 0) must agree to this
CONSTANT_RTOL = 1e-8            # see constant_tolerance: relative to the total energy,
CONSTANT_ATOL = 1e-6            # and never more than this, hartree


def load_instance(path: str) -> dict:
    inst = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    for k in ("instance_id", "model", "lattice", "n_sites", "params", "rows"):
        if k not in inst:
            raise SystemExit(f"{path}: not a QMBL instance file (no {k!r})")
    return inst


def hf_check(inst: dict, *, seed: int, min_samples: int = 4096) -> dict:
    """The electron gas's known state: the plane-wave Slater determinant, scored by the verifier,
    must give QMBL's Hartree-Fock energy (hf.mjs) within 4 sigma, and its kinetic local energy is
    the constant sum k^2 / 2 to 1e-9."""
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    cell = CT.cell_from_instance(inst)
    ref = CT.hf_energy(cell)
    model = CT.slater_model(cell)
    variables = model.init(jax.random.PRNGKey(0), np.zeros((1, cell.n * cell.dim)))
    card = CT.evaluate(inst, model, variables, seed=seed, min_samples=min_samples, log=lambda *_: None,
                       n_chains=64, n_burn=500, block=16)
    z = (card["energy_per_site"] - ref["E_HF_per_electron"]) / card["sigma_per_site"]
    lp = CT.logpsi_fn(model, variables)
    ke = jax.vmap(CT.kinetic_fn(lambda x: lp(x[None])[0], cell.n * cell.dim))
    x = np.random.default_rng(seed).uniform(size=(8, cell.n, cell.dim)) @ cell.A
    kin = np.asarray(ke(x.reshape(8, -1)))
    dk = float(np.max(np.abs(kin - ref["kinetic_per_electron"] * cell.n)))
    ok = abs(z) <= 4 and dk <= 1e-9 * max(1.0, abs(ref["kinetic_per_electron"] * cell.n)) and \
        all(g["pass"] for g in card["physics_gates"])
    return {"instance_id": inst["instance_id"], "hf_per_electron": ref["E_HF_per_electron"],
            "open_shell": ref["open_shell"], "vmc_per_electron": card["energy_per_site"],
            "sigma_per_electron": card["sigma_per_site"], "z": z, "kinetic_max_dev_total": dk,
            "physics_gates": card["physics_gates"], "pass": bool(ok)}


def constant_tolerance(inst: dict, a: dict, b: dict) -> float:
    """How far two scores of an exact eigenstate of electrons in space may lie apart, per site; 0 for every other pair.

    Such a state has the same local energy at every point, so its score has no statistics: the error bar only measures the rounding of
    the finite differences, and the two kinetic calculations differ by their own small errors. This applies only if the spread
    of the single local energies, not of their mean, lies below the tolerance in both scores. Any other pair is held to its error bars."""
    if not EX.continuous(inst):
        return 0.0
    total, spread = [c.get("energy_total") for c in (a, b)], [c.get("variance_total") for c in (a, b)]
    if not all(R.finite_number(v) for v in total) or not all(R.finite_number(v) and v >= 0 for v in spread):
        return 0.0
    tol = min(CONSTANT_RTOL * max(1.0, *map(abs, total)), CONSTANT_ATOL)
    return tol / (I.per_site_divisor(inst) or 1.0) if math.sqrt(max(spread)) <= tol else 0.0


def combine(inst: dict, a: dict, b: dict) -> dict:
    """Validate the shape of imported evidence before performing pair arithmetic."""
    try:
        if not isinstance(a, dict) or not isinstance(b, dict):
            raise ValueError("expected two scorecard objects")
        return _combine(inst, a, b)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, ArithmeticError) as exc:
        return dict(instance_id=inst.get("instance_id"), verifier=VERSION, verified=False,
                    claim_ready=False, new_record=False, problems=[f"malformed scorecard: {exc}"])


def _combine(inst, a, b):
    div = I.per_site_divisor(inst) or 1.0
    out = {"instance_id": inst["instance_id"], "verifier": VERSION,
           "measurements": [{k: c.get(k) for k in ("instance_id", "hamiltonian_sha256", "seed", "energy_per_site", "sigma_per_site", "status",
                                                    "qualified", "n_samples", "wall_s", "state_hash", "variant",
                                                    "verifier")}
                            for c in (a, b)]}
    # (v1.12) A first and a second measurement (score --second: another sampler and local-energy code) make the
    # pair a claim below a projected or extrapolated energy needs (DESIGN.md).
    variants = [c.get("variant") or "first" for c in (a, b)]
    out["variants"] = variants
    out["second_sampler"] = variants in (["first", "second"], ["second", "first"])
    # One of the two can have fallen back to the ordinary code. The pair is then still an accelerated one.
    accelerated = any(R.accelerated(c) for c in (a, b))
    problems = R.audit(inst, a, b, kernels=accelerated)
    out.update(evidence="accelerated" if accelerated else "research only", research=a.get("research"),
               problems=problems, verified=False, claim_ready=False, new_record=False)
    if accelerated:
        kernel = next((c["heg_kernel"] for c in (a, b) if isinstance(c.get("heg_kernel"), dict)), {})
        out.update(accelerated_pair=False,
                   heg_kernel={k: kernel.get(k) for k in ("name", "form", "sources_sha256", "verifier_commit")})
    if any("spin_swaps" in c for c in (a, b)):              # not the sampling of upstream, whatever code ran
        out["protocol"] = [c["spin_swaps"].get("protocol") if isinstance(c.get("spin_swaps"), dict) else None for c in (a, b)]
    out["unreliable_sigma_seeds"] = [c.get("seed") for c in (a, b) if R.unreliable_sigma(c)]
    if any(R.spin_screen(c) for c in (a, b)):
        problems.append("spin screens cannot contribute to a pair")
        return out
    if any(c.get("instance_id") != inst["instance_id"] or
           c.get("hamiltonian_sha256") != R.hamiltonian_digest(inst) for c in (a, b)):
        return out
    if not all(R.valid_estimate(c) for c in (a, b)):
        return out
    if a.get("state_hash") and b.get("state_hash") and a["state_hash"] != b["state_hash"]:
        problems.append("the two measurements are of different states")
    if a.get("seed") is not None and a.get("seed") == b.get("seed"):
        problems.append("the two measurements used the same seed")
    ea, eb = a["energy_per_site"], b["energy_per_site"]
    sa, sb = a["sigma_per_site"], b["sigma_per_site"]
    s_ab = math.hypot(sa, sb)
    if s_ab > 0:
        out["agreement_sigmas"] = abs(ea - eb) / s_ab
    else:   # deterministic (MPS contraction): equal up to rounding of the contraction order
        out["agreement_sigmas"] = 0.0 if abs(ea - eb) <= DETERMINISTIC_RTOL * max(1.0, abs(ea)) else math.inf
    constant = constant_tolerance(inst, a, b)
    if s_ab > 0 and out["agreement_sigmas"] > AGREE_SIGMAS and abs(ea - eb) <= constant:
        out["constant_local_energy_tolerance"] = constant             # accepted by this and not by the error bars
    elif out["agreement_sigmas"] > AGREE_SIGMAS:
        problems.append(f"the two measurements differ by {out['agreement_sigmas']:.1f} sigma (limit {AGREE_SIGMAS})")
    if sa > 0 and sb > 0:
        scale = min(sa, sb)
        w = ((scale / sa) ** 2, (scale / sb) ** 2)
        e = (w[0] * ea + w[1] * eb) / (w[0] + w[1])
        s = scale / math.sqrt(w[0] + w[1])
    else:   # a deterministic or zero-variance state: the two must agree exactly anyway
        if sa != sb:
            problems.append("one zero uncertainty and one nonzero uncertainty")
        e, s = ea / 2 + eb / 2, max(sa, sb)
    if "constant_local_energy_tolerance" in out:                      # no statistics: the error is that of the finite differences
        e, s = ea / 2 + eb / 2, max(math.hypot(sa, sb), abs(ea - eb))
        out["sigma_from"] = "the difference of the two scores"
    out["energy_per_site"], out["sigma_per_site"] = e, s
    out["energy_total"], out["sigma_total"] = e * div, s * div
    if not R.valid_estimate(out):
        problems.append("invalid combined energy or uncertainty")
        return out

    # On an open instance the target is the best variational energy; on a solved one (calibration)
    # it is the exact energy, which no state can beat.
    t = I.target(inst)
    if t is None:
        # No variational energy on the instance yet: the first verified entry sets the target and
        # takes the record mark, which only the list of entries can decide (the page orders them).
        out["target"] = None
        out["gap"] = None
        out["new_record"] = None
        out["first_state_candidate"] = not problems
    else:
        te, ts = t["energy"] / div, (t.get("sigma") or 0.0) / div
        out["target"] = {"energy_per_site": te, "sigma_per_site": t.get("sigma") and ts,
                         "method": t.get("method"), "reference": t.get("reference")}
        out["gap"] = (e - te) / abs(te) if te else None
        out["new_record"] = t.get("bound_type") != "exact" and (te - e) > RECORD_SIGMAS * math.hypot(s, ts)
    # Keep the additional upstream plausibility check for claims below estimates.
    out["below_estimates"] = [{"energy_per_site": r["energy"] / div, "bound_type": r["bound_type"],
                                "method": r.get("method")}
                               for r in inst["rows"] if r.get("bound_type") in ("projected", "extrapolated")
                               and not r.get("defect") and out["energy_total"] < r["energy"]]
    from qrec_verify import atoms
    note = atoms.not_comparable(inst)
    if note:                                # another Hamiltonian: no comparison with a listed value and so no claim
        out.update(listed_energies=note, target=None, gap=None, new_record=False, below_estimates=[], first_state_candidate=False)
    assumed = I.provisional(inst)
    if assumed:                             # verified for the Hamiltonian as built: no comparison with a listed value and so no claim
        out.update(provisional=assumed, target=None, gap=None, new_record=False, below_estimates=[], first_state_candidate=False)
    ex = None if note or assumed else I.exact_record(inst)
    if ex is not None:
        out["exact_check"] = I.exact_check(ex, out["energy_total"], out["sigma_total"])
        if out["exact_check"]["below"]:
            problems.append("below the exact energy: a bug, not a result")
    from qrec_verify import heg_crowding as HC
    crowding_skipped = any(
        (isinstance(c.get("research"), dict) and c["research"].get("heg_crowding") is False)
        or (isinstance(c.get("crowded_starts"), dict) and c["crowded_starts"].get("verdict") == HC.NOT_RUN
            and "skipped" in str(c["crowded_starts"].get("detail", "")))
        for c in (a, b)
    )
    if crowding_skipped and not accelerated:
        problems.append("crowded-start check was skipped (--no-heg-crowding)")
    out["problems"] = problems
    out["verified"] = not problems
    out["claim_ready"] = not (problems or note or assumed) and (not out["below_estimates"] or out["second_sampler"])
    if problems and out.get("first_state_candidate"):
        out["first_state_candidate"] = False
    if problems and out["new_record"]:
        out["new_record"] = False          # a flagged entry is listed, never marked
    if accelerated:
        # A verdict of its own: everything a pair needs, with the kernel's code in place of the state's in the
        # sampler and the recorded energies. Never a verified pair, a claim or a record.
        out.update(accelerated_pair=not problems, verified=False, claim_ready=False, new_record=False)
        out.pop("first_state_candidate", None)
    return out


def lower(a) -> int:
    """lower-check and lower-bind: 0 verified, 1 refused (the result says why)."""
    from qrec_verify import lower as LB
    raw = pathlib.Path(a.instance_file).read_bytes()
    if a.cmd == "lower-bind":
        try:
            print(LB.to_json(LB.binding(raw, a.proof_type)))
        except LB.Rejected as exc:
            print(f"[lower-bind] {exc.code}: {exc.reason}", file=sys.stderr)
            return 1
        return 0
    r = LB.verify(raw, pathlib.Path(a.certificate).read_bytes())
    txt = LB.to_json(r)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(txt)
    print(txt)
    return 0 if r["verified"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="quick diagnostic on fixed inputs, never a measurement")
    p.add_argument("--instance-file", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--state")
    mode.add_argument("--mps")
    p.add_argument("--params")
    p.add_argument("--kernel")
    p.add_argument("--host-chunk", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p = sub.add_parser("heg-crowding", help="the crowded-start check of every HEG score alone, before paying for one: "
                       "does the state hide weight in crowded configurations?")
    p.add_argument("--instance-file", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--params")
    p.add_argument("--host-chunk", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--moves", type=int, help="moves of every chain in each of the two sets (default 50 per electron, "
                   "at least 4000)")
    p.add_argument("--out")
    p.set_defaults(kernel=None)
    for name in ("info", "neel-check", "fermi-sea", "hf-check"):
        sub.add_parser(name).add_argument("--instance-file", required=True)
    for name in ("score", "ed-gate", "logpsi-check", "compare-evaluators"):
        p = sub.add_parser(name)
        p.add_argument("--instance-file", required=True)
        p.add_argument("--state", required=True,
                       help="[flax:|torch:|jax:|python:]file.py:NAME, julia:file.jl or c:lib.so (adapters/README.md)")
        p.add_argument("--params", default=None,
                       help="parameter file: flax msgpack, torch state_dict, npz/msgpack pytree, or a file the "
                            "julia/c/python state reads itself")
        p.add_argument("--host-chunk", type=int, default=None,
                       help=f"most configurations per call of a host state (default {EX.DEFAULT_CHUNK})")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--out", default=None)
        p.add_argument("--kernel", default=None, help="file.py:factory(model, instance) -> fn(variables, x) -> e_loc")
        p.add_argument("--orbitals", default=None,
                       help="hydrogen in a Gaussian basis: .npz with `orbitals` (n_ao, m), the orthonormal orbitals "
                            "the state is written in (at most 128; default: the Loewdin orbitals of the whole basis)")
        p.add_argument("--max-hours", type=float, default=SC.MAX_HOURS_DEFAULT)
        p.add_argument("--chunk-size", type=int, default=None)
        p.add_argument("--progress", default=None,
                       help="(v1.14.3) file the samplers rewrite after each block: '<samples> <budget> <seconds>'")
        p.add_argument("--min-samples", type=int, default=None)
        p.add_argument("--sigma-target", type=float, default=None)
        if name == "score":
            p.add_argument("--second", action="store_true",
                           help="the second measurement: another sampler and another local-energy code (DESIGN.md)")
            p.add_argument("--early-abort", action="store_true",
                           help="spin screen only, stop on extreme samples, start mismatch or infeasible burn")
            p.add_argument("--abort-report", help="new spin diagnostics JSON path (alone, observe only)")
            p.add_argument("--spin-trace", action="store_true",
                           help="save per-site energies and two configurations per block next to the spin report")
            starts = p.add_mutually_exclusive_group()
            starts.add_argument("--spin-starts", help="screen with stored x and optional crowded spin rows (.npz)")
            starts.add_argument("--spin-warm-start", help="screen from an aborted run's physical spin rows (.npz)")
            p.add_argument("--spin-burn", type=int, help="spin sweeps for a screen (below 4096 cannot verify)")
            p.add_argument("--spin-guide", help="NPZ with symmetric f for corrected determinant-guided spin burn")
            p.add_argument("--spin-hybrid", action="store_true",
                           help="with --spin-guide, use corrected PT, four physical guide refreshes and a full exchange sweep on the first score")
            p.add_argument("--spin-compact", action="store_true",
                           help="pack zero-weight spin padding on the second sampler only (on unless --plain)")
            p.add_argument("--spin-host-dedup", action="store_true",
                           help="evaluate runs of identical C host inputs once in the first NetKet energy callback, "
                                "if a first check agrees (on for C spin states unless --plain)")
            p.add_argument("--spin-batch", type=int,
                           help="bound spin proposal evaluation batches for JAX and Flax (keeps all chains)")
            p.add_argument("--spin-chains", type=int,
                           help="diagnostic only: change chain count for --second on a spin lattice")
            p.add_argument("--plain", action="store_true",
                           help="ordinary code only: turn off everything that happens by itself (compiled gas kernels and "
                                "workers, saved lattice progress, automatic row batching, faster spin estimator, spin report, stop of a run that can't "
                                "finish in time)")
            p.add_argument("--heg-workers", type=int,
                           help="concurrent HEG local-energy chunks on CPU (default: chosen from the cores and free memory)")
            p.add_argument("--heg-residuals", action="store_true",
                           help="report held-out HEG local-energy residuals, diagnostic only")
            p.add_argument("--no-heg-crowding", action="store_true",
                           help="skip the crowded-start check at the end of an HEG score (the card says so)")
            p.add_argument("--heg-burnin-refresh", action="store_true",
                           help="(opt-in HEG only) exact whole-cell Metropolis redraw between Gaussian burn-in blocks")
        if name == "ed-gate":
            p.add_argument("--small", required=True)
            p.add_argument("--rtol", type=float, default=1e-3)
        if name == "compare-evaluators":
            p.add_argument("--atol", type=float, default=1e-7)
            p.add_argument("--rtol", type=float, default=1e-7)
            p.add_argument("--allow-global-phase", action="store_true")
            p.add_argument("--heg-fd-screen", action="store_true",
                           help="HEG fixtures only: screen kinetic via fourth-order differences without using AD")
        if name in ("logpsi-check", "compare-evaluators"):
            p.add_argument("--configs", required=True)
    p = sub.add_parser("mps-score", help="exact energy of an MPS file (MPS_FORMAT.md)")
    p.add_argument("--instance-file", required=True)
    p.add_argument("--mps", required=True, help="HDF5 file in the format of MPS_FORMAT.md")
    p.add_argument("--seed", type=int, required=True, help="seed of the sampling cross-check")
    p.add_argument("--out", default=None)
    p.add_argument("--n-samples", type=int, default=512, help="perfect samples for the cross-check (0: skip)")
    p.add_argument("--max-gb", type=float, default=None, help="memory limit of the contraction")
    p.add_argument("--max-tflop", type=float, default=None, help="operation limit of the contraction")
    p.add_argument("--variance", choices=("auto", "yes", "no"), default="auto")
    p.add_argument("--plain", action="store_true",
                   help="variance with the full H^2 operator and the dense cost limit, as in QMBL's verifier. "
                        "Same value, for comparisons only")
    p = sub.add_parser("lower-check", help="check a certified lower bound on the ground-state energy (LOWER_BOUNDS.md)")
    p.add_argument("--instance-file", required=True)
    p.add_argument("--certificate", required=True)
    p.add_argument("--out", default=None)
    p = sub.add_parser("lower-bind", help="print the problem block of a lower-bound certificate for an instance")
    p.add_argument("--instance-file", required=True)
    p.add_argument("--proof-type", default="lattice-cluster")
    p = sub.add_parser("combine")
    p.add_argument("--instance-file", required=True)
    p.add_argument("scores", nargs=2)
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if a.cmd in ("lower-check", "lower-bind"):      # reads the instance itself, with exact decimals
        return lower(a)

    if getattr(a, "seed", None) is not None and not 0 <= a.seed < 2**32:
        ap.error("use a seed from 0 to 4294967295")
    if getattr(a, "min_samples", None) is not None and a.min_samples <= 0:
        ap.error("--min-samples must be positive")
    if any(getattr(a, key, None) is not None and getattr(a, key) <= 0 for key in ("chunk_size", "host_chunk")):
        ap.error("chunk sizes must be positive")
    if hasattr(a, "max_hours") and (not math.isfinite(a.max_hours) or a.max_hours <= 0):
        ap.error("--max-hours must be finite and positive")
    inst = load_instance(a.instance_file)
    div = I.per_site_divisor(inst)

    if a.cmd == "probe":
        from qrec_verify import probe
        if a.mps and (a.params or a.kernel or a.host_chunk):
            ap.error("probe --mps does not take state arguments")
        if a.out:
            pathlib.Path(a.out).resolve().parent.mkdir(parents=True, exist_ok=True)
        result = probe.run(inst, a)
        text = SC.to_json(result)
        if a.out:
            pathlib.Path(a.out).write_text(text + "\n")
        print(text)
        return 0 if result["pass"] else 1

    if a.cmd == "combine":
        cards = [json.loads(pathlib.Path(f).read_text()) for f in a.scores]
        if not all(isinstance(c, dict) for c in cards):
            ap.error("expected two JSON scorecards")
        r = combine(inst, *cards)
        txt = SC.to_json(r)
        if a.out:
            pathlib.Path(a.out).write_text(txt)
        print(txt)
        return 0 if r["verified"] or r.get("accelerated_pair") else 1

    if a.cmd == "mps-score":
        from qrec_verify import mps as MPS
        try:
            import jax
            jax.config.update("jax_enable_x64", True)
        except ImportError:
            pass        # the sampling cross-check is skipped with a warning
        lim = {k: v for k, v in (("max_gb", a.max_gb), ("max_tflop", a.max_tflop)) if v is not None}
        meta = R.provenance(inst, a)
        card = MPS.evaluate(inst, a.mps, seed=a.seed, n_samples=a.n_samples, limits=lim, variance=a.variance,
                            fast=not a.plain)
        R.stamp(inst, card, meta)
        card["__METRIC__"] = card["energy_per_site"]
        out = SC.to_json(card)
        if a.out:
            pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.out).write_text(out)
        e = card["energy_per_site"]
        print(f"[mps-score] E/site {'none' if e is None else f'{e:.12f}'} (exact contraction), status "
              f"{card['status']}, qualified {card['qualified']}; "
              + "; ".join(f"{g['name']} {g['status']}" for g in card["gates"]), flush=True)
        return 0 if card["qualified"] else 3

    import jax
    jax.config.update("jax_enable_x64", True)

    if a.cmd == "hf-check":
        r = hf_check(inst, seed=0)
        print(SC.to_json(r))
        return 0 if r["pass"] else 1
    from qrec_verify import molecule as MOL, quantum_dot as QD
    if inst["model"] == "QDot2D" and a.cmd in ("info", "neel-check"):
        report = QD.info(inst) if a.cmd == "info" else QD.determinant_check(inst)
        print(SC.to_json(report))
        return 0 if a.cmd == "info" or report["pass"] else 1
    if inst["model"] in I.SOLID_MODELS and a.cmd in ("info", "neel-check"):
        from qrec_verify import solids
        report = solids.info(inst) if a.cmd == "info" else solids.check(inst)
        print(SC.to_json(report))
        return 0 if a.cmd == "info" or report["pass"] else 1
    if I.in_space(inst) and a.cmd in ("info", "neel-check"):
        from qrec_verify import atoms
        report = atoms.info(inst) if a.cmd == "info" else atoms.uhf_check(inst)
        print(SC.to_json(report))
        return 0 if a.cmd == "info" or report["pass"] else 1
    if a.cmd == "info" and MOL.is_continuum_hydrogen(inst):     # (v1.10) hydrogen in continuous space
        mol = MOL.molecule_of(inst)
        t, q = I.target(inst), I.record(inst)
        info = {"instance_id": inst["instance_id"], "model": inst["model"], "params": inst["params"],
                "lattice": inst["lattice"], "boundary": inst.get("boundary"), "n_electrons": mol.n,
                "n_up": mol.n_up, "n_dn": mol.n_dn, "protons_bohr": mol.atoms.tolist(),
                "nuclear_repulsion": MOL.nuclear_repulsion(mol), "per_site_divisor": div,
                "units": "hartree, total energy with the nuclear repulsion; per atom E / N",
                "target": None if t is None else {"energy_per_site": t["energy"] / div, "method": t.get("method"),
                                                  "bound_type": t.get("bound_type")},
                "qmbl_record": None if q is None else {"energy_per_site": q["energy"] / div,
                                                       "method": q.get("method"), "bound_type": q.get("bound_type")},
                "budget_samples": MOL.MOLECULE["min_samples"], "sampler": dict(MOL.MOLECULE, n_chains=MOL.CHAINS),
                "known_state": "neel-check scores the RHF determinant (cc-pVDZ) against pyscf's RHF energy"}
        print(SC.to_json(info))
        return 0
    if a.cmd == "neel-check" and MOL.is_continuum_hydrogen(inst):
        r = MOL.rhf_check(inst)
        print(SC.to_json(r))
        return 0 if r["pass"] else 1
    if a.cmd == "info" and inst["model"] in I.HEG_MODELS:
        cell = CT.cell_from_instance(inst)
        div = I.per_site_divisor(inst)
        t, q = I.target(inst), I.record(inst)
        info = {"instance_id": inst["instance_id"], "model": inst["model"], "params": inst["params"],
                "lattice": inst["lattice"], "n_electrons": cell.n, "cell_vectors_bohr": cell.A.tolist(),
                "per_site_divisor": div, "units": "hartree per electron",
                "target": None if t is None else {"energy_per_site": t["energy"] / div, "method": t.get("method"),
                                                  "bound_type": t.get("bound_type")},
                "qmbl_record": None if q is None else {"energy_per_site": q["energy"] / div,
                                                       "method": q.get("method"), "bound_type": q.get("bound_type")},
                "budget_samples": CT.HEG["min_samples"], "sampler": CT.HEG,
                "known_state": CT.hf_energy(cell)}
        print(SC.to_json(info))
        return 0
    if a.cmd == "info":
        t, q = I.target(inst), I.record(inst)
        info = {"instance_id": inst["instance_id"], "model": inst["model"], "params": inst["params"],
                "boundary": inst.get("boundary"), "n_sites": inst["n_sites"], "per_site_divisor": div,
                "dof": I.expected_dof(inst), "einf": I.expected_einf(inst),
                "target": None if t is None else {"energy_per_site": t["energy"] / div, "sigma_per_site":
                                                  None if t.get("sigma") is None else t["sigma"] / div,
                                                  "method": t.get("method"), "bound_type": t.get("bound_type")},
                "qmbl_record": None if q is None else {"energy_per_site": q["energy"] / div,
                                                       "method": q.get("method"), "bound_type": q.get("bound_type")},
                "budget_samples": SC.settings(inst)["min_samples"],
                "sampler": SC.settings(inst)}
        info["known_state"] = SC.known_state(inst)
        print(SC.to_json(info))
        return 0
    if a.cmd == "neel-check" and inst["model"] == "Hubbard":        # no known state with a pass or fail on this lattice size
        ap.error("neel-check has no known state for Hubbard. fermi-sea gives the free electrons' exact energy")
    if a.cmd == "neel-check":
        r = SC.known_state(inst) if inst["model"] in I.BOSON_MODELS | I.MOLECULE_MODELS | {"tJ", "Impurity"} else SC.neel_check(inst)
        print(SC.to_json(r))
        return 0 if r["pass"] else 1
    if a.cmd == "fermi-sea":
        print(SC.to_json(SC.fermi_sea_reference(inst)))
        return 0

    orbitals_sha = None
    if getattr(a, "orbitals", None):
        from qrec_verify import chem
        if a.cmd == "ed-gate":
            ap.error("--orbitals is for the instance itself; ed-gate runs on a smaller system")
        try:
            inst = chem.attach_orbitals(inst, chem.load_orbitals(a.orbitals))
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        orbitals_sha = hashlib.sha256(pathlib.Path(a.orbitals).read_bytes()).hexdigest()

    if a.cmd == "score" and a.kernel and inst["model"] in I.MOLECULE_MODELS:
        from qrec_verify import chem_large
        nc = chem_large.factorised_connections(inst)
        if nc is not None and nc > chem_large.MAX_CHECK_CONN:
            ap.error(f"cannot check a submitted --kernel on {nc} connected configurations per sample "
                     f"(limit {chem_large.MAX_CHECK_CONN}). Omit --kernel for sampled excitations, "
                     "or supply a state in at most 128 orbitals with --orbitals.")

    # (v1.12) What the child that runs the state may read but never change: the score's directory, the instance file
    # and the configurations (the state's own files are added by load_state).
    ro = [str(pathlib.Path(a.instance_file).resolve().parent)]
    if getattr(a, "out", None):
        pathlib.Path(a.out).resolve().parent.mkdir(parents=True, exist_ok=True)
        ro.append(str(pathlib.Path(a.out).resolve().parent))
    if getattr(a, "configs", None):
        ro.append(str(pathlib.Path(a.configs).resolve().parent))

    def load(i):
        try:
            from qrec_verify import isolate
            isolate.SHARED_DERIVATIVES = not getattr(a, "plain", False)
            return EX.load_state(a.state, a.params, i, chunk=a.host_chunk, kernel=a.kernel, read_only=ro)
        except ValueError as exc:
            ap.error(str(exc))

    if a.cmd == "heg-crowding":
        from qrec_verify import heg_crowding
        if inst["model"] not in I.HEG_MODELS:
            ap.error("heg-crowding is only supported for HEG2D and HEG3D")
        st = load(inst)
        try:
            result = heg_crowding.check(inst, st.model, st.variables, seed=a.seed, moves=a.moves)
        except ValueError as exc:
            ap.error(str(exc))
        finally:
            st.close()
        result = dict(instance_id=inst["instance_id"], verifier=VERSION, state_spec=a.state,
                      checkpoint_sha256=R.file_digest(a.params) if a.params else None, **result)
        text = SC.to_json(result)
        if a.out:
            pathlib.Path(a.out).write_text(text + "\n")
        print(text)
        return 1 if result["verdict"] == heg_crowding.HIDDEN else 0
    if a.cmd == "compare-evaluators":
        from qrec_verify import compare
        st = load(inst)
        try:
            result = compare.replay(inst, st, a.configs, atol=a.atol, rtol=a.rtol,
                                    phase_offset=a.allow_global_phase, chunk=a.chunk_size or 16,
                                    heg_fd_screen=a.heg_fd_screen)
        except ValueError as exc:
            ap.error(str(exc))
        finally:
            st.close()
        result.update(verifier=VERSION, configs_sha256=R.file_digest(a.configs))
        text = SC.to_json(result)
        if a.out:
            pathlib.Path(a.out).write_text(text)
        print(text)
        return 0 if result["pass"] else 1

    if a.cmd == "logpsi-check":
        import numpy as np
        import jax.numpy as jnp
        st = load(inst)
        model, variables = st.model, st.variables
        z = np.load(a.configs)
        lp = np.asarray(model.apply(variables, jnp.asarray(z["x"])))
        ref = np.asarray(z["logpsi"])
        if lp.shape != ref.shape or lp.ndim != 1 or not len(lp):
            st.close()
            ap.error("logpsi must contain exactly one value per configuration")
        dre = float(np.max(np.abs(np.real(lp) - np.real(ref))))
        dph = float(np.max(np.abs(np.angle(np.exp(1j * (np.imag(lp) - np.imag(ref)))))))
        r = {"n": int(len(ref)), "max_abs_dlog_abs": dre, "max_abs_dphase": dph, "pass": bool(dre < 1e-6 and dph < 1e-6),
             "framework": st.kind, "isolation": st.info.get("isolation")}
        st.close()
        if a.out:
            pathlib.Path(a.out).write_text(SC.to_json(r))
        print(SC.to_json(r))
        return 0 if r["pass"] else 1

    if a.seed is None:
        ap.error("--seed is required")
    if a.cmd == "ed-gate":
        small_inst, system = SC.small_system(a.small)
        st = load(small_inst)
        card = None
        try:
            model, variables = st.model, st.variables
            e0 = SC.ground_state_energy(system)
            sdiv = I.per_site_divisor(small_inst)
            try:
                e = SC.exact_energy_fullsum(system, model, variables)
                sig, how = 0.0, "full sum over the sector"
            except SC.FullSumUnavailable:
                card = SC.evaluate(small_inst, model, variables, seed=a.seed, max_hours=a.max_hours, kernel=st.kernel,
                                   chunk_size=a.chunk_size, min_samples=16384, sigma_target=2e-4, system=system)
                e, sig, how = card["energy_total"], card["sigma_total"], f"Monte Carlo ({card['status']})"
        finally:
            st.close()
        valid = R.finite_number(e) and R.finite_number(sig) and sig >= 0 and R.finite_number(e0)
        qualified = valid and (card is None or (card.get("qualified") is True and card.get("status") in ("pass", "warn")))
        d = e - e0 if valid else None
        agrees = valid and -3 * sig - 1e-9 <= d <= max(3 * sig, a.rtol * abs(e0))
        ok = qualified and agrees
        r = {"small": a.small, "ed_total": e0, "state_total": e, "sigma_total": sig, "how": how,
             "delta_total": d, "delta_per_site": d / sdiv if valid else None, "rel": d / abs(e0) if valid and e0 else None,
             "rtol": a.rtol, "pass": bool(ok), "qualified": bool(qualified), "energy_agreement": bool(agrees), "framework": st.kind}
        if card is not None:
            r["measurement"] = card
        print(SC.to_json(r))
        if a.out:
            pathlib.Path(a.out).write_text(SC.to_json(r))
        return 0 if ok else 1

    # score
    if a.spin_burn is not None and (not SC.is_spin(inst) or a.spin_burn < 1):
        ap.error("--spin-burn requires a spin model and a positive number of sweeps")
    if a.spin_chains is not None and (not SC.is_spin(inst) or not a.second or a.spin_chains < 2):
        ap.error("--spin-chains requires --second on a spin model and at least two chains")
    if a.spin_guide is not None and inst["model"] not in ("Heisenberg", "J1J2"):
        ap.error("--spin-guide needs a constrained exchange model")
    if a.spin_hybrid and a.spin_guide is None:
        ap.error("--spin-hybrid requires --spin-guide")
    if a.spin_compact and not SC.is_spin(inst):
        ap.error("--spin-compact requires a spin model")
    if a.spin_host_dedup and (not SC.is_spin(inst) or EX.parse_spec(a.state)[0] != "c"):
        ap.error("--spin-host-dedup requires a C spin model")
    if a.spin_batch is not None and (a.spin_batch < 1 or not SC.is_spin(inst)
                                    or EX.parse_spec(a.state)[0] not in ("jax", "flax")):
        ap.error("--spin-batch requires a JAX or Flax spin model and a positive batch size")
    if a.heg_workers is not None:
        if inst["model"] not in I.HEG_MODELS or a.heg_workers < 1 or a.plain:
            ap.error("--heg-workers needs HEG2D or HEG3D and a positive count, without --plain")
    speedups = inst["model"] in I.HEG_MODELS and not a.plain
    if speedups and a.heg_workers != 1:
        import jax
        jax.config.update("jax_cpu_enable_async_dispatch", False)
        if a.heg_workers and jax.default_backend() != "cpu":
            ap.error("multiple HEG workers require the CPU backend")
    if a.heg_residuals and inst["model"] not in I.HEG_MODELS:
        ap.error("--heg-residuals is only supported for HEG2D and HEG3D")
    if a.no_heg_crowding and inst["model"] not in I.HEG_MODELS:
        ap.error("--no-heg-crowding is only for HEG2D and HEG3D")
    if a.heg_burnin_refresh and inst["model"] not in I.HEG_MODELS:
        ap.error("--heg-burnin-refresh is only supported for HEG2D and HEG3D")
    from qrec_verify import resume
    R.automatic(inst, a)
    own_report = not (a.plain or a.abort_report or a.early_abort or a.spin_starts or a.spin_warm_start or a.spin_trace)
    if own_report and a.out and SC.is_spin(inst):
        a.abort_report = a.out + ".diagnostics.json"
    own_state = a.early_abort or a.spin_starts or a.spin_warm_start
    keeps = resume.keeps(inst)
    a.checkpoint = bool(a.out and (not a.plain or resume.keeps_plain(inst)) and keeps and not own_state)
    if keeps and not a.checkpoint:
        print("[score] progress is not saved: " + ("--plain" if a.plain else "no --out" if not a.out else
              "spin screens cannot be continued"), flush=True)
    from qrec_verify import progress
    meta = R.provenance(inst, a)
    checkpoint = None
    def refuse(exc):
        print(f"[score] cannot continue: {exc}. Nothing was sampled or overwritten. Use the original command and "
              "machine, or a new output path for a new measurement.", file=sys.stderr, flush=True)
        return resume.CANNOT_CONTINUE

    if a.out and not a.checkpoint and resume.beside(a.out).exists():
        return refuse("this score has saved progress, use its original options")
    checkpoint_paths = set()
    if a.checkpoint:
        report_path = a.abort_report or (a.out + ".abort.json" if a.spin_trace else None)
        checkpoint = resume.Checkpoint(a.out, dict(
            meta, runtime=resume.runtime(), seed=a.seed, second=a.second, trace=a.spin_trace,
            report_path=str(pathlib.Path(report_path).resolve()) if report_path else None,
            # The residual probe needs data from every completed block, including those before a stop.
            **({"heg_residuals": a.heg_residuals} if inst["model"] in I.HEG_MODELS else {}),
            **{k: getattr(a, k) for k in ("chunk_size", "host_chunk", "min_samples", "sigma_target", "max_hours")}))
        files = [pathlib.Path(str(checkpoint.path) + suffix) for suffix in ("", ".tmp", ".lock")]
        checkpoint_paths = {p.resolve() for p in files}
        if any(p.is_symlink() for p in files):
            return refuse("progress paths cannot be symlinks")
        if a.progress and any(pathlib.Path(a.progress + ext).resolve() in checkpoint_paths for ext in ("", ".tmp")):
            return refuse("progress log overlaps saved sampler state")
        try:
            checkpoint.check()
        except resume.CannotContinue as exc:
            return refuse(exc)
    watch = None
    if a.early_abort or a.abort_report or a.spin_starts or a.spin_warm_start or a.spin_trace:
        from qrec_verify.spin_watch import SpinWatch
        if not SC.is_spin(inst):
            ap.error("spin diagnostics require a spin instance")
        report = a.abort_report or (a.out + ".abort.json" if a.out else "abort-report.json")
        watch = SpinWatch(report, meta, early=a.early_abort, starts=a.spin_starts, warm=a.spin_warm_start,
                          trace=a.spin_trace)
        watch.data.update(instance_id=inst["instance_id"], variant="second" if a.second else "first",
                          host_chunk=a.host_chunk, chunk_size=a.chunk_size)
        watch.report.parent.mkdir(parents=True, exist_ok=True)
        ro.append(str(watch.report.resolve().parent))
        reserved = {pathlib.Path(v).resolve() for v in (a.out, a.progress, a.spin_starts, a.spin_warm_start) if v}
        if a.progress:
            reserved.add(pathlib.Path(a.progress + ".tmp").resolve())
        for source in (a.spin_starts, a.spin_warm_start):
            if source:
                ro.append(str(pathlib.Path(source).resolve().parent))
        reserved.update(checkpoint_paths)
        if a.out:
            reserved.add(pathlib.Path(a.out + ".tmp").resolve())
        continuing = checkpoint is not None and checkpoint.path.exists()
        for path in (watch.report, watch.checkpoint, watch.trace):
            if path is None:
                continue
            existing = path.exists() and (not continuing or path == watch.checkpoint)
            if existing or path.is_symlink() or path.resolve() in reserved:
                ap.error(f"use new, distinct report, checkpoint and trace paths ({path})")
    progress.start(getattr(a, "progress", None))
    st = load(inst)
    model, variables = st.model, st.variables
    if EX.continuous(inst):
        ev, unit = ((CT.evaluate, "E/electron") if inst["model"] in I.HEG_MODELS else
                    (QD.evaluate, "E (total)") if inst["model"] == "QDot2D" else
                    (R.AT.evaluate, "E (total)") if I.in_space(inst) else
                    (R.SO.evaluate, "E/atom") if inst["model"] in I.SOLID_MODELS else (MOL.evaluate, "E/atom"))
        try:
            card = ev(inst, model, variables, seed=a.seed, max_hours=a.max_hours,
                      min_samples=a.min_samples, state_id=str(pathlib.Path(a.params or a.state)), second=a.second,
                      chunk=a.chunk_size or 64,    # (v1.14.2) --chunk-size bounds the local-energy batches here too
                      **({"heg_workers": a.heg_workers or "auto", "kernel": "auto"} if speedups else {}),
                      **({"spin_swaps": True} if speedups else {}),     # with or without a compiled kernel
                      **({"heg_residuals": True} if a.heg_residuals else {}),
                      **({"crowding": False} if a.no_heg_crowding else {}),
                      **({"refresh_burnin": True} if a.heg_burnin_refresh else {}),
                      **({"checkpoint": checkpoint} if checkpoint is not None else {}))
        except resume.CannotContinue as exc:
            st.close()
            return refuse(exc)
        card["seed"] = a.seed
        R.stamp(inst, card, meta)
        card["state_spec"] = a.state
        card["state_framework"] = st.kind
        card["isolation"] = st.info
        if checkpoint is not None:
            card["resumed_at"] = checkpoint.resumed_at
        st.close()
        out = SC.to_json(card)
        if a.out:
            tmp = pathlib.Path(a.out + ".tmp")          # whole or absent, also after a stop at this point
            tmp.write_text(out)
            tmp.replace(a.out)
        if checkpoint is not None:
            checkpoint.finish()
        if card.get("incomplete"):
            print(f"[score] {card['stop']} after {card['n_samples']} samples, no estimate", flush=True)
            return 3
        print(f"[score] {card['evidence']} {unit} {card['energy_per_site']:.8f} "
              f"+- {card['sigma_per_site']:.2g} Ha, "
              f"status {card['status']}, qualified {card['qualified']}")
        return 0 if card["qualified"] else 3
    kernel = st.kernel        # (v1.12) a submitted kernel is built in the child; (v1.10) det: the verifier's kernel
    try:
        card = SC.evaluate(inst, model, variables, seed=a.seed, max_hours=a.max_hours, kernel=kernel,
                           chunk_size=a.chunk_size, state_id=str(pathlib.Path(a.params or a.state)),
                           min_samples=a.min_samples, sigma_target=a.sigma_target, second=a.second,
                           spin_burn=a.spin_burn, spin_chains=a.spin_chains, spin_batch=a.spin_batch,
                           spin_watch=watch, spin_compact=a.spin_compact, spin_guide=a.spin_guide,
                           spin_hybrid=a.spin_hybrid, spin_host_dedup=a.spin_host_dedup, checkpoint=checkpoint,
                           forecast=not a.plain, fallback=not a.plain, fast=not a.plain,
                           spin_sweeps=1 if a.plain and a.second and SC.is_spin(inst) else None)
    except resume.CannotContinue as exc:
        return refuse(exc)
    finally:
        st.close()
    card["seed"] = a.seed
    R.stamp(inst, card, meta)
    card["state_spec"] = a.state
    card["state_framework"] = st.kind
    card["isolation"] = st.info
    if checkpoint is not None:
        card["resumed_at"] = checkpoint.resumed_at
    if orbitals_sha is not None:
        card["orbitals"] = {"file": a.orbitals, "sha256": orbitals_sha, "n": chem.n_orbitals(inst)}
    if st.host is not None:
        card["host_calls"] = {"calls": st.host.n_calls, "configurations": st.host.n_configs}
    out = SC.to_json(card)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tmp = pathlib.Path(a.out + ".tmp")              # whole or absent, also after a stop at this point
        tmp.write_text(out)
        tmp.replace(a.out)
    if checkpoint is not None:
        checkpoint.finish()
    if card.get("incomplete"):
        print(f"[score] {card['stop']} after {card['n_samples']} samples, no estimate", flush=True)
        return 3
    print(f"[score] {card['evidence']} E/site {card['energy_per_site']:.8f} +- {card['sigma_per_site']:.2g}, status {card['status']}, "
          f"qualified {card['qualified']}, {card['n_samples']} samples, {card['wall_s'] / 3600:.2f} h", flush=True)
    return 0 if card["qualified"] else 3


if __name__ == "__main__":
    sys.exit(main())
