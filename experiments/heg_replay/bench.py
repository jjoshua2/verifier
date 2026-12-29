"""Run with path to the pinned claude-q15 folder. No verifier or score monkeypatches."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
H = 80*(4*np.pi/3)**(1/3)*1e-4
STEP = 20.29101277418352
MOVES = 256
N = 184


def checked(name, sha):
    p = ROOT/name
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"wrong revision of {name}")
    return p


def build(tmp, kap=4.05, transform=None, replay_transform=None):
    checked("heg.py", "9191307491c1a12d6243dc5595bc194ac8e37bd260ca1bc9064255b2e6af88dd")
    checked("export.py", "4d703c1f8d2aff6aebeb3e52b2c5e63b9e344c52a086eae2276d78072f5cf751")
    checked("picks.json", "1f4537d67864aebfca435ed26de2f6491b7aad833937e62b67775c6bdd0e3aeb")
    checked("pkg/state.py", "f57904a45547d6970ca49a37ef92b1808339f8e48b7555dfa1fad9712f490e6d")
    src = checked("sjb.cpp", "fb0027f2b901ea81c1345c190296cc10af07db39730d8228a50fa11936a5d575").read_text()
    src = src.replace("static double lu(", "static thread_local int parity;\nstatic double lu(")
    src = src.replace("ldet(F&f){", "ldet(F&f){parity=1;")
    src = src.replace("pv[j-k]=p;", "if((p!=j)!=(c[j]<0))parity=-parity;pv[j-k]=p;")
    if transform is not None:
        src = transform(src)
    path = Path(tmp)/"probe.cpp"
    replay = (HERE/"replay.cpp").read_text()
    if replay_transform is not None:
        replay = replay_transform(replay)
    path.write_text(src + "\n" + replay)
    blas = next(Path(np.__file__).resolve().parent.with_name("numpy.libs").glob("libscipy_openblas64_*"))
    lib = Path(tmp)/"libprobe.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-ffast-math", *([] if os.getenv("ARCHIVE_MATH") else ["-fno-finite-math-only"]),
                    "-mprefer-vector-width=512", "-fopenmp", "-shared", "-fPIC", str(path), "-o", str(lib),
                    str(blas), "-Wl,-rpath,"+str(blas.parent), "-lmvec", "-lm"], check=True)
    os.environ["SJB"] = str(lib)
    sys.path.insert(0, str(ROOT))
    import export
    from heg import lib, P, D
    from heg import Gas
    gas = Gas((161, 23), 80., lat="fcc", kapL=kap, pick=tuple(export.PICK.get(str(m)) for m in (161, 23)))
    z = np.load(checked("params/h184b_80.npz", "82da68306e82d41947f9e4f2f4afe8d5243ae432ff274d1d288a489d21361dd4"))
    for k, spin in zip(gas.ks, ("m_up", "m_dn")):
        np.testing.assert_array_equal(np.round(k@gas.A.T/2/np.pi), z[spin])
    lib.setcap(D(float(z["cap"])))
    args = [np.r_[z["u_same"], z["u_opp"]], np.r_[z["eta_same"], z["eta_opp"]], z["pc"], z["ps"], z["T"]]
    lib.setpar(*(P(a) for a in args))
    return gas, lib, P, D


def timed(fun, modes):
    elapsed = {k: [] for k in modes}
    outputs = {}
    for k in modes:
        fun(k)
    for order in (modes, modes[::-1], modes):
        for k in order:
            start = time.perf_counter()
            outputs[k] = fun(k)
            elapsed[k].append(time.perf_counter()-start)
    print(elapsed, file=sys.stderr)
    return outputs, elapsed


def peak(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite data")
    return float(np.abs(x).max())


def run(tmp):
    gas, lib, P, D = build(tmp)
    z = np.load(checked("cmp/184b_80.npz", "d2a8a45edf1b2cb469c4c31591871f6dfd2c3a69c15585f83d6b87948e23652c"))
    x = z["x"]
    y = np.tile(x[:16], (8, 1))

    def replay(mode):
        r, s = y.copy(), np.zeros((len(y), 9))
        lib.replay(len(y), P(r), MOVES, D(STEP), mode, P(s))
        peak(s)
        return r, s

    def fd(mode, r=x):
        s, ratios = np.zeros((len(r), 4)), np.empty((len(r), N*6))
        lib.stencil(len(r), P(r), D(H), mode, P(s), P(ratios))
        peak(s)
        peak(ratios)
        return s, ratios

    a, t = timed(lambda _: gas.measure(x), [0])
    analytic = a[0]["Kl"]*N/1e6
    report = dict(archive_math=bool(os.getenv("ARCHIVE_MATH")), rows=len(x), analytic_seconds=t[0], analytic_error=peak(analytic-z["kinetic"]),
                  grad_norm_kinetic_range=[float(f(a[0]["Kg"])*N/1e6) for f in (min, max)])
    print(report, file=sys.stderr)
    np.testing.assert_allclose(analytic, z["kinetic"], rtol=1e-7, atol=1e-7)
    r, s = replay(2)
    report["replay"] = dict(steps=MOVES, chains=len(y), accepted=s[:, 0].sum(), refresh=s[:, 1].sum(),
                            sign_errors=s[:, 2].sum(), decision_errors=s[:, 3].sum(),
                            max_proposal_error=s[:, 4].max(), max_current_error=s[:, 5].max(),
                            nonfinite=s[:, 6].sum(), down_moves=s[:, 7].sum())
    print(report["replay"], file=sys.stderr)
    paths, times = timed(replay, [0, 1])
    for pos, stats in paths.values():
        np.testing.assert_array_equal(r, pos)
        np.testing.assert_array_equal(s[:, 0], stats[:, 0])
        np.testing.assert_allclose(stats[:, 8], s[:, 8], atol=1e-9, rtol=0)
    report["replay"].update(seconds=times, speedup=median(times[0])/median(times[1]))
    # Artificial same-spin near contact, on both sides of a zero. Never include in ordinary timings.
    stress = x[:2].copy()
    for i, e in enumerate((0, 161)):
        stress[i, 3*e:3*e+3] = stress[i, 3*e+3:3*e+6] + np.array([H*0.2, 0., 0.])
    st = [fd(k, stress) for k in range(3)]
    out, secs = timed(fd, [0, 1, 2])
    report["fd"] = {}
    for k, (u, v) in out.items():
        sign = np.sign(np.cos(z["logpsi"].imag))
        np.testing.assert_array_equal(sign*u[:, 1], np.full(len(x), sign[0]*u[0, 1]))
        np.testing.assert_array_equal(np.sign(1+v), np.sign(1+out[0][1]))
        np.testing.assert_array_equal(np.sign(1+st[k][1]), np.sign(1+st[0][1]))
        err = u[:, 3]-z["kinetic"]
        report["fd"][k] = dict(seconds=secs[k], speedup=median(secs[0])/median(secs[k]),
                               max_log_error=peak(u[:, 0]-z["logpsi"].real),
                               max_ratio_error=peak(v-out[0][1]), max_T_error=peak(err),
                               T_error=err.tolist(), mean_T_error=float(err.mean()), rms_T_error=float(np.mean(err**2)**0.5),
                               stress_flips=st[k][0][:, 2].tolist(),
                               stress_max_ratio_error=peak(st[k][1]-st[0][1]),
                               stress_T=st[k][0][:, 3].tolist())
    print(json.dumps(report, indent=2, allow_nan=False))
    if np.any(s[:, [2, 3, 6]]) or not np.all(st[0][0][:, 2] > 0):
        raise ValueError("replay or sign check failed")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(tmp)
