"""Compare cached panel builds to the original pivot search and full rebuild at every proposal."""
import json
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from bench import ROOT, STEP, MOVES, H, N, build, peak
from panels import transform


def original_reference(src):
    assert src.count("value(r, ref)") == 2
    return """
static double reference_value(double *r, F &f) {
    original = true;
    double lp = value(r, f);
    original = false;
    return lp;
}
""" + src.replace("value(r, ref)", "reference_value(r, ref)")


def variants(src):
    src = transform(src)
    start = src.index("static double new_lu(")
    stop = src.index("static double lu(", start)
    fast = src[start:stop].replace("new_lu(", "search_lu(")
    # Same partial pivot, same first match even with ties. Stay within the column.
    old = "while(p<n-1&&std::fabs(c[p])!=m2)p++;"
    assert fast.count(old) == 1
    fast = fast.replace(old, """
        const __m512d target = _mm512_set1_pd(m2);
        for (; p+8<=n; p+=8) {
            unsigned mask = _mm512_cmp_pd_mask(_mm512_abs_pd(_mm512_loadu_pd(c+p)),target,_CMP_EQ_OQ);
            if (mask) {p += __builtin_ctz(mask); break;}
        }
        while (p<n-1 && std::fabs(c[p])!=m2) ++p;
    """)
    src = src[:stop] + fast + "static thread_local bool original;\n" + src[stop:]
    return src.replace("return optimized ?", """
    if (original) return old_lu(a,n,ld);
    if (optimized == 2) return search_lu(a,n,ld);
    return optimized ?""")


def main(tmp):
    gas, lib, p, d = build(tmp, kap=5.25, transform=variants, replay_transform=original_reference)
    z = np.load(ROOT/"cmp/184b_80.npz")
    x = z["x"]
    start = np.tile(x[:16], (8, 1))
    stress = x[:2].copy()
    for i, e in enumerate((0, 161)):
        stress[i, 3*e:3*e+3] = stress[i, 3*e+3:3*e+6]+np.array([H*.2, 0, 0])
    pos = np.vstack([x, stress])
    report = dict(steps=MOVES, chains=len(start), checks=[], timings=[])

    def run(mode, replay, count):
        lib.select_mode(mode)
        y = start.copy()
        s = np.zeros((len(y), 9))
        wall, cpu = time.perf_counter(), time.process_time()
        lib.replay(len(y), p(y), count, d(STEP), replay, p(s))
        cost = [mode, (time.perf_counter()-wall)/count, (time.process_time()-cpu)/count]
        peak(s)
        return y, s, cost

    def stencil(mode):
        lib.select_mode(mode)
        u = np.zeros((len(pos), 4))
        v = np.empty((len(pos), N*6))
        lib.stencil(len(pos), p(pos), d(H), int(mode != 0), p(u), p(v))
        peak(u)
        peak(v)
        return u, v

    baseline, counts, _ = run(0, 0, MOVES)
    us, vs = stencil(0)
    for variant in (1, 2):
        y, s, _ = run(variant, 2, MOVES)
        np.testing.assert_array_equal(y, baseline)
        np.testing.assert_array_equal(s[:, 0], counts[:, 0])
        np.testing.assert_array_equal(s[:, [2, 3, 6]], 0)
        u, v = stencil(variant)
        np.testing.assert_array_equal(u[:, 1:3], us[:, 1:3])
        np.testing.assert_array_equal(np.sign(1+v), np.sign(1+vs))
        np.testing.assert_array_equal(u[:20, 1], np.sign(np.cos(z["logpsi"].imag)))
        assert min(u[-2:, 2]) > 0
        errors = abs(u[:20, 3]-z["kinetic"])
        item = dict(mode=variant, accepted=s[:, 0].sum(), refresh=s[:, 1].sum(), down=s[:, 7].sum(),
                    max_log_proposed=s[:, 4].max(), max_log_current=s[:, 5].max(),
                    sign_errors=s[:, 2].sum(), decision_errors=s[:, 3].sum(), nonfinite=s[:, 6].sum(),
                    ordinary_max=errors[:16].max(), crowded_max=errors[16:].max(),
                    near_contact_flips=u[-2:, 2].tolist(), max_ratio_delta=peak(v[:20]-vs[:20]))
        print(item, file=sys.stderr, flush=True)
        report["checks"].append(item)
    for mode in (1, 2, 2, 1, 1, 2):
        _, _, costs = run(mode, 1, N)
        report["timings"].append(costs)
    return report


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(main(tmp), allow_nan=False, indent=2))
