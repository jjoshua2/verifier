"""Compare a blocked determinant specialization to the original, on the same states."""
from tempfile import TemporaryDirectory
import json
import time
import sys
import numpy as np

from bench import ROOT, HERE, STEP, H, N, build, peak


def transform(src):
    offset = src.index("static double lu(")
    end = src.index("static double ldet", offset)
    before = src[offset:end]
    panel = before[:before.index(" int m=n-k2;")] + """
    int q = k2;
    for (; q+8<=n; q+=8) trailing<8>(A,ld,k,q,pv);
    for (; q<n; ++q) trailing<1>(A,ld,k,q,pv);
  }
  return lg+std::log(pr);
}
"""
    extra = (HERE/"panel.hpp").read_text()
    kernel = before.replace("double lu(", "double old_lu(") + extra + """
static int optimized = 0;
extern "C" void select_mode(int m){ optimized=m; }
""" + panel.replace("double lu(", "double new_lu(") + """
static double lu(double *a, int n, int ld) {
    return optimized ? new_lu(a,n,ld) : old_lu(a,n,ld);
}
"""
    return src[:offset]+kernel+src[end:]


def run(tmp):
    gas, lib, p, d = build(tmp, kap=5.25, transform=transform)
    x = np.load(ROOT/"cmp/184b_80.npz")["x"]
    z = np.tile(x[:16], (2, 1))

    def measure(mode):
        lib.select_mode(mode)
        y = z.copy()
        s = np.zeros((len(y), 9))
        u = np.zeros((len(x), 4))
        v = np.empty((len(x), N*6))
        t0 = time.perf_counter()
        c0 = time.process_time()
        lib.replay(len(y), p(y), N, d(STEP), 1, p(s))
        t1 = time.perf_counter()
        c1 = time.process_time()
        lib.stencil(len(x), p(x), d(H), 1, p(u), p(v))
        t2 = time.perf_counter()
        c2 = time.process_time()
        stats = [mode, t1-t0, t2-t1, c1-c0, c2-c1]
        print(stats, file=sys.stderr, flush=True)
        for arr in (s,u,v):
            peak(arr)
        return y, s, u, v, stats

    stats = []
    for i, mode in enumerate((0, 1, 1, 0, 0, 1)):
        y, s, u, v, costs = measure(mode)
        if i == 0:
            base = y, s, u, v
        np.testing.assert_array_equal(base[0], y)
        np.testing.assert_array_equal(base[1][:, :2], s[:, :2])
        np.testing.assert_array_equal(base[2][:, 1:3], u[:, 1:3])
        np.testing.assert_array_equal(np.sign(1+base[3]), np.sign(1+v))
        stats.append(costs)
    return dict(times=stats, max_T_change=peak(u[:, 3]-base[2][:, 3]),
                max_ratio_change=peak(v-base[3]), max_lp_change=peak(u[:, 0]-base[2][:, 0]))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(tmp), indent=2, allow_nan=False))
