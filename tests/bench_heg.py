"""Time the HEG checks against either checkout in a fresh process.

Run from a directory with both checkouts available, using the same environment
and CPU affinity. Examples in RESEARCH.md. No network or parameter downloads.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter(), time.process_time()
    result = fn(*args, **kwargs)
    print(f"{fn.__name__} wall {time.perf_counter() - t0[0]:.3f} s, CPU {time.process_time() - t0[1]:.3f} s",
          flush=True)
    return result


def memory(ct):
    cell = ct.make_cell(3, "sc", 108, 108, 40)
    x = np.random.default_rng(137).random((128, 32, 216, 3)) @ cell.A
    h = hashlib.sha256()

    def lp(z):
        h.update(np.ascontiguousarray(z).view(np.uint8))
        return -1e-5 * np.sum(z ** 2, 1)

    gate = timed(ct.compression_gate, lp, x.reshape(128, 32, -1), 216, 3, cell=cell, seed=17)
    print(h.hexdigest(), gate)


def check_export(ct, mol, ex, args):
    root = args.entry.resolve()
    if hashlib.sha256((root / "params.npz").read_bytes()).hexdigest() != (
            "c66b5f4bf509cf570346433c9820421f4e29cfb898f08f67ae1f9022968e3a94"):
        raise ValueError("Expected the pinned PR 39 checkpoint")
    inst = dict(instance_id="HEG2D/square_21_P_21_0_40", model="HEG2D", lattice="square", n_sites=21,
                boundary="P", params=dict(N_up=21, N_dn=0, rs=40, twist="Gamma"), rows=[])
    cell = ct.cell_from_instance(inst)
    ew = ct.Ewald.build(cell.A)
    x = (np.random.default_rng(913).uniform(size=(64, cell.n, 2)) @ cell.A).reshape(64, -1)
    import jax
    st = ex.load_state(f"jax:{root / 'state.py'}:build", str(root / "params.npz"), inst)
    try:
        def parts(method):
            return ct.local_energy_parts_fn(st.model, st.variables, cell, ew, method)

        for method in ("revrev", "fdpsi"):
            fn = jax.jit(parts(method))
            print(method, flush=True)
            timed(lambda: jax.block_until_ready(fn(x[:4])))

            def run():
                batches = [tuple(np.asarray(v) for v in fn(x[i:i + 4])) for i in range(0, len(x), 4)]
                return [np.concatenate(v) for v in zip(*batches)]

            for _ in range(3):
                values = timed(run)
            print([fingerprint(v) for v in values])
            if method == "revrev":
                options = {}
                if "primary" in inspect.signature(mol.kinetic_paths).parameters:
                    options = {"primary": fn, "recorded": values[1]}
                print(timed(mol.kinetic_paths, parts, x, ("revrev", "fdpsi"), chunk=4, sigma=1e-5, **options))
    finally:
        st.close()


def score(ct, mol, args):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        st = None
        if args.case == "export":
            import test_second
            inst, st = test_second._heg_jax_state(Path(tmp))
            model, variables = st.model, st.variables
        else:
            inst = dict(instance_id="HEG2D/square_10_P_5_5_10", model="HEG2D", lattice="square", n_sites=10,
                        boundary="P", params=dict(N_up=5, N_dn=5, rs=10, twist="Gamma"), rows=[])
            model, variables = ct.slater_model(ct.cell_from_instance(inst)), {}

        orig = ct.collect
        paths = mol.kinetic_paths

        def collect(*a, **kw):
            ser = timed(orig, *a, **kw)
            for key, array in ser.items():
                if isinstance(array, np.ndarray):
                    print(key, array.shape, array.dtype, fingerprint(array))
            return ser

        ct.collect = collect
        mol.kinetic_paths = lambda *a, **kw: timed(paths, *a, **kw)
        try:
            full = args.full
            card = timed(ct.evaluate, inst, model, variables, seed=6 if args.second else 5, second=args.second,
                         n_chains=128 if full else 64, min_samples=65536 if full else 4096,
                         n_burn=2000 if full else 300, block=32, chunk=64 if full else 32)
            from qrec_verify import measure
            print(measure.to_json(card))
        finally:
            ct.collect, mol.kinetic_paths = orig, paths
            if st:
                st.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("case", choices=("memory", "slater", "export", "checkpoint"))
    parser.add_argument("--entry", type=Path, help="local PR 39 directory for the checkpoint case")
    parser.add_argument("--second", action="store_true")
    parser.add_argument("--full", action="store_true")
    opt = parser.parse_args()
    sys.path[:0] = [str(opt.checkout.resolve()), str(opt.checkout.resolve() / "tests")]
    from qrec_verify import continuum
    if opt.case == "memory":
        memory(continuum)
    else:
        import jax
        jax.config.update("jax_enable_x64", True)
        from qrec_verify import external, molecule
        if opt.case == "checkpoint":
            if not opt.entry:
                parser.error("checkpoint requires --entry")
            check_export(continuum, molecule, external, opt)
        else:
            score(continuum, molecule, opt)
    print("peak RSS (KiB on Linux)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
