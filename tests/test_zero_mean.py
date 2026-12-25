"""The zero_mean gate: exact on a full basis, quiet on right samples, loud on samples of a wrong law.

    python -m pytest tests/test_zero_mean.py
"""

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import netket as nk  # noqa: E402

from qrec_verify import hamiltonians as Hm, instance as I, score as SC, stats as S  # noqa: E402


def _state(name, scale=3.0):
    inst = I.load(name)
    system = Hm.build(inst)
    model = nk.models.RBM(alpha=1, param_dtype=complex)
    x = system.hilbert.all_states()
    v = jax.tree_util.tree_map(lambda a: a * scale, model.init(jax.random.key(3), x[:1]))
    kernel = SC.own_local_energy_fn(system, model)
    e = kernel(v, x)
    c = kernel.zero_mean.pop()
    la = np.real(np.asarray(model.apply(v, x)))
    return x, e, c, la


def _gate(e, c, p, seed, n=(64, 512)):
    pick = np.random.default_rng(seed).choice(len(e), size=n, p=p / p.sum())
    d = S.diagnose(np.real(e[pick]), zero_mean=c[pick])
    return next(g for g in d.gates if g.name == "zero_mean"), d


def test_mean_is_zero_on_the_full_basis():
    for name in ("J1J2/square_16_P_0.5",):
        _, _, c, la = _state(name)
        w = np.exp(2 * (la - la.max()))
        w /= w.sum()
        assert abs(w @ c) < 1e-10 * max(1.0, np.sqrt(w @ c ** 2))


def test_right_law_passes_and_wrong_laws_warn():
    _, e, c, la = _state("J1J2/square_16_P_0.5")
    la = la - la.max()
    z = [_gate(e, c, np.exp(2 * la), s)[1].values["zero_mean_z"] for s in range(40)]
    assert max(np.abs(z)) < 4 and 0.6 < np.std(z) < 1.4
    assert _gate(e, c, np.exp(1.5 * la), 1)[0].status == "warn"          # |psi|^1.5 instead of |psi|^2
    assert _gate(e, c, np.ones(len(la)), 1)[0].status == "warn"          # chains that never left the random start
