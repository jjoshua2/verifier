"""SOC diagnostics on the original TB-DMFT-SOC_9 checkpoint. See README for pins."""
import json
import sys
from pathlib import Path
import numpy as np
from qrec_verify import impurity as IM, instance as I, mps as M, mps_blocks as B

SHA = '65d8558ad0e61b5812266c7a5fa881b4ab20f62655a30610ec7586fb16553460'


def residual(p, phase):
    """Half of H - G H* G, G=D^2. Kanamori terms cancel exactly."""
    signs = (phase ** 2).real
    n = p['M']
    diff = dict(p, U=0., Up=0., J=0., hloc={}, bath={})
    for b in p['blocks']:
        h = p['hloc'][b]
        diff['hloc'][b] = (h - h.conj()*signs[:n,None]*signs[None,:n])/2
        diff['bath'][b] = [
            [(0., (v - v.conj()*signs[:n]*signs[n + a*p['Nb'] + l])/2)
             for l, (_, v) in enumerate(row)] for a, row in enumerate(p['bath'][b])]
    return diff


def probe(filename):
    inst = I.load('Impurity/TB-DMFT-SOC_9')
    p = IM.read(IM.file_for(inst))
    m = M.load(str(filename), inst)
    if m.sha256 != SHA:
        raise ValueError('expected the #84 checkpoint')
    n = m.n_sites
    phase = np.array([1,1j,1]+[1]*p['Nb']+[1j]*p['Nb']+[1]*p['Nb'])
    diff = residual(p, phase)
    ts = IM.one_body(p)
    for b, r in IM.one_body(diff).items():
        t = phase.conj()[:,None]*ts[b]*phase[None,:]
        np.testing.assert_allclose(phase.conj()[:,None]*r*phase[None,:], 1j*t.imag, atol=1e-16)
    # Probe parity using a two-channel MPO carrying I and the parity string.
    W = []
    for k in range(n):
        w = np.zeros((2,2,4,4))
        w[0,0] = np.eye(4)
        w[int(k>0),1] = np.diag([1,-1,1,-1])
        W.append(w if k else w[:1])
    parity = B.Plan(m.tensor, n, W, m.basis)
    result = {'sha256': m.sha256, 'N_ud1_parity':B.contract(parity)['value']}
    # In the real gauge the normalized overlap with the complex conjugate is
    # |sum_x psi(x)^2 prod_j D_j^(-2 n_j)|. Sum using the full, unrounded tensors.
    env = {next(iter(parity.sectors[0])): np.ones((1,1))}
    for k, cut in enumerate(parity.blocks):
        new = {}
        for (q,s), a in cut.items():
            if q in env:
                t = parity.add(q, parity.local[s])
                sign = phase[m.order[k]].real**2 - phase[m.order[k]].imag**2
                new[t] = new.get(t,0) + sign**(s.bit_count()) * (a.T @ (env[q] @ a))
        env = new
    norm = np.exp(B.contract(parity)['log_norm'])
    result['real_gauge_overlap'] = float(abs(next(iter(env.values()))[0,0])/norm)
    del parity
    q = M.charge_mpo(m.basis,n,{'n_up':18})
    result['N_ud1_centered_second_moment'] = B.contract(B.Plan(m.tensor, n, q.W, m.basis))['value']
    op = M.build_impurity_mpo(inst,m.order,diff)
    result['residual_max'] = max(float(abs(r).max()) for r in IM.one_body(diff).values())
    result['E_minus_real_average'] = B.contract(B.Plan(m.tensor,n,op.W,m.basis))['value']
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    probe(Path(sys.argv[1]))
