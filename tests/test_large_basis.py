

def test_a_determinant_in_batches(monkeypatch):
    """The kernel takes as many configurations at once as fit in KERNEL_GB, down to one. Its energies do not depend on it."""
    from qrec_verify import chem_large as CL
    rng, n, k = np.random.default_rng(0), 7, 11
    ints = dict(n_orb=n, h=rng.normal(size=(n, n)), Lp=rng.normal(size=(k, n * (n + 1) // 2)), e_nuc=0.3)
    x = np.array([np.concatenate([rng.permutation(n) < 2, rng.permutation(n) < 3]) for _ in range(23)], np.int8)
    dn, up = rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
    once = np.asarray(CL.det_local_energy_fn(ints, dn, up, 2, 3)(x))
    for gb in (0.0, 5 * 24 * k * 5 * n / 1e9):                                      # one configuration, and five
        monkeypatch.setattr(CL, "KERNEL_GB", gb)
        np.testing.assert_allclose(CL.det_local_energy_fn(ints, dn, up, 2, 3)(x), once, rtol=1e-9)
