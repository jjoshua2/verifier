"""Finite TeNPy star MPO. Share each Jordan-Wigner channel at its impurity end."""


def grouped_mpo(model, order, n_imp):
    """Only for the two-site and on-site terms of the impurity test driver.

    Use the same TeNPy operators and strengths as the usual graph builder. Sharing
    the right endpoint also requires moving the scalar onto the left endpoint.
    """
    from tenpy.networks.mpo import MPOGraph
    from tenpy.networks.terms import MultiCouplingTerms

    ct = model.all_coupling_terms()
    if isinstance(ct, MultiCouplingTerms) or model.explicit_plus_hc:
        raise ValueError("need explicit two-site terms")
    ot = model.all_onsite_terms()
    ot.remove_zeros(1.e-15)
    ct.remove_zeros(1.e-15)
    lat = model.lat
    graph = MPOGraph(lat.mps_sites(), bc='finite', unit_cell_width=lat.mps_unit_cell_width)
    ot.add_to_graph(graph)
    model.exp_decaying_terms.add_to_graph(graph)
    for i, starts in ct.coupling_terms.items():
        for (left, string), ends in starts.items():
            for j, terms in ends.items():
                if not 0 <= i < j < len(order):
                    raise ValueError("expected a finite open chain")
                for right, coef in terms.items():
                    if order[i] >= n_imp:
                        if order[j] >= n_imp or string != 'JW':
                            raise ValueError("outside the star geometry")
                        label = ('right', j, right, string)
                        graph.add(i, 'IdL', label, left, coef)
                        graph.add(j, label, 'IdR', right, 1., skip_existing=True)
                    else:
                        label = ('left', i, left, string)
                        graph.add(i, 'IdL', label, left, 1., skip_existing=True)
                        graph.add(j, label, 'IdR', right, coef)
                    graph.add_string_left_to_right(i, j, label, string)
    graph.add_missing_IdL_IdR()
    graph.max_range = ct.max_range()
    return graph.build_MPO()
