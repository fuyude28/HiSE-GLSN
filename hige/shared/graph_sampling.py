"""Validate corrected HiSN thresholds on inner GLSN splits with paired DiSE runs."""

from __future__ import annotations

import hige.models.dise_link as LP

import numpy as np

def graph_for_learning(path):
    with np.load(path) as data:
        src, dst, weight = (data[k] for k in ('source', 'target', 'weight'))
        base, mass, n1 = data['base'], data['occupancy'], int(data['n1'])
    flow = mass[src] * weight
    has_flow = flow > 0
    families = {}
    for index in np.flatnonzero(mass > 0):
        families.setdefault(int(base[index]), []).append(index)
    families = {b: (np.array(ids), mass[ids] / mass[ids].sum()) for b, ids in families.items()}
    graph = dict(src=src[has_flow], dst=dst[has_flow], weight=flow[has_flow], base=base,
                 n_nodes=len(base), n1=n1, n2fam=families,
                 out_csr=LP._build_csr(len(base), src, dst, weight),
                 in_csr=LP._build_csr(len(base), dst[has_flow], src[has_flow], flow[has_flow]))
    return graph, mass
