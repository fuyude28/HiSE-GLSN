"""DiSE-bag link prediction for HON and concise second-order graphs.

The public DiSE repository contains only node-classification code. This module
implements the link-prediction protocol described in Appendix B of Krieg et
al. (2023): hold out 10% of positive first-order node pairs, sample the same
number of negative pairs, remove every directed edge between the two held-out
families, repeat five times, and report AUPRC.

For a positive pair, each learner samples one relative pair in proportion to
the edge weights between the endpoint families (paper Eq. 4). Negative pairs
have no connecting edge, so their endpoint relatives are sampled independently
from the out-degree family distributions (paper Eq. 3). A symmetric edge head
uses the product and absolute difference of the two GraphSAGE embeddings.
"""

import numpy as np

import hige.models.dise_encoder as D

def _build_csr(n_nodes, key, other, weights):
    order = np.argsort(key, kind='stable')
    keys = key[order]
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.add.at(indptr, keys + 1, 1)
    indptr = np.cumsum(indptr)
    idx = other[order].astype(np.int64)
    ws = weights[order].astype(np.float64)
    cw = ws.cumsum()
    nonempty = indptr[1:] > indptr[:-1]
    offsets = np.zeros(n_nodes)
    starts = indptr[:-1][nonempty]
    offsets[nonempty] = cw[starts] - ws[starts]
    cw -= np.repeat(offsets, np.diff(indptr))
    totals = np.zeros(n_nodes)
    totals[nonempty] = cw[indptr[1:][nonempty] - 1]
    return indptr, idx, cw, totals

def _sample_endpoint(base, graph, rng):
    if base in graph['n2fam']:
        ids, probs = graph['n2fam'][base]
        return int(rng.choice(ids, p=probs))
    return int(base)

def sample_relative_pairs(pairs, labels, graph, pair_dist, rng):
    sampled = np.empty_like(pairs)
    for i, ((a, b), label) in enumerate(zip(pairs, labels)):
        dist = pair_dist.get((int(a), int(b))) if label else None
        if dist is not None:
            rels, probs = dist
            sampled[i] = rels[rng.choice(len(rels), p=probs)]
        else:
            sampled[i] = (_sample_endpoint(int(a), graph, rng),
                          _sample_endpoint(int(b), graph, rng))
    return sampled

def build_edge_model(n1, dropout):
    import torch
    import torch.nn as nn

    class EdgeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = D.build_model(n1, 1, dropout)
            self.edge_head = nn.Linear(256, 1)

        def forward(self, prepared, pair_count, n_l1, train):
            base_idx, valid = prepared
            h = self.encoder(base_idx, valid, pair_count * 2, n_l1, train,
                             return_embedding=True)
            hu, hv = h[:pair_count], h[pair_count:]
            z = torch.cat([hu * hv, torch.abs(hu - hv)], dim=-1)
            return self.edge_head(z).squeeze(-1)

    return EdgeModel()

def _prepare_pair_batch(relative_pairs, graph, rng, n_l1):
    import torch
    seeds = np.concatenate([relative_pairs[:, 0], relative_pairs[:, 1]])
    base_idx, valid = D._prepare(seeds, graph, rng, n_l1)
    return (torch.from_numpy(base_idx), torch.from_numpy(valid))
