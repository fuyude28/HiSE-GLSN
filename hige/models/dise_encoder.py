"""
PyTorch reimplementation of DiSE-bag (Krieg et al. 2023, pool=2) node classification.

Faithfully replicates the original TensorFlow 2.4 + StellarGraph pipeline:
  - utils.load_graph / load_labels / sample_relatives semantics
  - StellarGraph DirectedGraphSAGE: 2 layers, MeanAggregator, in/out neighbour
    groups aggregated separately, concat [self(44), in(42), out(42)] -> 128,
    bias=True, dropout=0.4, L2 normalize, Dense+softmax head,
    activations [relu, linear] (StellarGraph default), glorot_uniform init.
  - Directed weighted neighbour sampling, in/out samples = [128, 1]
    (level-1: 128 in + 128 out w/ replacement, weighted by edge weight;
     level-2: 1 in + 1 out per level-1 node).
  - DiSE-bag: `learners` independent models, learner i trains on relative
    bootstrap D(i) (relatives sampled per base node by out-degree-normalised
    family probabilities, labels from base node), Adam lr=0.01, 25 epochs,
    batch=16, ensemble = mean of softmax probabilities.
  - StratifiedKFold(5, shuffle=True, random_state=seed) on first-order nodes.

Known, unavoidable deviations from the original (see README):
  * RNG streams cannot match TF/StellarGraph; all randomness is reseeded from
    --seed (original had *unseeded* TF init/dropout and a hardcoded
    SparseSampler rng seed=7). Ours is MORE reproducible, not identical.
  * Original default seed is 7; we use 42 as requested.
  * Original never calls tf.random.set_seed (dropout/init uncontrolled).

Usage (one invocation = one (dataset, graph, fold); results appended to CSV,
completed rows are skipped on re-run):
  python dise_pyg.py --dataset air --graph hon --fold 0
  python dise_pyg.py --dataset air --graph hon --fold 0 --smoke   # quick check
"""

import numpy as np

def _weighted_sample(csr, nodes, k, rng):
    """For each node in `nodes` (int array, len M), draw k weighted samples
    (with replacement) from its neighbour list. Nodes with no neighbours or
    zero total weight yield -1. Returns int array (M, k)."""
    indptr, idx, cw, totals = csr
    nodes = np.asarray(nodes)
    M = nodes.shape[0]
    out = np.full((M, k), -1, dtype=np.int64)
    valid = totals[nodes] > 0
    if not valid.any():
        return out
    vnodes = nodes[valid]
    start = indptr[vnodes]
    deg = indptr[vnodes + 1] - start
    tot = totals[vnodes]
    Mv = len(vnodes)
    u = rng.random((Mv, k)) * tot[:, None]
    lo = np.broadcast_to(start[:, None], (Mv, k)).copy()
    hi = lo + deg[:, None]
    iters = int(np.ceil(np.log2(max(deg.max(), 2)))) + 1
    for _ in range(iters):
        mid = (lo + hi) // 2
        c = cw[mid]
        go_right = c <= u
        lo = np.where(go_right, mid + 1, lo)
        hi = np.where(go_right, hi, mid)
    out[valid] = idx[lo]
    return out

def sample_tree(seeds, g, rng, n_l1=128):
    """Sample the 2-hop directed BFS tree for a batch of seed nodes.
    Returns dict of int arrays, -1 = missing neighbour."""
    B = len(seeds)
    h1_in = _weighted_sample(g['in_csr'], seeds, n_l1, rng)    # (B, n_l1)
    h1_out = _weighted_sample(g['out_csr'], seeds, n_l1, rng)
    flat_in = np.where(h1_in >= 0, h1_in, 0).reshape(-1)
    flat_out = np.where(h1_out >= 0, h1_out, 0).reshape(-1)
    in2_in = _weighted_sample(g['in_csr'], flat_in, 1, rng).reshape(B, n_l1)
    out2_in = _weighted_sample(g['out_csr'], flat_in, 1, rng).reshape(B, n_l1)
    in2_out = _weighted_sample(g['in_csr'], flat_out, 1, rng).reshape(B, n_l1)
    out2_out = _weighted_sample(g['out_csr'], flat_out, 1, rng).reshape(B, n_l1)
    # propagate missingness: children of missing parents are missing
    miss_in = h1_in < 0
    in2_in[miss_in] = -1
    out2_in[miss_in] = -1
    miss_out = h1_out < 0
    in2_out[miss_out] = -1
    out2_out[miss_out] = -1
    return dict(h1_in=h1_in, h1_out=h1_out, in2_in=in2_in, out2_in=out2_in,
                in2_out=in2_out, out2_out=out2_out)

def build_model(F, n_classes, dropout=0.4, layers=2):
    """DirectedGraphSAGE([128,128], MeanAggregator, bias=True, dropout=0.4,
    normalize='l2') + Dense(n_classes, softmax). Weights stored (in, out)
    exactly like Keras; glorot_uniform init, zero biases.

    Layer-0 dropout note: Keras applies elementwise Dropout(p=0.4) to the raw
    one-hot feature vectors. A one-hot vector has exactly one non-zero entry,
    so this is exactly a *row-level* Bernoulli(0.6)/0.6 mask on the gathered
    embedding row. Stage-1 dropout acts on dense hidden activations and is
    elementwise, as in Keras."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    if layers < 1:
        raise ValueError("layers must be >= 1")

    class DiSEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = layers
            def W(i, o):
                t = nn.Parameter(torch.empty(i, o))
                nn.init.xavier_uniform_(t)  # == Keras glorot_uniform
                return t
            # layer 0: input dim F; groups [self 44, in 42, out 42] (sum 128)
            self.Ws0 = W(F, 44); self.Wi0 = W(F, 42); self.Wo0 = W(F, 42)
            self.b0 = nn.Parameter(torch.zeros(128))
            # layer 1: input dim 128
            self.Ws1 = W(128, 44); self.Wi1 = W(128, 42); self.Wo1 = W(128, 42)
            self.b1 = nn.Parameter(torch.zeros(128))
            self.extra = nn.ModuleList(
                [nn.Linear(128, 128) for _ in range(max(0, layers - 2))]
            )
            # classification head
            self.Wh = W(128, n_classes)
            self.bh = nn.Parameter(torch.zeros(n_classes))

        def forward(self, base_idx_t, valid_t, B, L, train, return_embedding=False):
            # base_idx_t: (M,) int64 base-node indices for all roles (see worker)
            # valid_t:    (M,) float mask, 0 where the sampled node is missing
            p = dropout
            E0 = torch.cat([self.Ws0, self.Wi0, self.Wo0], dim=1)      # (F,128)
            rows = E0.index_select(0, base_idx_t) * valid_t.unsqueeze(1)
            if train:
                # row-level mask == elementwise dropout on the one-hot input
                m = (torch.rand(rows.shape[0], 1, device=rows.device) < 1 - p).to(rows.dtype) / (1 - p)
                rows = rows * m
            # role slices (order fixed by the worker)
            (r_seed, r_h1in_c, r_h1out_c, r_h1in_s, r_i2i, r_o2i,
             r_h1out_s, r_i2o, r_o2o) = torch.split(
                rows, [B, B * L, B * L, B * L, B * L, B * L, B * L, B * L, B * L])
            slf = lambda r: r[..., :44]
            gin = lambda r: r[..., 44:86]
            gout = lambda r: r[..., 86:128]
            cat = torch.cat

            h0_head = Fn.relu(cat([slf(r_seed),
                                   gin(r_h1in_c).view(B, L, 42).mean(1),
                                   gout(r_h1out_c).view(B, L, 42).mean(1)], -1) + self.b0)
            h0_in = Fn.relu(cat([slf(r_h1in_s).view(B, L, 44),
                                 gin(r_i2i).view(B, L, 42),
                                 gout(r_o2i).view(B, L, 42)], -1) + self.b0)
            h0_out = Fn.relu(cat([slf(r_h1out_s).view(B, L, 44),
                                  gin(r_i2o).view(B, L, 42),
                                  gout(r_o2o).view(B, L, 42)], -1) + self.b0)
            if train:
                h0_head = Fn.dropout(h0_head, p=p, training=True)
                h0_in = Fn.dropout(h0_in, p=p, training=True)
                h0_out = Fn.dropout(h0_out, p=p, training=True)

            if self.layers == 1:
                h = h0_head
            else:
                h = (cat([h0_head @ self.Ws1, h0_in.mean(1) @ self.Wi1,
                          h0_out.mean(1) @ self.Wo1], dim=-1) + self.b1)
                for layer in self.extra:
                    h = Fn.relu(layer(h))
                    if train:
                        h = Fn.dropout(h, p=p, training=True)
            h = Fn.normalize(h, p=2, dim=-1)
            if return_embedding:
                return h
            return h @ self.Wh + self.bh                              # logits

    return DiSEModel()

def _prepare(seeds, g, rng, n_l1):
    """Sample tree and build the flat role index array + base indices + mask.
    Role order: seeds_self(B), h1in_child, h1out_child, h1in_self, in2_in,
    out2_in, h1out_self, in2_out, out2_out (each B*L except the first)."""
    t = sample_tree(seeds, g, rng, n_l1)
    parts = [np.asarray(seeds), t['h1_in'].ravel(), t['h1_out'].ravel(),
             t['h1_in'].ravel(), t['in2_in'].ravel(), t['out2_in'].ravel(),
             t['h1_out'].ravel(), t['in2_out'].ravel(), t['out2_out'].ravel()]
    idx = np.concatenate(parts)
    valid = (idx >= 0).astype(np.float32)
    base_idx = g['base'][np.clip(idx, 0, None)].astype(np.int64)
    return base_idx, valid
