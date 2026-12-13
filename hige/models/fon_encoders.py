"""PyG encoders for the frozen maritime history-conditioned prediction task.

GraphSAINT uses real normalized random-walk induced subgraphs. Because the
three-step decoder may request ANY physical port, states outside that subgraph
are encoded on the complete TRAINING graph. This explicit hybrid extension
keeps all history-mixture mass and the same uniform trajectory supervision;
it is not claimed to reproduce GraphSAINT's node-classification efficiency.
"""

from __future__ import annotations

import math

import numpy as np

import torch

from torch import nn

import torch.nn.functional as F

from torch_geometric.data import Data

from torch_geometric.loader import GraphSAINTRandomWalkSampler

from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, GCN2Conv, GINConv, GraphConv, SAGEConv

from torch_sparse import SparseTensor

MODELS = ('GCN', 'GCNII', 'GAT', 'GATv2', 'GraphSAGE', 'GIN', 'GraphSAINT', 'PathGCN')

class PathLayer(nn.Module):
    """Learned channel-wise path kernel, as in the package's PathGCN model."""
    def __init__(self, hidden, length):
        super().__init__()
        self.kernel = nn.Parameter(torch.full((hidden, length + 1), 1 / (length + 1)))
        self.mix = nn.Linear(hidden, hidden)

    def forward(self, x, walks, transition):
        if walks is None:
            spatial = torch.zeros_like(x)
            hop = x
            for k in range(self.kernel.shape[1]):
                spatial = spatial + hop * self.kernel[:, k]
                if k + 1 < self.kernel.shape[1]:
                    hop = torch.sparse.mm(transition, hop)
        else:
            # Accumulate one path position at a time; avoid [N,100,4,128].
            spatial = torch.zeros_like(x)
            for k in range(self.kernel.shape[1]):
                spatial = spatial + x[walks[:, :, k]].mean(dim=1) * self.kernel[:, k]
        return self.mix(spatial)

class ShippingEncoder(nn.Module):
    def __init__(self, name, graph, cfg, device, saint_dir=None):
        super().__init__()
        if name not in MODELS:
            raise ValueError(name)
        self.name, self.cfg, self.device = name, cfg, torch.device(device)
        self.num_nodes = len(graph['base'])
        self.register_buffer('base', torch.as_tensor(graph['base'], dtype=torch.long, device=device), persistent=False)
        edges = torch.as_tensor(np.stack([graph['source'], graph['target']]), dtype=torch.long)
        weights = torch.as_tensor(graph['weight'], dtype=torch.float32)
        assert torch.isfinite(weights).all() and (weights > 0).all()
        self.register_buffer('edges', edges.to(device), persistent=False)
        self.register_buffer('weights', weights.to(device), persistent=False)
        hidden = cfg['hidden']
        self.input = nn.Embedding(int(graph['n1']), hidden)
        self.bias = nn.Parameter(torch.empty(hidden))
        # Equivalent initialization to Linear(n_ports, hidden) on one-hot rows.
        bound = 1 / math.sqrt(int(graph['n1']))
        nn.init.uniform_(self.input.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(cfg['layers']))
        for i in range(cfg['layers']):
            if name == 'GCN':
                layer = GCNConv(hidden, hidden, cached=True)
            elif name == 'GCNII':
                layer = GCN2Conv(hidden, alpha=.5, theta=1., layer=i+1, cached=True)
            elif name in ('GAT', 'GATv2'):
                cls = GATConv if name == 'GAT' else GATv2Conv
                layer = cls(hidden, hidden // cfg['heads'], heads=cfg['heads'],
                            dropout=cfg['dropout'], edge_dim=1)
            elif name == 'GraphSAGE':
                layer = SAGEConv(hidden, hidden)
            elif name == 'GIN':
                layer = GINConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                             nn.Linear(hidden, hidden)), train_eps=True)
            elif name == 'GraphSAINT':
                layer = GraphConv(hidden, hidden, aggr='add')
            else:
                layer = PathLayer(hidden, cfg['path_length'])
            self.convs.append(layer)
        self.saint_loader = self.saint_iterator = None
        self.last_sample = None
        if name == 'GraphSAINT':
            # GraphSAINT's node/edge normalization is estimated on TRAINING
            # topology only. node_norm is not used: supervision is uniform over
            # raw trajectory windows, not uniform over graph nodes.
            # Explicit edge lookup avoids PyG's size-based node/edge attribute
            # ambiguity on graphs where the number of edges equals nodes.
            keys, order = (edges[0] * self.num_nodes + edges[1]).sort()
            assert len(torch.unique(keys)) == len(keys), 'Expected coalesced graph edges'
            self.register_buffer('saint_keys', keys.to(device), persistent=False)
            self.register_buffer('saint_weights', weights[order].to(device), persistent=False)
            data = Data(edge_index=edges, node_id=torch.arange(self.num_nodes), num_nodes=self.num_nodes)
            self.saint_loader = GraphSAINTRandomWalkSampler(
                data, batch_size=min(cfg['saint_roots'], self.num_nodes),
                walk_length=cfg['saint_walk_length'], num_steps=cfg['steps_per_epoch'],
                sample_coverage=cfg['saint_coverage'], save_dir=saint_dir,
                num_workers=0, log=False)
        if name == 'PathGCN':
            # Same uniform directed random walks as the supplied implementation.
            # Dead-end walks stay at their start; no invalid -1 indexing.
            self.path_adj = SparseTensor(row=edges[0], col=edges[1],
                                         sparse_sizes=(self.num_nodes, self.num_nodes)).to(device)
            degree = torch.bincount(edges[0], minlength=self.num_nodes)
            dead = torch.where(degree == 0)[0]
            path_edges = torch.cat([edges, torch.stack([dead, dead])], dim=1)
            path_weight = 1 / degree.clamp_min(1)[path_edges[0]].float()
            self.register_buffer('transition', torch.sparse_coo_tensor(
                path_edges, path_weight, (self.num_nodes, self.num_nodes)).coalesce().to(device), persistent=False)
            self.path_adj = SparseTensor(row=path_edges[0], col=path_edges[1],
                                         sparse_sizes=(self.num_nodes, self.num_nodes)).to(device)

    def _encode(self, base, edges, weights, walks=None):
        x = F.relu(self.input(base) + self.bias)
        initial = x
        for conv, norm in zip(self.convs, self.norms):
            x = F.dropout(x, p=self.cfg['dropout'], training=self.training)
            if self.name == 'GCNII':
                x = conv(x, initial, edges, weights)
            elif self.name in ('GCN', 'GraphSAINT'):
                x = conv(x, edges, weights)
            elif self.name in ('GAT', 'GATv2'):
                x = conv(x, edges, weights[:, None])
            elif self.name == 'PathGCN':
                x = conv(x, walks, self.transition)
            else:
                x = conv(x, edges)
            x = F.relu(norm(x))
        return x

    def forward(self):
        walks = None
        if self.name == 'PathGCN' and self.training:
            starts = torch.arange(self.num_nodes, device=self.device).repeat_interleave(self.cfg['paths'])
            walks = self.path_adj.random_walk(starts, self.cfg['path_length']).reshape(
                self.num_nodes, self.cfg['paths'], self.cfg['path_length'] + 1)
        full = self._encode(self.base, self.edges, self.weights, walks)
        if self.name != 'GraphSAINT' or not self.training:
            return full
        if self.saint_iterator is None:
            self.saint_iterator = iter(self.saint_loader)
        try:
            batch = next(self.saint_iterator)
        except StopIteration:
            self.saint_iterator = iter(self.saint_loader)
            batch = next(self.saint_iterator)
        batch = batch.to(self.device)
        edge_keys = (batch.node_id[batch.edge_index[0]] * self.num_nodes
                     + batch.node_id[batch.edge_index[1]])
        positions = torch.searchsorted(self.saint_keys, edge_keys)
        local = self._encode(self.base[batch.node_id], batch.edge_index,
                             self.saint_weights[positions] * batch.edge_norm)
        self.last_sample = dict(nodes=batch.num_nodes, edges=batch.num_edges,
                                total_nodes=self.num_nodes, total_edges=self.edges.shape[1])
        # index_copy retains gradients for local states and full-graph fallback
        # states; no requested history is dropped or silently scored as zero.
        return full.index_copy(0, batch.node_id, local)
