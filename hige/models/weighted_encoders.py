"""Explicit directed weighted variants; frozen historical encoders untouched."""

import torch

from torch import nn

import torch.nn.functional as F

from hige.models.fon_encoders import ShippingEncoder as Original

class WeightedSAGE(nn.Module):
    def __init__(self,h):
        super().__init__();self.neighbor=nn.Linear(h,h);self.root=nn.Linear(h,h,bias=False)
    def forward(self,x,edges,w):
        src,dst=edges
        total=x.new_zeros(len(x)).index_add_(0,dst,w)
        agg=x.new_zeros(x.shape).index_add_(0,dst,x[src]*w[:,None])
        return self.neighbor(agg/total.clamp_min(1e-20)[:,None])+self.root(x)

class WeightedGIN(nn.Module):
    def __init__(self,h):
        super().__init__();self.eps=nn.Parameter(torch.zeros(1));self.mlp=nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,h))
    def forward(self,x,edges,w):
        agg=x.new_zeros(x.shape).index_add_(0,edges[1],x[edges[0]]*w[:,None])
        return self.mlp((1+self.eps)*x+agg)

class ShippingEncoder(Original):
    def __init__(self,name,graph,cfg,device,saint_dir=None):
        super().__init__(name,graph,cfg,device,saint_dir)
        if name in ('GraphSAGE','GIN'):
            cls=WeightedSAGE if name=='GraphSAGE' else WeightedGIN
            self.convs=nn.ModuleList(cls(cfg['hidden']) for _ in range(cfg['layers']))
        if name=='PathGCN':
            edges=self.edges;w=self.weights
            total=w.new_zeros(self.num_nodes).index_add_(0,edges[0],w)
            dead=torch.where(total==0)[0]
            e=torch.cat([edges,torch.stack([dead,dead])],dim=1)
            weights=torch.cat([w/total[edges[0]],torch.ones(len(dead),device=device)])
            self.transition=torch.sparse_coo_tensor(e,weights,(self.num_nodes,self.num_nodes)).coalesce()
    def _encode(self,base,edges,weights,walks=None):
        if self.name not in ('GraphSAGE','GIN'):return super()._encode(base,edges,weights,walks)
        x=F.relu(self.input(base)+self.bias)
        for conv,norm in zip(self.convs,self.norms):
            x=F.relu(norm(conv(F.dropout(x,p=self.cfg['dropout'],training=self.training),edges,weights)))
        return x
    def forward(self):
        if self.name=='PathGCN':return self._encode(self.base,self.edges,self.weights,None)
        return super().forward()
