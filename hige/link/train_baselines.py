"""Single-run physical missing-link benchmark; not trajectory prediction.

Reuse historical outer Fold0, reserve internal validation, rebuild both graphs
from masked raw histories. Label-independent occupancy pooling is shared by
training/evaluation. No DiSE ensemble and no test-selected hyperparameters.
"""

from __future__ import annotations

import os

from pathlib import Path

import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np

from sklearn.metrics import average_precision_score, roc_auc_score

import hige.shared.graph_data as P

from hige.models.fon_encoders import ShippingEncoder, MODELS

HERE=Path(__file__).resolve().parent

ROOT=HERE/'link_gnn8_single_fold0_s20261129'

CFG=dict(hidden=128,layers=2,heads=4,dropout=.4,lr=.001,epochs=15,
         batch=4096,seed=20261129,gradient_clip=5.,paths=100,path_length=3,
         saint_roots=1024,saint_walk_length=2,saint_coverage=50)

GRAPH_CFG=dict(threshold=.85,max_rank=20,smoothing=True,trim=.05,nmf_trials=10,nmf_seed=42,max_order=2)

def canon(pairs):
    return {tuple(sorted(map(int,p))) for p in pairs}

def pool_weights(base,mass,n):
    """Exact training-occupancy weighting; never use transition row sums."""
    total=np.bincount(base,weights=mass,minlength=n)
    weights=np.divide(mass,total[base],out=np.zeros(len(base)),where=total[base]>0)
    for p in np.flatnonzero(total==0):
        assert base[p]==p
        weights[p]=1.
    assert np.allclose(np.bincount(base,weights=weights,minlength=n),1.)
    return weights

def rank_metrics(pos,neg):
    ranks=1+(neg>pos[:,None]).sum(1)+.5*(neg==pos[:,None]).sum(1)
    return dict(mrr=float(np.mean(1/ranks)),hits_at_1=float(np.mean(ranks<=1)),
                hits_at_5=float(np.mean(ranks<=5)),hits_at_10=float(np.mean(ranks<=10)))

def frozen(path,obj):
    if path.exists():assert P.read(path)==obj, f'Frozen file changed: {path}'
    else:P.save(path,obj)

def load_graph(variant,learning=False):
    with np.load(ROOT/'graphs'/variant/('learning_graph.npz' if learning else 'graph.npz')) as f:
        return {k:f[k].copy() for k in f.files}

def source_files():
    import hige.models.fon_encoders as encoders
    return [Path(__file__), Path(P.__file__), Path(encoders.__file__)]


def verify_inputs():
    m=P.read(ROOT/'protocol.json')
    assert m['settings']==CFG and m['graph_config']==GRAPH_CFG
    assert P.sha(ROOT/'candidates.npz')==m['candidate_sha256']
    for name,digest in m['source_sha256'].items():assert P.sha(HERE.parents[1]/name)==digest,name
    return m

def train(variant,name):
    import torch
    from torch import nn
    import torch.nn.functional as F
    manifest=verify_inputs();torch.set_num_threads(1)
    run=ROOT/'runs'/variant/name;run.mkdir(parents=True,exist_ok=True)
    if (run/'metrics.json').exists():return
    torch.manual_seed(CFG['seed']);np.random.seed(CFG['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    device='cuda:0';g=load_graph(variant,True);data=np.load(ROOT/'candidates.npz')
    audit=P.read(ROOT/'graphs'/variant/'link_audit.json')
    assert P.sha(ROOT/'graphs'/variant/'learning_graph.npz')==audit['learning_graph_sha256']
    settings=dict(CFG,steps_per_epoch=int(np.ceil(len(data['train_y'])/CFG['batch'])))
    enc=ShippingEncoder(name,g,settings,device,str(run/'saint_norm')).to(device)
    head=nn.Sequential(nn.Linear(2*CFG['hidden'],CFG['hidden']),nn.ReLU(),nn.Dropout(CFG['dropout']),nn.Linear(CFG['hidden'],1)).to(device)
    params=[*enc.parameters(),*head.parameters()];opt=torch.optim.Adam(params,lr=CFG['lr'])
    weights=torch.tensor(g['pool_weight'],dtype=torch.float32,device=device)
    base=torch.tensor(g['base'],dtype=torch.long,device=device);n=int(g['n1'])
    def encode():
        z=enc();return z.new_zeros((n,z.shape[1])).index_add(0,base,z*weights[:,None])
    def score(h,pairs):
        a,b=h[pairs[:,0]],h[pairs[:,1]]
        return head(torch.cat([a*b,(a-b).abs()],1)).squeeze(-1)
    def predict(pairs):
        enc.eval();head.eval()
        with torch.no_grad():
            h=encode();return np.concatenate([score(h,torch.as_tensor(p,device=device)).sigmoid().cpu().numpy() for p in np.array_split(pairs,max(1,int(np.ceil(len(pairs)/8192))))])
    tr=torch.as_tensor(data['train_pairs'],device=device);labels=torch.as_tensor(data['train_y'],dtype=torch.float32,device=device)
    rng=np.random.default_rng(CFG['seed']);history=[];started=time.time()
    for epoch in range(1,CFG['epochs']+1):
        tick=time.time();enc.train();head.train();total=0.
        for indices in np.array_split(rng.permutation(len(tr)),settings['steps_per_epoch']):
            idx=torch.as_tensor(indices,device=device);opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(score(encode(),tr[idx]),labels[idx])
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(params,CFG['gradient_clip'],error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*len(idx)
        val=predict(data['val_pairs']);row=dict(epoch=epoch,train_loss=total/len(tr),val_ap=float(average_precision_score(data['val_y'],val)),val_auc=float(roc_auc_score(data['val_y'],val)),seconds=time.time()-tick)
        history.append(row);P.save(run/'history.json',history);print(variant,name,row,flush=True)
    torch.cuda.synchronize();train_seconds=time.time()-started
    torch.save(dict(encoder=enc.state_dict(),head=head.state_dict(),config=settings,epoch=CFG['epochs'],seed=CFG['seed']),run/'model.pt')
    tick=time.time();pred=predict(data['test_pairs']);rank_pred=predict(data['ranking']);torch.cuda.synchronize()
    assert np.isfinite(pred).all() and np.isfinite(rank_pred).all()
    np.savez_compressed(run/'predictions.npz',test_scores=pred,ranking_scores=rank_pred,validation_scores=val)
    k=len(data['test_pos'])
    metric=dict(graph=variant,model=name,fold=0,seed=CFG['seed'],runs=1,epochs=CFG['epochs'],
        ap=float(average_precision_score(data['test_y'],pred)),roc_auc=float(roc_auc_score(data['test_y'],pred)),
        **rank_metrics(pred[:k],rank_pred.reshape(k,50)),val_ap=history[-1]['val_ap'],val_auc=history[-1]['val_auc'],
        n_train=len(tr),n_validation=len(val),n_test=len(pred),ranking_candidates=51,
        nodes=len(g['base']),active_states=int(np.count_nonzero(g['occupancy'])),directed_edges=len(g['source']),
        build_seconds=audit['build_seconds'],train_seconds=train_seconds,inference_seconds=time.time()-tick,
        parameters=sum(p.numel() for p in params),peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
        gpu=torch.cuda.get_device_name(),candidate_sha256=manifest['candidate_sha256'],checkpoint_sha256=P.sha(run/'model.pt'))
    P.save(run/'metrics.json',metric);print('COMPLETED',metric,flush=True)
