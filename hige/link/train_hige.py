"""Frozen directed-weighted paper additions; never edits previous experiments."""

import argparse,fcntl,hashlib,json,os,subprocess,sys,time,traceback

from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'

HERE=Path(__file__).resolve().parent


import numpy as np

import hige.shared.graph_data as P

import hige.link.train_baselines as L

import hige.next_port.train_baselines as T

import hige.shared.graph_sampling as W

import hige.models.dise_link as LP

import hige.models.weighted_encoders as E

from hige.link.metrics import ap_auc

ROOT=HERE/'hige_paper_suite_20261129'

LINK=HERE/'link_gnn8_single_fold0_s20261129'

MODELS=('GraphSAGE','GIN','PathGCN')

CFG=dict(learners=4,epochs=15,batch=64,fanout=64,lr=.01,dropout=.4,seed=42000,draws=5)

def save(p,x):P.save(p,x)

def read(p):return P.read(p)

def folder(j):return ROOT/'cases'/j['task']/j['case']

def runfolder(j):return folder(j)/'runs'/j['graph']/j['model']

def train_dise(j,index):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1);device='cuda:0';seed=CFG['seed']+index;torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    run=runfolder(j);run.mkdir(parents=True,exist_ok=True)
    if (run/f'learner_{index}_complete.json').exists():return
    graph,_=W.graph_for_learning(Path(j['graph_folder'])/'graph.npz')
    data=np.load(LINK/'candidates.npz')
    # The original edge model wraps exactly the gate-free DiSE encoder.
    model=LP.build_edge_model(graph['n1'],CFG['dropout']).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=CFG['lr'],eps=1e-7)
    rng=np.random.default_rng(seed+12345);history=[];start=1;ckpt=run/f'learner_{index}.pt'
    if ckpt.exists():
        c=torch.load(ckpt,map_location=device,weights_only=False)
        assert c['protocol']==P.sha(ROOT/'protocol.json')
        model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);history=c['history'];start=c['epoch']+1
        rng.bit_generator.state=c['rng'];torch.set_rng_state(c['torch_rng'].cpu());torch.cuda.set_rng_state(c['cuda_rng'].cpu())
    def score(pairs,seed_value,draws):
        model.eval();random=np.random.default_rng(seed_value);scores=np.zeros(len(pairs),np.float64)
        with torch.no_grad():
            for _ in range(draws):
                for s in range(0,len(pairs),CFG['batch']):
                    pp=pairs[s:s+CFG['batch']]
                    states=LP.sample_relative_pairs(pp,np.zeros(len(pp)),graph,{},random)
                    batch=tuple(x.to(device) for x in LP._prepare_pair_batch(states,graph,random,CFG['fanout']))
                    scores[s:s+len(pp)]+=model(batch,len(pp),CFG['fanout'],train=False).sigmoid().cpu().numpy()
        return scores/draws
    for epoch in range(start,CFG['epochs']+1):
        tick=time.time();total=0.;model.train();order=rng.permutation(len(data['train_y']))
        for s in range(0,len(order),CFG['batch']):
            ix=order[s:s+CFG['batch']];pp=data['train_pairs'][ix];y=data['train_y'][ix]
            states=LP.sample_relative_pairs(pp,np.zeros(len(pp)),graph,{},rng)
            batch=tuple(x.to(device) for x in LP._prepare_pair_batch(states,graph,rng,CFG['fanout']))
            loss=F.binary_cross_entropy_with_logits(model(batch,len(pp),CFG['fanout'],train=True),torch.as_tensor(y,dtype=torch.float32,device=device))
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();total+=float(loss)*len(pp)
        val=score(data['val_pairs'],seed+800000,1);ap,auc=ap_auc(data['val_y'],val)
        history.append(dict(epoch=epoch,loss=total/len(order),val_ap=ap,val_auc=auc,seconds=time.time()-tick))
        T.atomic_torch_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,history=history,rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),protocol=P.sha(ROOT/'protocol.json')),ckpt)
        save(run/f'learner_{index}_history.json',history);print(j['id'],index,history[-1],flush=True)
    pairs=np.r_[data['test_pairs'],data['ranking']]
    scores=score(pairs,seed+900000,CFG['draws']);assert np.isfinite(scores).all()
    np.save(run/f'learner_{index}.npy',scores)
    save(run/f'learner_{index}_complete.json',dict(checkpoint_sha256=P.sha(ckpt),prediction_sha256=P.sha(run/f'learner_{index}.npy'),graph_sha256=j['graph_sha256']))

def evaluate_dise(j):
    from sklearn.metrics import average_precision_score,roc_auc_score
    run=runfolder(j);data=np.load(LINK/'candidates.npz');n=len(data['test_pos']);count=len(data['test_pairs'])
    pred=[]
    for i in range(4):
        c=read(run/f'learner_{i}_complete.json');assert c['prediction_sha256']==P.sha(run/f'learner_{i}.npy');pred.append(np.load(run/f'learner_{i}.npy'))
    p=np.mean(pred,axis=0);ap,auc=ap_auc(data['test_y'],p[:count])
    assert abs(ap-average_precision_score(data['test_y'],p[:count]))<1e-12
    assert abs(auc-roc_auc_score(data['test_y'],p[:count]))<1e-12
    ranking=L.rank_metrics(p[:n],p[count:].reshape(n,50))
    np.savez_compressed(run/'predictions.npz',test_scores=p[:count],ranking_scores=p[count:])
    save(run/'metrics.json',dict(graph=j['graph'],model='HiGE' if j['graph']=='HiSN' else 'FON+DiSE',ap=ap,roc_auc=auc,**ranking,
        fold=0,learners=4,epochs=15,directed=True,weighted=True,gate=False,candidate_sha256=j['candidate_sha256'],source=j))
