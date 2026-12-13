"""Frozen clean-MMSI FON/HiSN x eight GNNs, with the existing shipping targets."""

from __future__ import annotations

import json

import os

from pathlib import Path

import time

import numpy as np

import hige.shared.graph_data as P

import hige.next_port.train_hige as S

import hige.next_port.metrics as G

import hige.next_port.scoring as N

from hige.models.fon_encoders import MODELS, ShippingEncoder

HERE = Path(__file__).resolve().parent

ROOT = HERE / 'shipping_gnn8_clean_mmsi_s20261126'

VARIANTS = ('FON_raw', 'HiSN_smooth')

CFG = dict(hidden=128, layers=2, heads=4, dropout=.4, lr=.01, max_epochs=15,
           warmup_epochs=5, learners=4, train_batch=24, steps_per_epoch=600,
           paths=100, path_length=3, saint_roots=1024, saint_walk_length=2,
           saint_coverage=50, seed=42000, gradient_clip=5., final_rollouts=1000)

def graph_folder(variant):
    return ROOT / 'graphs' / variant

def run_folder(variant, model):
    return ROOT / 'runs' / variant / model

def source_files():
    import hige.models.fon_encoders as E
    return [Path(__file__), Path(E.__file__), Path(P.__file__), Path(S.__file__),
            Path(G.__file__), Path(N.__file__)]

def verify():
    manifest=P.read(ROOT/'protocol.json')
    assert manifest['settings']==CFG
    for p in source_files():assert manifest['source_hashes'][p.name]==P.sha(p),p
    assert manifest['split_sha256']==P.sha(ROOT/'split.pkl')
    for v in VARIANTS:
        assert manifest['graph_hashes'][v]==P.sha(graph_folder(v)/'graph.npz')
    for subset in ('test','validation'):
        assert manifest[f'{subset}_sha256']==P.sha(ROOT/f'{subset}_queries.json')

def load(variant):
    with np.load(graph_folder(variant)/'graph.npz') as f:
        graph={k:f[k].copy() for k in f.files}
    rep=P.unpack(graph_folder(variant)/'representation.pkl')
    np.testing.assert_array_equal(rep.base,graph['base'])
    return graph,rep

def training_windows():
    data=P.unpack(ROOT/'split.pkl');histories=[];labels=[]
    for route in data['paths']:
        for j in range(len(route)-3):
            histories.append(route[max(0,j-4):j+1])
            labels.append(route[j+1:j+4])
    return histories,np.asarray(labels,dtype=np.int64)

def mixture(rep,histories,probabilities):
    import torch
    q=S.query_matrix(rep,histories)
    states=np.unique(q.indices)
    weights=torch.as_tensor(q[:,states].toarray(),dtype=probabilities.dtype,device=probabilities.device)
    ids=torch.as_tensor(states,dtype=torch.long,device=probabilities.device)
    return weights@probabilities[ids]

def loss_for(rep,histories,targets,probabilities,utility,action_rng):
    import torch
    prob=mixture(rep,histories,probabilities)
    batch=torch.arange(len(histories),device=prob.device)
    py=prob[batch,targets[:,0]]
    if not utility:return -py.clamp_min(1e-12).log().mean(),float(py.detach().mean())
    terms=[];prefix_log=torch.zeros(len(histories),device=prob.device)
    for k in range(3):
        if k:prob=mixture(rep,histories,probabilities)
        reward=prob[batch,targets[:,k]]
        terms.append(reward+reward.detach()*prefix_log)
        if k<2:
            action=torch.multinomial(prob.detach(),1,generator=action_rng).squeeze(1)
            prefix_log=prefix_log+prob[batch,action].clamp_min(1e-12).log()
            histories=[(h+[int(a)])[-5:] for h,a in zip(histories,action.cpu().tolist())]
    return -torch.stack(terms).mean(),float(py.detach().mean())

def atomic_torch_save(value,path):
    import torch
    tmp=path.with_suffix('.tmp.pt');torch.save(value,tmp);tmp.replace(path)

def train(variant,name,index):
    import torch
    verify();torch.set_num_threads(1)
    seed=CFG['seed']+index;torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0');run=run_folder(variant,name);run.mkdir(parents=True,exist_ok=True)
    finished=run/f'learner_{index}_selection.json'
    checkpoint=run/f'learner_{index}.pt'
    if finished.exists():
        done=P.read(finished)
        assert done['checkpoint_sha256']==P.sha(checkpoint)
        assert done['probabilities_sha256']==P.sha(run/f'learner_{index}_probabilities.npy')
        return
    graph,rep=load(variant);histories,labels=training_windows()
    assert labels.min()>=0 and labels.max()<int(graph['n1'])
    saint_dir=run/f'normalization_{index}';saint_dir.mkdir(exist_ok=True)
    model=ShippingEncoder(name,graph,CFG,device,str(saint_dir)).to(device)
    head=torch.nn.Linear(CFG['hidden'],int(graph['n1'])).to(device)
    params=[*model.parameters(),*head.parameters()]
    opt=torch.optim.Adam(params,lr=CFG['lr'],eps=1e-7)
    window_rng=np.random.default_rng(seed+123000)
    action_rng=torch.Generator(device=device);action_rng.manual_seed(seed+789000)
    history=[];start_epoch=1
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        assert state['protocol_sha256']==P.sha(ROOT/'protocol.json')
        model.load_state_dict(state['encoder']);head.load_state_dict(state['head']);opt.load_state_dict(state['optimizer'])
        history=state['history'];start_epoch=state['epoch']+1
        window_rng.bit_generator.state=state['window_rng']
        action_rng.set_state(state['action_rng'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    started=time.time();torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch,CFG['max_epochs']+1):
        model.train();head.train();tick=time.perf_counter();losses=[];truth=[]
        utility=epoch>CFG['warmup_epochs']
        for step in range(CFG['steps_per_epoch']):
            ids=window_rng.integers(len(labels),size=CFG['train_batch'])
            h=[histories[i].copy() for i in ids]
            y=torch.as_tensor(labels[ids],device=device)
            opt.zero_grad(set_to_none=True)
            p=head(model()).softmax(-1)
            loss,first=loss_for(rep,h,y,p,utility,action_rng)
            if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss {variant}/{name}/{index}/{epoch}/{step}')
            loss.backward();torch.nn.utils.clip_grad_norm_(params,CFG['gradient_clip'],error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()));truth.append(first)
            if (step+1)%50==0 or step==0:
                P.save(run/f'learner_{index}_progress.json',dict(variant=variant,model=name,learner=index,
                    epoch=epoch,step=step+1,steps=CFG['steps_per_epoch'],updated_unix=time.time(),pid=os.getpid(),
                    elapsed_epoch=time.perf_counter()-tick,objective='arrival_123' if utility else 'mixture_ce',
                    loss_mean=float(np.mean(losses)),training_first_probability=float(np.mean(truth)),
                    gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                    graphsaint_sample=model.last_sample))
        record=dict(epoch=epoch,objective='arrival_123' if utility else 'mixture_ce',
            optimization_loss=float(np.mean(losses)),training_first_probability=float(np.mean(truth)),
            seconds=time.perf_counter()-tick)
        history.append(record)
        with (run/f'learner_{index}.log').open('a') as f:f.write(json.dumps(record)+'\n')
        atomic_torch_save(dict(encoder=model.state_dict(),head=head.state_dict(),optimizer=opt.state_dict(),
            epoch=epoch,history=history,settings=CFG,model=name,variant=variant,
            protocol_sha256=P.sha(ROOT/'protocol.json'),window_rng=window_rng.bit_generator.state,
            action_rng=action_rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),checkpoint)
        print('EPOCH',variant,name,index,record,flush=True)
    model.eval();head.eval();tick=time.perf_counter()
    with torch.inference_mode():prob=head(model()).softmax(-1).cpu().numpy().astype(np.float64)
    prob/=prob.sum(axis=1,keepdims=True)
    assert np.isfinite(prob).all()
    np.testing.assert_allclose(prob.sum(axis=1),1.,atol=1e-7)
    pf=run/f'learner_{index}_probabilities.npy'
    with pf.with_suffix('.tmp.npy').open('wb') as f:np.save(f,prob.astype(np.float32))
    pf.with_suffix('.tmp.npy').replace(pf)
    P.save(finished,dict(variant=variant,model=name,learner=index,seed=seed,selected_epoch=15,
        selected_inner_score=None,history=history,training_windows=len(labels),
        checkpoint_sha256=P.sha(checkpoint),probabilities_sha256=P.sha(pf),
        graph_sha256=P.sha(graph_folder(variant)/'graph.npz'),split_sha256=P.sha(ROOT/'split.pkl'),
        protocol_sha256=P.sha(ROOT/'protocol.json'),parameters=sum(x.numel() for x in params),
        gpu_name=torch.cuda.get_device_name(),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        state_inference_seconds=time.perf_counter()-tick,worker_wall_seconds=time.time()-started,
        software=dict(torch=torch.__version__,pyg=__import__('torch_geometric').__version__)))
    P.save(run/f'learner_{index}_progress.json',dict(completed=True,epoch=15,step=600,updated_unix=time.time()))

def evaluate(variant,name):
    verify();run=run_folder(variant,name)
    if not all((run/f'learner_{i}_selection.json').exists() for i in range(4)):return
    graph,rep=load(variant);prob=None
    for i in range(4):
        finish=P.read(run/f'learner_{i}_selection.json');pf=run/f'learner_{i}_probabilities.npy'
        assert finish['selected_epoch']==15 and finish['probabilities_sha256']==P.sha(pf)
        member=np.load(pf,mmap_mode='r')
        if prob is None:prob=np.zeros(member.shape,dtype=np.float64)
        prob+=member
    prob/=4;prob/=prob.sum(axis=1,keepdims=True)
    for subset in ('validation','test'):
        out=run/'evaluation'/subset
        if (out/'metrics.json').exists():continue
        tick=time.perf_counter();q=P.read(ROOT/f'{subset}_queries.json')
        values,nll=N.predict((rep,graph['occupancy'],prob),q)
        N.save_result(out,q,values,nll)
        P.save(out/'provenance.json',dict(protocol_sha256=P.sha(ROOT/'protocol.json'),
            query_sha256=P.sha(ROOT/f'{subset}_queries.json'),graph_sha256=P.sha(graph_folder(variant)/'graph.npz'),
            scoring_seconds=time.perf_counter()-tick))
    P.save(run/'complete.json',dict(completed=True,completed_unix=time.time()))
