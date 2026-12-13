"""Train-only selection of exact-mixture NLL vs multihorizon arrival utility.

Outer suffix is opened only after all model/objective/epoch choices are frozen.
Raw training windows are sampled uniformly, avoiding per-batch count weighting.
"""

from __future__ import annotations

import json

import time

import numpy as np

from scipy.sparse import csr_matrix,load_npz,save_npz

import hige.shared.graph_data as P

BASE=P.OUT

ROOT=BASE.with_name('consistent_mixture_arrival_study')

SETTINGS=dict(max_epochs=30,warmup_epochs=5,validate_every=5,patience_checks=3,
              learners=4,train_batch=24,inference_state_batch=64,steps_per_epoch=600,
              validation_rollouts=256,final_rollouts=1000,fanout=64,dropout=.4,lr=.01,
              state_neighbor_draws=3,seed=42000,selection_metric='equal mean of arrival probability at k=1,2,3')

def kind_for(variant):return 'HiSN' if variant.startswith('HiSN') else 'M2'

def folder(stage,variant):return ROOT/stage/variant

def configure(stage,variant):
    P.OUT=folder(stage,variant)
    P.CFG.update(smoothing=variant.endswith('smooth'),rollout_draws=SETTINGS['final_rollouts'])
    return P.OUT

def query_matrix(rep,histories):
    rows=[];cols=[];values=[]
    for i,h in enumerate(histories):
        ids,probs=rep.match(h)
        for j,w in zip(ids,probs):
            if w>0:rows.append(i);cols.append(j);values.append(w)
    matrix=csr_matrix((values,(rows,cols)),shape=(len(histories),len(rep.base)))
    assert np.allclose(matrix.sum(axis=1).A1,1.)
    return matrix

def reduce_scores(rep,initial,prob,targets,draws,seed):
    simulated=P.simulate_dise(rep,initial,prob,draws,seed)
    hit=simulated==targets[:,None,:]
    arrival=hit.mean(axis=1)
    path=P.exact_dise_paths(rep,initial,prob,targets)
    first=np.zeros(len(targets));nll=[];brier=[];top=[]
    for start in range(0,len(targets),64):
        stop=min(start+64,len(targets));d=initial[start:stop]@prob
        t=targets[start:stop,0];known=t>=0
        score=np.zeros(len(t));score[known]=d[np.flatnonzero(known),t[known]]
        first[start:stop]=score
        nll.extend(-np.log(np.maximum(score[known],1e-12)))
        brier.extend(1-2*score+(d*d).sum(axis=1));top.extend(d.argmax(axis=1)==t)
    np.testing.assert_allclose(first,path[:,0],atol=1e-10)
    # First-step probability can be computed exactly; keep Monte Carlo as validation.
    mc_first=arrival[:,0].copy();arrival[:,0]=first
    stats=dict(selection_score=float(arrival.mean()),arrival=arrival.mean(axis=0).tolist(),
        path=path.mean(axis=0).tolist(),first_nll_known=float(np.mean(nll)),first_brier=float(np.mean(brier)),
        first_top1=float(np.mean(top)),unknown_targets=int((targets[:,0]<0).sum()),
        mc_first=float(mc_first.mean()),exact_first=float(first.mean()),rollouts=draws)
    return stats,arrival,path

def train(stage,variant,objective,index):
    import torch
    import torch.nn.functional as F
    dest=configure(stage,variant);kind=kind_for(variant)
    run=dest/objective;run.mkdir(exist_ok=True)
    finish=run/f'learner_{index}_selection.json'
    if finish.exists():return
    seed=SETTINGS['seed']+index
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0')
    graph,_=P.D.graph_for_learning(dest/kind/'graph.npz')
    rep=P.unpack(dest/kind/'representation.pkl');data=P.unpack(dest/'split.pkl')
    if stage=='inner':
        initial=load_npz(dest/kind/'initial.npz');targets=data['targets']
        maxepochs=SETTINGS['max_epochs']
    else:
        chosen=P.read(ROOT/'frozen_selection.json')[variant]
        maxepochs=chosen['epochs_by_objective'][objective][index]
    # Each training item is a prefix followed by three actual TRAINING visits.
    histories=[];labels=[]
    for route in data['paths']:
        for j in range(len(route)-3):
            histories.append(route[max(0,j-4):j+1]);labels.append(route[j+1:j+4])
    labels=np.array(labels,dtype=np.int64)
    assert labels.min()>=0 and labels.max()<graph['n1']
    model=P.D.LP.D.build_model(graph['n1'],1,SETTINGS['dropout']).to(device)
    head=torch.nn.Linear(128,graph['n1']).to(device)
    opt=torch.optim.Adam([*model.parameters(),*head.parameters()],lr=SETTINGS['lr'],eps=1e-7)
    sample_rng=np.random.default_rng(seed+123000);tree_rng=np.random.default_rng(seed+456000)
    action_rng=torch.Generator(device=device);action_rng.manual_seed(seed+789000)

    def logits(states,rng,training):
        arrays=P.D.LP.D._prepare(states,graph,rng,SETTINGS['fanout'])
        prepared=tuple(torch.from_numpy(a).to(device) for a in arrays)
        return head(model(*prepared,len(states),SETTINGS['fanout'],train=training,return_embedding=True))

    def mixture(histories_now,training=True):
        q=query_matrix(rep,histories_now)
        states=np.unique(q.indices);local=q[:,states].toarray()
        weights=torch.as_tensor(local,dtype=torch.float32,device=device)
        pieces=[]
        for start in range(0,len(states),SETTINGS['inference_state_batch']):
            pieces.append(F.softmax(logits(states[start:start+SETTINGS['inference_state_batch']],tree_rng,training),dim=-1))
        state_prob=torch.cat(pieces,dim=0)
        return weights @ state_prob

    def all_prob():
        model.eval();head.eval();rng=np.random.default_rng(seed+900000)
        prob=np.zeros((len(rep.base),graph['n1']),dtype=np.float64)
        with torch.inference_mode():
            for start in range(0,len(rep.base),64):
                states=np.arange(start,min(start+64,len(rep.base)))
                for _ in range(SETTINGS['state_neighbor_draws']):
                    prob[states]+=F.softmax(logits(states,rng,False),dim=-1).cpu().numpy()
        prob/=SETTINGS['state_neighbor_draws'];prob/=prob.sum(axis=1,keepdims=True)
        return prob

    best=-np.inf;best_epoch=0;stale=0;history=[]
    checkpoint=run/f'learner_{index}.pt'
    with (run/f'learner_{index}.log').open('a',buffering=1) as log:
        for epoch in range(1,maxepochs+1):
            model.train();head.train();tick=time.perf_counter();losses=[];truth=[]
            utility=objective=='arrival_123' and epoch>SETTINGS['warmup_epochs']
            for _ in range(SETTINGS['steps_per_epoch']):
                ids=sample_rng.integers(len(labels),size=SETTINGS['train_batch'])
                h=[histories[i].copy() for i in ids];y=torch.as_tensor(labels[ids],device=device)
                opt.zero_grad();prob=mixture(h)
                py=prob[torch.arange(len(ids),device=device),y[:,0]]
                truth.append(float(py.detach().mean()))
                if not utility:loss=-py.clamp_min(1e-12).log().mean()
                else:
                    # Unbiased gradient of E[1(Yk=true_k)] via analytic conditional
                    # reward plus score-function of sampled PREVIOUS actions.
                    terms=[];prefix_log=torch.zeros(len(ids),device=device)
                    for k in range(3):
                        if k:prob=mixture(h)
                        reward=prob[torch.arange(len(ids),device=device),y[:,k]]
                        terms.append(reward+reward.detach()*prefix_log)
                        if k<2:
                            action=torch.multinomial(prob.detach(),1,generator=action_rng).squeeze(1)
                            prefix_log=prefix_log+prob.gather(1,action[:,None]).squeeze(1).clamp_min(1e-12).log()
                            h=[(row+[int(a)])[-5:] for row,a in zip(h,action.cpu().tolist())]
                    loss=-torch.stack(terms).mean()
                assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_([*model.parameters(),*head.parameters()],5.)
                opt.step();losses.append(float(loss.detach()))
            record=dict(epoch=epoch,objective='arrival_123' if utility else 'mixture_ce',
                optimization_loss=float(np.mean(losses)),training_first_probability=float(np.mean(truth)),seconds=time.perf_counter()-tick)
            if stage=='inner' and epoch%SETTINGS['validate_every']==0:
                prob=all_prob()
                stats,_,_=reduce_scores(rep,initial,prob,targets,SETTINGS['validation_rollouts'],seed+770000)
                record['validation']=stats
                # Utility candidates select only epochs after the warmup; CE baseline
                # separately captures the warmup endpoint.
                eligible=objective=='mixture_ce' or epoch>SETTINGS['warmup_epochs']
                if eligible and stats['selection_score']>best+1e-8:
                    best=stats['selection_score'];best_epoch=epoch;stale=0
                    torch.save(dict(encoder=model.state_dict(),head=head.state_dict(),epoch=epoch,settings=SETTINGS),checkpoint)
                    np.save(run/f'learner_{index}_probabilities.npy',prob.astype(np.float32))
                elif eligible:stale+=1
            history.append(record);log.write(json.dumps(record)+'\n')
            print('EPOCH',stage,variant,objective,index,epoch,record.get('validation',{}).get('selection_score'),flush=True)
            if stage=='inner' and stale>=SETTINGS['patience_checks']:break
    if stage=='outer':
        prob=all_prob();np.save(run/f'learner_{index}_probabilities.npy',prob.astype(np.float32))
        torch.save(dict(encoder=model.state_dict(),head=head.state_dict(),epoch=maxepochs,settings=SETTINGS),checkpoint)
        best_epoch=maxepochs;best=None
    P.save(finish,dict(stage=stage,variant=variant,objective=objective,learner=index,selected_epoch=best_epoch,
        selected_inner_score=best,training_windows=len(histories),history=history,checkpoint_sha256=P.sha(checkpoint),
        graph_sha256=P.sha(dest/kind/'graph.npz'),split_sha256=P.sha(dest/'split.pkl')))
