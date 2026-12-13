"""Score trajectory predictions on the fixed MMSI split."""

import numpy as np

import hige.shared.graph_data as P

import hige.next_port.metrics as G

from hige.next_port.history_support import GROUPS,paired_bootstrap,support_groups

def predict(expert,q):
    rep,mass,p=expert
    initial=G.initial_matrix(rep,q,mass);targets=np.asarray(q['targets'],dtype=np.int64)
    simulated=P.simulate_dise(rep,initial,p,1000,922000)
    path=P.exact_dise_paths(rep,initial,p,targets)
    arrival=(simulated==targets[:,None,:]).mean(axis=1);arrival[:,0]=path[:,0]
    n=len(targets);top=np.zeros(n);brier=np.zeros(n);nll=np.full(n,np.nan)
    for a in range(0,n,64):
        b=min(a+64,n);prob=initial[a:b]@p;y=targets[a:b,0];known=y>=0
        truth=path[a:b,0];check=np.zeros(b-a);check[known]=prob[np.flatnonzero(known),y[known]]
        np.testing.assert_allclose(check,truth,atol=1e-10)
        top[a:b]=prob.argmax(axis=1)==y;brier[a:b]=1-2*truth+(prob*prob).sum(axis=1)
        nll[np.arange(a,b)[known]]=-np.log(np.maximum(truth[known],1e-12))
    origins=np.array([h[-1] for h in q['histories']]);ret=(simulated==origins[:,None,None]).mean(axis=1)
    values=np.column_stack([path,arrival,top,brier,ret[:,1:]])
    assert np.isfinite(values).all() and np.all(np.diff(path,axis=1)<=1e-10)
    return values,nll

def save_result(folder,q,values,nll,baseline=None,affected=None):
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'per_vessel.npz',values=values,nll=nll,mmsi=q['mmsi'],targets=q['targets'],
        columns=np.array(G.COLS),fixed_groups=q['fixed_groups'],actual_support=q['actual_support'])
    groups=np.asarray(q['fixed_groups']);obs=np.asarray(q['current_observed'])
    result=dict(all=G.summary(values,nll),groups={g:G.summary(values,nll,groups==i) for i,g in enumerate(GROUPS)},
        current_observed=G.summary(values,nll,obs),current_unobserved=G.summary(values,nll,~obs),
        unknown_targets_by_step=(np.asarray(q['targets'])<0).sum(axis=0).tolist(),
        query_sha256=G.DATA.digest(q['raw_queries']),rollouts=1000)
    if affected is not None:
        mask=np.zeros(len(values),dtype=bool);mask[affected]=True
        result['affected_only']=G.summary(values,nll,mask)
    if baseline is not None:
        delta=values-baseline
        result['noisy_minus_clean']=dict(columns=G.COLS+['arrival_mean'],**paired_bootstrap(np.column_stack([delta,delta[:,3:6].mean(axis=1)])))
    P.save(folder/'metrics.json',result)
    return result
