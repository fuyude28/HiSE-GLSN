"""Equation-17 state-conditional random walks on frozen shipping graphs.

No neural training and no test-selected walk length. Actual graph transitions,
including their existing trimming, are used, not an X_out approximation.
"""

from __future__ import annotations

import os

from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np

from scipy.sparse import csr_matrix, diags

from scipy.stats import rankdata

from sklearn.metrics import average_precision_score, roc_auc_score

import hige.shared.graph_data as P

import hige.next_port.metrics as G

import hige.link.train_baselines as L

HERE=Path(__file__).resolve().parent

TC=HERE/'shipping_gnn8_clean_mmsi_s20261126'

def graph_load(folder):
    with np.load(Path(folder)/'graph.npz') as f:g={k:f[k].copy() for k in f.files}
    size=len(g['base']);n=int(g['n1'])
    raw=csr_matrix((g['weight'],(g['source'],g['target'])),shape=(size,size))
    raw.sum_duplicates();sums=raw.sum(axis=1).A1
    assert np.all(sums>=0) and np.isfinite(raw.data).all()
    np.testing.assert_allclose(sums[sums>0],1.,atol=1e-9)
    # Explicit common convention: a walker at a dangling state stays there.
    kernel=diags(np.divide(1.,sums,out=np.zeros(size),where=sums>0))@raw+diags((sums==0).astype(float))
    kernel=kernel.tocsr();kernel.sort_indices()
    projection=csr_matrix((np.ones(size),(np.arange(size),g['base'])),shape=(size,n))
    np.testing.assert_allclose(kernel.sum(axis=1).A1,1.,atol=1e-12)
    return g,kernel,projection,dict(dangling_states=int(sum(sums==0)),nodes=size,directed_edges=raw.nnz,
        row_error=float(np.max(abs(kernel.sum(axis=1).A1-1))))

def verify_projection(rep,kernel,projection,g):
    # Independent destination-family summation, without sparse matrix multiply.
    emission=kernel@projection
    for state in np.unique(np.linspace(0,len(g['base'])-1,min(40,len(g['base'])),dtype=int)):
        direct=np.zeros(int(g['n1']))
        a,b=kernel.indptr[state:state+2]
        for target,w in zip(kernel.indices[a:b],kernel.data[a:b]):direct[g['base'][target]]+=w
        np.testing.assert_allclose(direct,emission.getrow(state).toarray()[0],atol=1e-12)
    assert np.allclose(emission.sum(axis=1).A1,1.)
    return emission

def link_metrics(y,scores,positive,negative):
    out=dict(ap=float(average_precision_score(y,scores)),roc_auc=float(roc_auc_score(y,scores)),
        **L.rank_metrics(positive,negative))
    order=np.argsort(-scores,kind='stable');ss=scores[order];yy=y[order]
    end=np.r_[np.flatnonzero(np.diff(ss)),len(ss)-1];tp=np.cumsum(yy)[end]
    ap=np.sum(tp/(end+1)*np.diff(np.r_[0,tp]))/sum(y)
    n1=int(sum(y));n0=len(y)-n1
    auc=(rankdata(scores)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
    assert abs(ap-out['ap'])<1e-12 and abs(auc-out['roc_auc'])<1e-12
    ranks=np.array([1+sum(b>a)+.5*sum(b==a) for a,b in zip(positive,negative)])
    for key,value in dict(mrr=np.mean(1/ranks),hits_at_1=np.mean(ranks<=1),hits_at_5=np.mean(ranks<=5),hits_at_10=np.mean(ranks<=10)).items():
        assert abs(value-out[key])<1e-12
    return out

def evaluate_link(item,g,kernel,projection,out):
    data=np.load(Path(item['source'])/'candidates.npz');n=int(g['n1']);base=g['base']
    held=data['held'] if 'held' in data else np.r_[data['val_pairs'][data['val_y']==1],data['test_pos']]
    assert not L.canon(np.column_stack([base[g['source']],base[g['target']]])) & L.canon(held)
    weights=L.pool_weights(base,g['occupancy'],n)
    q=csr_matrix((weights,(base,np.arange(len(base)))),shape=(n,len(base)))
    # Backward propagation computes all port pairs efficiently; preserve state space.
    future=projection;horizons=[]
    for step in range(3):
        future=(kernel@future).tocsr();scores=(q@future).toarray()
        horizons.append((scores+scores.T)/2)
    # Forward propagation independently checks every column for selected origins.
    idx=np.unique(np.linspace(0,n-1,12,dtype=int));d=q[idx]
    for step in range(3):
        d=d@kernel
        np.testing.assert_allclose((d@projection).toarray(),(q[idx]@power_projection(kernel,projection,step+1)).toarray(),rtol=1e-10,atol=1e-12)
    specs={'mean23':(horizons[1]+horizons[2])/2,**{f'step{i+1}':s for i,s in enumerate(horizons)}}
    saved={};rows=[];k=len(data['test_pos'])
    for score_name,matrix in specs.items():
        assert np.isfinite(matrix).all() and matrix.min()>=0
        test=matrix[tuple(data['test_pairs'].T)];rank=matrix[tuple(data['ranking'].T)];val=matrix[tuple(data['val_pairs'].T)]
        saved.update({score_name+'_test':test,score_name+'_ranking':rank,score_name+'_validation':val})
        rows.append(dict(score=score_name,primary=score_name=='mean23',**link_metrics(data['test_y'],test,test[:k],rank.reshape(k,50)),
            val_ap=float(average_precision_score(data['val_y'],val)),val_auc=float(roc_auc_score(data['val_y'],val)),
            zero_score_fraction=float(np.mean(test==0)),n_test=len(test),n_pos=k,ranking_candidates=51))
    assert np.count_nonzero(saved['step1_test'][:k])==0
    np.savez_compressed(out/'scores.npz',**saved)
    return rows

def power_projection(kernel,projection,h):
    out=projection
    for _ in range(h):out=kernel@out
    return out

def exact_trajectory(kernel,projection,initial,targets,origins):
    n=len(targets);arr=np.zeros((n,3));path=np.zeros((n,3));ret=np.zeros((n,3));top=np.zeros(n);brier=np.zeros(n);nll=np.full(n,np.nan)
    for start in range(0,n,32):
        stop=min(n,start+32);d=initial[start:stop];joint=d.copy()
        for h in range(3):
            d=(d@kernel).tocsr();physical=(d@projection).toarray()
            assert np.allclose(physical.sum(1),1.,atol=1e-10)
            t=targets[start:stop,h];known=t>=0;truth=np.zeros(stop-start)
            truth[known]=physical[np.flatnonzero(known),t[known]];arr[start:stop,h]=truth
            o=origins[start:stop];valid=o>=0;ret[start:stop,h][valid]=physical[np.flatnonzero(valid),o[valid]]
            joint=(joint@kernel).tocsr()
            # Filter each path-prefix distribution to its true physical destination.
            bases=projection.indices
            for row,target in enumerate(t):
                lo,hi=joint.indptr[row:row+2]
                joint.data[lo:hi]*=bases[joint.indices[lo:hi]]==target
            joint.eliminate_zeros();path[start:stop,h]=joint.sum(axis=1).A1
            if h==0:
                top[start:stop]=physical.argmax(1)==t
                brier[start:stop]=1-2*truth+(physical**2).sum(1)
                nll[np.arange(start,stop)[known]]=-np.log(np.maximum(truth[known],1e-12))
    np.testing.assert_allclose(arr[:,0],path[:,0],atol=1e-12)
    assert np.all(path<=arr+1e-10) and np.all(np.diff(path,axis=1)<=1e-10)
    return np.column_stack([path,arr,top,brier,ret[:,1:]]),nll

def evaluate_trajectory(item,g,kernel,projection,rep,out):
    rows=[]
    for subset in ('test','validation'):
        queries=P.read(Path(item['source'])/f'{subset}_queries.json')
        clean=P.read(TC/f'{subset}_queries.json')
        for key in ('histories','targets','mmsi','fixed_groups'):assert queries[key]==clean[key],key
        q=G.initial_matrix(rep,queries,g['occupancy'])
        targets=np.asarray(queries['targets'],dtype=int);origins=np.array([h[-1] for h in queries['histories']])
        values,nll=exact_trajectory(kernel,projection,q,targets,origins)
        # Independent path/arrival implementation already used by paper baseline.
        checkidx=np.unique(np.linspace(0,len(targets)-1,20,dtype=int))
        a,p=P.exact_scores(kernel,q[checkidx],g['base'],targets[checkidx])
        np.testing.assert_allclose(a,values[checkidx,3:6],atol=1e-12)
        np.testing.assert_allclose(p,values[checkidx,:3],atol=1e-12)
        groups=np.array(queries['fixed_groups']);observed=np.array(queries['current_observed'])
        np.savez_compressed(out/f'{subset}_per_vessel.npz',values=values,nll=nll,columns=np.array(G.COLS),
            mmsi=np.array(queries['mmsi']),targets=targets,fixed_groups=groups,actual_support=queries['actual_support'])
        rows.append(dict(subset=subset,**G.summary(values,nll),groups={name:G.summary(values,nll,groups==i) for i,name in enumerate(G.GROUPS)},
            observed_current=G.summary(values,nll,observed),unknown_targets=(targets<0).sum(axis=0).tolist()))
    return rows
