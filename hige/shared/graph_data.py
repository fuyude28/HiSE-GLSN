"""Xu-style last-three-port holdout; Li endpoint and Xu path probabilities.

Direct transition models and a context-conditioned DiSE extension. This is not
binary new-edge prediction. Test suffixes never enter fitting or rollout.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import hashlib

import json

import os

from pathlib import Path

import pickle

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np

import hige.shared.graph_sampling as D

ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / 'experiments/glsn_hisn/paper_shipping_last3_r20_t070'

CFG = dict(holdout=3, max_order=5, min_support=1, threshold=.7, max_rank=20,
           smoothing=True, trim=.05, nmf_trials=10, nmf_seed=42,
           epochs=10, learners=4, fanout=64, batch=64, lr=.01, dropout=.4,
           inference_draws=5, rollout_draws=1000, seed=42000)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + '.tmp')
    stage.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    stage.replace(path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

class FrozenGraphUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('run_paper_shipping_prediction', 'Representation'):
            return Representation
        return super().find_class(module, name)


def unpack(path):
    with Path(path).open('rb') as stream:
        return FrozenGraphUnpickler(stream).load()

class Representation:
    """History to state distribution, emissions, and a stochastic state kernel."""
    def __init__(self, kind, nports):
        self.kind=kind;self.nports=nports
        self.base=list(range(nports))
        self.contexts={};self.fallback={p:([p],[1.]) for p in range(nports)}
        self.histories=[(p,) for p in range(nports)]
        self.ids={h:i for i,h in enumerate(self.histories)}
        self.emissions={}

    def add_state(self, port, history=None):
        idx=len(self.base);self.base.append(port)
        self.histories.append(history)
        if history is not None:self.ids[history]=idx
        return idx

    def match(self, history):
        if self.kind=='HON_Xu':
            for size in range(min(len(history),CFG['max_order']),0,-1):
                key=tuple(history[-size:])
                if key in self.ids:return ([self.ids[key]],[1.])
        if self.kind in ('M2','HiSN') and len(history)>=2:
            pair=tuple(history[-2:])
            if pair in self.contexts:return self.contexts[pair]
        return self.fallback[history[-1]]

    def lift(self, state, physical):
        current=self.base[state]
        if self.kind=='HON_Xu':
            return self.match((*self.histories[state],int(physical)))
        return self.match((current,int(physical)))

def exact_scores(kernel, initial, base, targets, chunk=32):
    """Compute marginal arrival and joint-prefix probabilities independently."""
    count=len(targets);arrival=np.zeros((count,3));path=np.zeros_like(arrival)
    for start in range(0,count,chunk):
        stop=min(start+chunk,count);dist=initial[start:stop];joint=dist.copy()
        for k in range(3):
            dist=dist @ kernel
            joint=joint @ kernel
            for j,t in enumerate(targets[start:stop,k]):
                if t<0:
                    joint.data[joint.indptr[j]:joint.indptr[j+1]]=0
                    continue
                lo,hi=dist.indptr[j:j+2]
                arrival[start+j,k]=dist.data[lo:hi][base[dist.indices[lo:hi]]==t].sum()
                lo,hi=joint.indptr[j:j+2]
                joint.data[lo:hi]*=base[joint.indices[lo:hi]]==t
                path[start+j,k]=joint.data[lo:hi].sum()
            joint.eliminate_zeros()
    return arrival,path

def grouped_categorical(groups, cdfs, values, random):
    """Draw one item per group ID; no N-by-vocabulary temporary matrix."""
    order=np.argsort(groups,kind='stable')
    sorted_groups=groups[order]
    cuts=np.r_[0,1+np.flatnonzero(np.diff(sorted_groups)),len(groups)]
    out=np.empty(len(groups),dtype=np.int64)
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        indices=order[lo:hi];key=int(sorted_groups[lo])
        sampled=np.searchsorted(cdfs[key],random[indices],side='right')
        out[indices]=sampled if values is None else np.asarray(values[key])[sampled]
    return out

def lifting_tables(rep):
    n=rep.nports
    if rep.kind=='HON_Xu':
        suffixes=defaultdict(list)
        for history,state in rep.ids.items():
            if len(history)>1:suffixes[history[:-1]].append((history[-1],state))
        table=np.tile(np.arange(n,dtype=np.int32),(len(rep.base),1))
        for state,h in enumerate(rep.histories):
            for length in range(1,min(len(h),CFG['max_order']-1)+1):
                for port,target in suffixes.get(h[-length:],[]):table[state,port]=target
        return table,None,None
    # HiSN/M2 transition lifting depends on current physical port and next port.
    table=np.tile(np.arange(n,dtype=np.int32),(n,1))
    mixtures=[rep.fallback[p] for p in range(n)]
    for (previous,current),distribution in rep.contexts.items():
        table[previous,current]=len(mixtures);mixtures.append(distribution)
    values=[s for s,_ in mixtures];cdfs=[np.cumsum(w) for _,w in mixtures]
    for cdf in cdfs:cdf[-1]=1.
    return table,cdfs,values

def simulate_dise(rep, initial, probabilities, draws, seed):
    """Forecast all three steps without receiving any test targets."""
    rng=np.random.default_rng(seed)
    cdf=np.cumsum(probabilities,dtype=np.float64,axis=1);cdf[:,-1]=1.
    lift,lift_cdfs,lift_values=lifting_tables(rep)
    base=np.asarray(rep.base)
    predicted=np.empty((initial.shape[0],draws,3),dtype=np.int32)
    initial_cdf=[np.cumsum(initial.data[a:b]) for a,b in zip(initial.indptr[:-1],initial.indptr[1:])]
    initial_values=[initial.indices[a:b] for a,b in zip(initial.indptr[:-1],initial.indptr[1:])]
    for row in initial_cdf:row[-1]=1.
    for start in range(0,initial.shape[0],64):
        stop=min(start+64,initial.shape[0]);owners=np.repeat(np.arange(start,stop),draws)
        states=grouped_categorical(owners,initial_cdf,initial_values,rng.random(len(owners)))
        for k in range(3):
            physical=grouped_categorical(states,cdf,None,rng.random(len(states)))
            predicted[start:stop,:,k]=physical.reshape(stop-start,draws)
            if k<2:
                if rep.kind=='HON_Xu':states=lift[states,physical]
                else:
                    groups=lift[base[states],physical]
                    states=grouped_categorical(groups,lift_cdfs,lift_values,rng.random(len(states)))
        if start%512==0:print('ROLLOUT',rep.kind,stop,initial.shape[0],flush=True)
    return predicted

def exact_dise_paths(rep, initial, probabilities, targets):
    result=np.zeros((len(targets),3))
    for i,row in enumerate(targets):
        lo,hi=initial.indptr[i:i+2]
        state_mass=dict(zip(initial.indices[lo:hi],initial.data[lo:hi]))
        for k,target in enumerate(row):
            if target<0:break
            new=defaultdict(float)
            for state,mass in state_mass.items():
                prob=mass*float(probabilities[state,target])
                states,weights=rep.lift(state,target)
                for s,w in zip(states,weights):new[s]+=prob*w
            result[i,k]=sum(new.values());state_mass=new
    return result
