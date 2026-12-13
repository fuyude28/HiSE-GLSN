"""R2 fixed-MMSI-split paired neural seeds, reusing frozen directed weighted graphs."""

import os

for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'

import argparse,json,sys,time,subprocess,traceback,fcntl

import numpy as np

import hige.link.train_hige as H

import hige.next_port.train_hige as S

import hige.next_port.scoring as N

P=H.P;ROOT=H.ROOT/'r2_three_seeds';SEEDS=(42000,43000,44000)

SOURCE=H.HERE/'shipping_adaptive_fusion_mmsi_s20261126'

def configure(seed):
    S.ROOT=ROOT/f'seed_{seed}'
    S.SETTINGS.update(max_epochs=15,warmup_epochs=5,seed=seed,state_neighbor_draws=5)
    S.kind_for=lambda v:'FON' if v=='FON_raw' else 'HiSN'

def worker(seed,v,i):
    configure(seed);S.train('outer',v,'arrival_123',i)

def evaluate(seed,v):
    dest=ROOT/f'seed_{seed}'/'outer'/v;run=dest/'arrival_123'
    gd=dest/('FON' if v=='FON_raw' else 'HiSN')
    rep=P.unpack(gd/'representation.pkl');mass=np.load(gd/'graph.npz')['occupancy']
    prob=None
    for i in range(4):
        meta=P.read(run/f'learner_{i}_selection.json');assert meta['selected_epoch']==15
        assert [r['objective'] for r in meta['history']]==['mixture_ce']*5+['arrival_123']*10
        assert P.sha(run/f'learner_{i}.pt')==meta['checkpoint_sha256']
        p=np.load(run/f'learner_{i}_probabilities.npy').astype(np.float64)
        if prob is None:prob=np.zeros_like(p)
        prob+=p
    prob/=4;prob/=prob.sum(1,keepdims=True)
    np.save(dest/'ensemble_state_probabilities.npy',prob.astype(np.float32))
    for subset in ('validation','test'):
        q=P.read(SOURCE/f'{subset}_queries.json');values,nll=N.predict((rep,mass,prob),q)
        N.save_result(dest/'evaluation'/subset,q,values,nll)
    P.save(dest/'complete.json',dict(seed=seed,variant=v,completed=True,time=time.time()))
