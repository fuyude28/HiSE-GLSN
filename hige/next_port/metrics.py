"""Fixed-budget trajectory-coverage and disjoint-MMSI shipping experiments."""

import numpy as np

from scipy.sparse import csr_matrix

import hige.shared.query_digest as DATA

from hige.next_port.history_support import GROUPS, paired_bootstrap

COLS=['path1','path2','path3','arrival1','arrival2','arrival3','top1','brier','return2','return3']

def initial_matrix(rep, queries, occupancy):
    rows=[];cols=[];weights=[]
    active=np.flatnonzero(occupancy>0)
    global_weights=occupancy[active]/occupancy.sum()
    for i,(h,observed) in enumerate(zip(queries['histories'],queries['current_observed'])):
        ids,prob=rep.match(h) if observed else (active,global_weights)
        for j,w in zip(ids,prob):
            if w>0: rows.append(i);cols.append(j);weights.append(w)
    out=csr_matrix((weights,(rows,cols)),shape=(len(queries['histories']),len(rep.base)))
    np.testing.assert_allclose(out.sum(axis=1).A1,1.)
    return out

def summary(values,nll,mask=None):
    if mask is None:mask=np.ones(len(values),dtype=bool)
    if not mask.any():return dict(n=0)
    a=values[mask];l=nll[mask];known=np.isfinite(l)
    return dict(n=len(a),**dict(zip(COLS,a.mean(axis=0).tolist())),
        arrival_mean=float(a[:,3:6].mean()),nll_known=float(l[known].mean()) if known.any() else None,
        nll_known_n=int(known.sum()),nll_all_floor_1e12=float(np.where(known,l,-np.log(1e-12)).mean()))
