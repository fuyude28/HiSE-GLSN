"""Independent audit of the quoted historical DiSE/HiSN row."""

import csv,json,hashlib,math,statistics,sys

import numpy as np

def ap_auc(labels,scores):
    order=np.argsort(-scores,kind='stable');y=labels[order];p=scores[order]
    ends=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]
    tp=np.cumsum(y)[ends];precision=tp/(ends+1);recall=tp/y.sum()
    ap=math.fsum(precision*np.diff(np.r_[0.,recall]))
    order=np.argsort(scores,kind='stable');s=scores[order];y=labels[order]
    cuts=np.r_[0,np.flatnonzero(np.diff(s))+1,len(s)];rank_sum=0.
    for a,b in zip(cuts[:-1],cuts[1:]):rank_sum+=y[a:b].sum()*(a+1+b)/2
    npos=labels.sum();nneg=len(labels)-npos
    return ap,(rank_sum-npos*(npos+1)/2)/(npos*nneg)
