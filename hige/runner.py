"""Run the unchanged paper trainers using frozen 120-vessel inputs."""
from pathlib import Path
import os,sys,subprocess

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import hige.link.train_hige as H
import hige.next_port.ensemble as R
P,L,T=H.P,H.L,H.T
D=Path(__file__).resolve().parents[1]
src=D/'data'
out=D/'work'
lp=out/'link'
tc=out/'next'
r2=out/'hige'
v='HiSN_smooth'
R.SOURCE=src/'next_port'
R.ROOT=r2
T.ROOT=tc
L.ROOT=H.LINK=H.ROOT=lp
H.runfolder=lambda job:lp/'runs'/job['graph']/job['model']
def link(dst,source):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():dst.symlink_to(source)
    assert dst.resolve()==source.resolve()
def init():
    for f,h in P.read(D/'files.json').items():assert P.sha(D/f)==h,f
    a=R.SOURCE;b=src/'link_prediction'
    ma=P.read(a/'protocol.json');mb=P.read(b/'protocol.json')
    for d,config in [(a,ma),(b,mb)]:
        assert P.sha(d/'split.pkl')==config['split']
        for g in config['graphs']:
            gd=d/'graphs'/('FON_raw' if g['model']=='FON' else v)
            assert P.sha(gd/'graph.npz')==g['graph_sha256']
    mem=P.read(a/'membership.json')
    assert [len(mem[k]) for k in ('training','validation','test')]==[80,20,20] and len(set().union(*map(set,mem.values())))==120
    assert P.unpack(a/'split.pkl')['mmsi']==mem['training']
    for key in ('validation','test'):
        p=a/f'{key}_queries.json'
        assert P.read(p)['mmsi']==mem[key] and P.sha(p)==ma['candidates'][key]
        link(tc/p.name,p)
    link(tc/'graphs',a/'graphs');link(tc/'split.pkl',a/'split.pkl')
    L.frozen(tc/'protocol.json',dict(settings=T.CFG,source_hashes={p.name:P.sha(p) for p in T.source_files()},
        split_sha256=ma['split'],graph_hashes={g:P.sha(a/'graphs'/g/'graph.npz') for g in T.VARIANTS},
        test_sha256=ma['candidates']['test'],validation_sha256=ma['candidates']['validation']))
    for seed in R.SEEDS:
        d=r2/f'seed_{seed}'/'outer'/v
        link(d/'split.pkl',a/'split.pkl');link(d/'HiSN',a/'graphs'/v)
        L.frozen(d.parents[1]/'frozen_selection.json',{v:dict(objective='arrival_123',epochs_by_objective={'arrival_123':[15]*4})})
    link(lp/'graphs/FON',b/'graphs/FON_raw');link(lp/'graphs/HiSN',b/'graphs'/v)
    link(lp/'candidates.npz',b/'candidates.npz')
    assert P.sha(b/'candidates.npz')==mb['candidates']
    z=np.load(b/'candidates.npz')
    assert len(z['test_y'])==200 and len(z['test_pos'])==100 and len(z['ranking'])==5000
    held=set(tuple(sorted(p)) for sub in ['test','val'] for p in z[sub+'_pairs'][z[sub+'_y']==1])
    for g in ('HiSN','FON'):
        x=np.load(lp/'graphs'/g/'graph.npz')
        assert not {tuple(sorted(pair)) for pair in zip(x['base'][x['source']],x['base'][x['target']])}&held
    L.frozen(lp/'protocol.json',dict(settings=L.CFG,graph_config=L.GRAPH_CFG,candidate_sha256=mb['candidates'],
        source_sha256={p.relative_to(D).as_posix():P.sha(p) for p in L.source_files()},hige=H.CFG))
    L.verify_inputs();T.verify()
    print("120: input and graph checks passed")
def lp_config():
    return dict(id='link__120__HiSN__DiSE',graph='HiSN',model='DiSE',graph_folder=str(lp/'graphs/HiSN'),graph_sha256=P.sha(lp/'graphs/HiSN/graph.npz'),candidate_sha256=P.sha(lp/'candidates.npz'))
def worker(action,model,i):
    if action=='next':
        R.ROOT=r2
        R.worker(int(model),v,i)
    elif action=='baseline':T.train('FON_raw',model,i)
    else:
        job=lp_config()
        if model=='DiSE':
            assert P.sha(Path(job['graph_folder'])/'graph.npz')==job['graph_sha256']
            H.train_dise(job,i)
        else:
            if model in H.MODELS:L.ShippingEncoder=H.E.ShippingEncoder
            (lp/'runs/FON'/model/'saint_norm').mkdir(parents=True,exist_ok=True)
            L.train('FON',model)
def launch(action,model,gpu):
    def one(i):
        with (out/f'{action}_{model}_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','hige.runner','worker',action,model,str(i)],
              env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(one,range(4 if action in ('next','baseline') or model=='DiSE' else 1)))
    if action=='next':
        R.ROOT=r2
        R.evaluate(int(model),v)
    elif action=='baseline':T.evaluate('FON_raw',model)
    elif model=='DiSE':
        job=lp_config()
        H.evaluate_dise(job)
    print('FINISHED',action,model,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='init':init()
    elif sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    elif sys.argv[1]=='fon':
        for m in T.MODELS:launch('link',m,sys.argv[2])
    elif sys.argv[1]=='baselines':
        for m in sys.argv[3:]:launch('baseline',m,sys.argv[2])
    else:launch(*sys.argv[1:4])
