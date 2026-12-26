"""Predict risk contrast on withheld domains, allowing train-only gradient probes."""
import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.stats import spearmanr
root=Path('results')
A=[]
for f in sorted(Path('data/e12').glob('*.json')):
    d=json.loads(f.read_text());ds,n,h,L,seed=d['config']
    v=pd.DataFrame(d['rep'],columns='i mode res dot norm ratio entropy'.split())
    v['cos']=v['dot']/v['norm'].clip(lower=1e-20)
    v['ratio']=np.log(v['ratio'].clip(lower=1e-16));v['norm']=np.log(v['norm'].clip(lower=1e-16))
    row=dict(ds=ds,n=n,h=h,L=L,seed=seed,d=d['d'],classes=d['c'])
    for mode,g in v.groupby('mode'):
        diff=g.groupby('res')[['norm','ratio','entropy','cos']].mean().diff().iloc[-1]
        row.update({mode+'_'+k:w for k,w in diff.items()})
    A.append(row)
assert len(A)==864,len(A)
features=pd.DataFrame(A)
features.to_csv(root/'initial_features.csv',index=False)
datasets=[]
for study in ['e02','e05','e08','e10','e11']:
    a=pd.read_csv(root/(study+'_stop_pairs.csv.gz'))
    if study in ('e10','e11'):a['ds']=a.ds.replace({'text':'wt'})
    datasets.append(a[['ds','n','h','L','seed','opt','method','gain']])
keys=['ds','n','h','L','seed']
targets=pd.concat(datasets,ignore_index=True)
assert not targets.duplicated(keys+['method','opt']).any()
d=features.merge(targets,on=keys,validate='1:m')
assert len(d)==864*6
d['domain']=d.ds.replace({'fashion':'image','cifar8':'image','optdigits':'image','wt':'text'})
out=[]
for method,g in d.groupby('method'):
    g=g.reset_index(drop=True)
    y=g.gain.to_numpy()
    base=np.c_[np.log(g.L),np.log(g.h),np.log(g.n),np.log(g.d),np.log(g.classes),g.opt=='momentum']
    synthetic=g.filter(regex='^synthetic_').values
    real=g.filter(regex='^real_').values
    scramble=g.filter(regex='^scramble_').values
    for kind,arr in [('structure',base),('synthetic',np.c_[base,synthetic]),('train_only',np.c_[base,synthetic,real,real-scramble])]:
        for domain in sorted(g.domain.unique()):
            te=(g.domain==domain).to_numpy();tr=~te
            st=arr[tr].std(0);st[st<1e-5]=1
            x=(arr-arr[tr].mean(0))/st
            # One fixed regularization setting across all regimes. No post-holdout fit.
            coef=np.linalg.solve(x[tr].T@x[tr]+np.eye(x.shape[1])*(.1*tr.sum()),x[tr].T@(y[tr]-y[tr].mean()))
            pred=y[tr].mean()+x[te]@coef
            a=g[te][keys+['opt','gain']].copy();a['pred']=pred;a['domain']=domain;a['kind']=kind;a['method']=method;out.append(a)
o=pd.concat(out)
o.to_csv(root/'initial_predictions.csv.gz',index=False)
o=o.groupby(['domain','kind','method','ds','n','h','L','opt'])[['gain','pred']].mean().reset_index()
summ=[]
for (domain,kind,m),g in o.groupby(['domain','kind','method']):
    summ.append(dict(domain=domain,features=kind,method=m,n=len(g),MAE=(g.gain-g.pred).abs().mean(),direction=(g.gain*g.pred>0).mean(),rho=spearmanr(g.gain,g.pred).statistic))
s=pd.DataFrame(summ)
print(s.pivot(index=['method','domain'],columns='features',values='MAE').round(4))
s.to_csv(root/'initial_metrics.csv',index=False)
