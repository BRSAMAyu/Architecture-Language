"""Shared log-budget measure, no extrapolation through censored observations.
Only thresholds within the same task are matched. Analysis after data collection."""
import pandas as pd,numpy as np
from pathlib import Path
r=Path('results')
d=pd.read_csv(r/'e14_choice.csv.gz').query('mode=="early" and width==0').copy()
d['fraction']=1-d.test/np.log2(np.where(d.ds=='text',27,10))
k=['ds','n','seed','kind','price']
p=d.pivot(index=k,columns='budget',values='fraction').reset_index()
assert len(p)==576
s=[]
for target in [.05,.10,.15,.20,.25]:
    a=p[k].copy()
    ok=p[[1,2,4,8]].to_numpy()>=target
    a['target']=target
    a['rate']=ok.mean(axis=1)
    a['unstable']=(ok[:,:-1]&~ok[:,1:]).any(axis=1)
    for label,b in [('first',ok),('two',ok[:,:-1]&ok[:,1:])]:
        a[label]=np.where(b.any(axis=1),2**b.argmax(axis=1),np.nan)
    s.append(a)
d=pd.concat(s,ignore_index=True)
d.to_csv(r/'e14_success_raw.csv',index=False)
g=d.groupby(['ds','n','kind','price','target']).agg(success=('rate','mean'),unstable=('unstable','sum'),reached=('first','count'),confirmed=('two','count'))
g.to_csv(r/'e14_success.csv')
out=[]
for task in ['both','text','cifar8']:
    for pr in ['mm','ref']:
        a=d[d.price==pr]
        if task!='both':a=a[a.ds==task]
        for label,targets in [('all',[.05,.1,.15,.20,.25]),('low',[.05,.1]),('high',[.20,.25])]:
            x=a[a.target.isin(targets)].groupby(['kind','seed']).rate.mean().unstack()
            rng=np.random.default_rng(611)
            b=rng.integers(0,8,(5000,8))
            ref=x.loc['linear'].values
            for model,w in x.iterrows():
                delta=(w.values-ref)
                lo,hi=np.quantile(delta[b].mean(axis=1),[.025,.975])
                out.append(dict(task=task,price=pr,target=label,kind=model,success=w.mean(),delta=delta.mean(),lo=lo,hi=hi))
o=pd.DataFrame(out)
o.to_csv(r/'e14_success_summary.csv',index=False)
print(o.query('price=="ref" and target=="all"').round(4).to_string(index=False))
print('unstable',d.query('price=="ref"').unstable.mean())
