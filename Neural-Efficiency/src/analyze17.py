from pathlib import Path
import pandas as pd,numpy as np
from followup import gather,summarize
from cost import read
r=Path('results')
x=gather('e17','negative')
b=read('e14').query('kind=="linear"').copy()
a=pd.concat([x,b],ignore_index=True)
keys=['ds','n','seed','h','lr']
assert x.job.nunique()==576
assert a.groupby(keys)[['shared','idx_hash','source','subset_hash']].nunique().max().max()==1
assert a[a.kind.isin(['linear','frozen'])].groupby(keys).init.nunique().max()==1
assert a[(a.step==0)&a.kind.isin(['none','zero'])].groupby(keys).test.nunique().max()==1
a=a[a.step>0]
pairs=[]
for policy in ('ref','mm','steps'):
    for cap in ([1,2,4,8] if policy!='steps' else [64,512]):
        v=a[a.step==cap] if policy=='steps' else a[a.step*a[policy]<=cap*1e9]
        assert v.job.nunique()==768
        k=['ds','seed','n']
        z=v.sort_values(['val','step','lr','h']).drop_duplicates(k+['kind'])
        for ref,model in [('none','linear'),('none','zero'),('none','frozen'),('frozen','linear')]:
            d=z[z.kind==ref].merge(z[z.kind==model],on=k,suffixes=('_base','_alt'),validate='1:1')
            d['gain']=d.test_base-d.test_alt;d['policy']=policy;d['cap']=cap
            pairs.append(d)
d=pd.concat(pairs)
d.to_csv(r/'e17_pairs.csv.gz',index=False)
s=summarize(d,['policy','ds','kind_base','kind_alt','cap','n'])
s.to_csv(r/'e17_fine.csv',index=False)
u=summarize(d,['policy','ds','kind_base','kind_alt','cap'])
u.to_csv(r/'e17_by_budget.csv',index=False)
w=summarize(d[d.policy=='ref'],['ds','kind_base','kind_alt'])
w.to_csv(r/'e17_effects.csv',index=False)
print(w.round(4).to_string(index=False))
print(u.query('policy=="steps"').pivot(index=['ds','kind_base','kind_alt'],columns='cap',values='mean').round(4))
