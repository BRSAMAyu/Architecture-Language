"""Equal budget and paired sampling, never select by test split."""
import numpy as np,pandas as pd
from pathlib import Path
from followup import gather,summarize
r=Path('results')
x=gather('e14','operators')
old=pd.concat([pd.read_csv(r/('e%d_meta.csv.gz'%k)) for k in (10,11)]).query('n<=40960')
def unique(d):
    return set(map(tuple,d[['ds','n','seed','idx_hash','subset_hash']].drop_duplicates().values))
assert unique(old)==unique(x)
keys=['ds','seed','n','h']
assert x.job.nunique()==1152
assert x.groupby(keys).shared.nunique().max()==1
assert x[x.kind.str.startswith('att')].groupby(keys)[['init','mm','P']].nunique().max().max()==1
assert x.groupby(keys+['lr','kind']).job.nunique().max()==1
x=x[x.step>0].copy()
rows=[]
for price in ('ref','mm'):
    x['spent']=x.step*x[price]
    for budget in [1,2,4,8]:
        z=x[x.spent<=budget*1e9].copy()
        assert z.job.nunique()==1152
        z['fill']=z.spent/(budget*1e9)
        z['available']=z.groupby('job').fill.transform('max')
        for mode in ('early','latest'):
            w=z if mode=='early' else z[z.fill==z.available]
            w=w.sort_values(['val','step','lr','h'])
            for group in ['h','family']:
                k=keys+['kind'] if group=='h' else keys[:-1]+['kind']
                win=w.drop_duplicates(k)
                win=win.assign(budget=budget,price=price,mode=mode,width=win.h if group=='h' else 0)
                rows.append(win)
a=pd.concat(rows)
a.to_csv(r/'e14_choice.csv.gz',index=False)
k=['ds','n','price','mode','width','budget']
b=a.pivot(index=k+['seed'],columns='kind',values='test').reset_index()
out=[]
for ref in ['linear','att1']:
    for model in sorted(a.kind.unique()):
        if ref==model or (ref=='att1' and model!='att4'):continue
        d=b.copy()
        d['gain']=d[ref]-d[model]
        s=summarize(d,k);s['ref_model']=ref;s['model']=model;out.append(s)
u=pd.concat(out)
u.to_csv(r/'e14_contrast.csv',index=False)
m=a.groupby(k+['kind']).agg(risk=('test','mean'),err=('te','mean'),used=('fill','mean'),available=('available','mean'),n64=('h',lambda v:(v==64).sum()),step=('step','median')).reset_index()
m.to_csv(r/'e14_summary.csv',index=False)
print(m.query('price=="ref" and mode=="early" and width==0').pivot(index=['ds','n','budget'],columns='kind',values='risk').round(3))
print(u.query('price=="ref" and mode=="early" and width==0 and ref_model=="att1"')[['ds','n','budget','mean','lo','hi']].round(4))
