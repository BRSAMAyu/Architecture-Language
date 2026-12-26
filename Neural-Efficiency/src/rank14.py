"""Three controlled comparisons on the same stored trajectories and a paired multiple-comparison diagnostic."""
from pathlib import Path
import pandas as pd,numpy as np
from cost import read
r=Path('results')
x=read('e14')
k=['ds','n','seed','kind']
a=pd.read_csv(r/'e14_choice.csv.gz').query('price=="ref" and mode=="early" and width==0').copy()
g=a[k+['step','h','lr','job','test','budget']].copy()
g['unit']='billion'
rows=[g]
for b in [16,32,64,128,256,512]:
    y=x[(x.step>0)&(x.step<=b)].sort_values(['val','step','lr','h']).drop_duplicates(k)
    rows.append(y[k+['step','h','lr','job','test']].assign(unit='steps',budget=b))
s=pd.concat(rows)
s.to_csv(r/'e14_budgets.csv',index=False)
i=['ds','n','unit','budget']
z=s.groupby(i+['kind']).test.mean().unstack('kind')
z['winner']=z.idxmin(axis=1)
w=z.drop(columns='winner').drop(columns='linear').min(axis=1)-z.linear
z['lead_linear']=w
z.to_csv(r/'e14_ranks.csv')
print(z.groupby(['unit','winner']).size())
print(z.groupby(['unit','budget']).lead_linear.agg(['min','mean','max']).round(4))
# Re-sample matched seeds jointly across all 24 cells. Quantify common influences, not independent trials.
p=g.pivot(index=['ds','n','budget','seed'],columns='kind',values='test')
X=p.to_numpy().reshape(24,8,6)
idx=list(p.columns)
assert (p.groupby(level=[0,1,2]).size()==8).all()
rng=np.random.default_rng(476)
b=rng.integers(0,8,(5000,8))
a=X[:,b,:].mean(axis=2)
print('linear win count 95pct bootstrap',np.quantile((a.argmin(axis=2)==idx.index('linear')).sum(axis=0),[.025,.975]))
# Fixed budget-cells equal weight within task. For each test, average all 12 conditions for a seed before resampling.
rows=[]
for ds,h in p.groupby(level=0):
    u=h.groupby(level=-1).mean()
    for ref,m in [('linear',j) for j in idx if j!='linear']+[('att1','att4')]:
        e=(u[ref]-u[m]).to_numpy()
        lo,hi=np.quantile(e[b].mean(axis=1),[.025,.975])
        rows.append(dict(ds=ds,ref=ref,model=m,mean=e.mean(),lo=lo,hi=hi))
v=pd.DataFrame(rows)
print(v.round(5))
v.to_csv(r/'e14_seed_mean.csv',index=False)
rows=[]
for width in [0,32,64]:
    for mode in ['early','latest']:
        for b in [16,32,64,128,256,512]:
            z=x[(x.step>0)&(x.step<=b)] if mode=='early' else x[x.step==b]
            if width:z=z[z.h==width]
            w=z.sort_values(['val','step','lr','h']).drop_duplicates(k)
            v=w.groupby(['ds','n','kind']).test.mean().unstack()
            for (ds,n),row in v.iterrows():
                rows.append(dict(width=width,mode=mode,budget=b,ds=ds,n=n,winner=row.idxmin(),**row.to_dict()))
t=pd.DataFrame(rows)
t.to_csv(r/'e14_exposure.csv',index=False)
print(t.groupby(['mode','width']).winner.value_counts().unstack().fillna(0))
print(t.query('mode=="latest" and width==0').groupby('ds').winner.value_counts())
