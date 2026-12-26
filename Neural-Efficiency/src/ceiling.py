"""Oracle in-sample limits for a single constant across seeds of identical models.
Only an individual observed first-hit cost, not its expectation. """
import pandas as pd,numpy as np
from pathlib import Path
R=Path('results')
x=pd.read_csv(R/'w512_panel.csv')
rows=[]
for col in ['first','confirm']:
    for k in (4,3.5,3,2.5,2):
        for name,h in x.groupby('model'):
            v=np.sort(h[col+str(k)].dropna().to_numpy())
            if len(v)!=3:continue
            rows.append(dict(model=name,kind=col,t=k,worst_lower=np.sqrt(v.max()/v.min()),max_hits=max(sum(v[(v>=q)]<=q*1.01**2) for q in v),best_geom=np.exp(np.abs(np.log(v/np.median(v))).mean())))
u=pd.DataFrame(rows)
u.to_csv(R/'seed_ceiling.csv',index=False)
print(u.groupby(['kind','t']).agg(n=('model','size'),coverage=('max_hits',lambda x:x.mean()/3),perfect=('max_hits',lambda x:(x==3).sum()),lower=('worst_lower','median')))
# repeated within LR-compatible and scale-compatible training: no merging across partitions.
d=pd.concat([pd.read_csv(f) for f in Path('data/atg').glob('run*/*curves.csv')],ignore_index=True)
plan=pd.concat([pd.read_csv(f) for f in Path('data/atg/server_8h_v02').glob('matrix*.csv')],ignore_index=True)
d=d[d.task=='W512'].merge(plan[['job','scale','cap_F','exposure_cap']],on='job',validate='m:1')
d=d[(d.scale=='base')&(d.exposure_cap==33554432)&(d.step>0)]
out=[]
for job,g in d.sort_values('step').groupby('job'):
    s=g.iloc[0]
    for c in [1e13,2e13,4e13,1e14]:
        if c<g.actual_f.min() or c>g.actual_f.max():continue
        out.append(dict(job=job,seed=s.seed,model=s.model,lr=s.lr,c=c,loss=np.interp(np.log(c),np.log(g.actual_f),g.nll_bits)))
y=pd.DataFrame(out)
assert not y.duplicated(['model','seed','lr','c']).any()
y.to_csv(R/'w512_rates.csv',index=False)
z=y[y.model.isin(['LSTM','Transformer-4H'])].pivot(index=['seed','lr','c'],columns='model',values='loss').dropna().reset_index()
z['gap']=z['Transformer-4H']-z.LSTM
z.to_csv(R/'w512_rate_pairs.csv',index=False)
print(z.groupby(['c','lr']).gap.agg(['size','mean','min','max']).round(3))
