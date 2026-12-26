"""Symmetric finite-difference accounting on common byte-exposure support."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path('results')
p=pd.read_csv(R/'w512_panel.csv')
d=pd.concat([pd.read_csv(f) for f in Path('data/atg').glob('run*/*curves.csv')],ignore_index=True)
d=d[d.job.isin(p.job)&(d.step>0)].sort_values('step')
curves={j:g for j,g in d.groupby('job')}
def loss(job,b,method):
    a=curves[job]
    x=a.exposure.to_numpy()
    assert x.min()<=b<=x.max(),(x.min(),b,x.max())
    k=np.searchsorted(x,b,'right')-1
    if method=='grid':return a.nll_bits.iloc[k]
    return np.interp(np.log(b),np.log(x),a.nll_bits)
rows=[]
for seed,a in p.groupby('seed'):
    for ref in a.itertuples():
        for q in a.itertuples():
            if ref.job==q.job:continue
            for C in (1e13,2e13,4e13):
                u=C/ref.cost_per_byte;v=C/q.cost_per_byte
                for method in ['interp','grid']:
                    x=loss(ref.job,u,method);y=loss(ref.job,v,method)
                    z=loss(q.job,u,method);w=loss(q.job,v,method)
                    effect=((x-z)+(y-w))*.5
                    price=((x-y)+(z-w))*.5
                    assert abs(x-w-effect-price)<1e-9
                    rows.append(dict(ref=ref.model,model=q.model,C=C,seed=seed,method=method,bytes_ref=u,bytes_model=v,ref_risk=x,risk=w,net=x-w,at_fixed_bytes=effect,from_price=price))
x=pd.DataFrame(rows)
x.to_csv(R/'w512_decomposition.csv.gz',index=False)
y=x.groupby(['ref','model','C','method']).agg(net=('net','mean'),at_fixed_bytes=('at_fixed_bytes','mean'),from_price=('from_price','mean'),positive=('net',lambda a:(a>0).sum()),least=('net','min'),most=('net','max')).reset_index()
y.to_csv(R/'w512_components.csv',index=False)
print(y.query('ref=="Transformer-4H" and C==4e13 and method=="interp"')[['model','net','at_fixed_bytes','from_price','positive']].round(4).to_string(index=False))
print(y.query('ref=="TCN" and model=="Mamba-2"').round(4))
for (C,m),v in y[y.ref<y.model].groupby(['C','method']):
    print(C,m,len(v),(v.net*v.at_fixed_bytes<0).sum(),(v.at_fixed_bytes*v.from_price<0).sum())
