"""Paired cluster bootstrap; standardize to control for shrinkage of the endpoint."""
import numpy as np,pandas as pd
from pathlib import Path
p=Path('results')
v=pd.read_csv(p/'window_repeats.csv').dropna(subset=['m20_1','m20_2','m20_3'])
x=np.log(v[['m20_1','m20_2','m20_3']].to_numpy())
y=np.log(v[['window42_1','window42_2','window42_3']].to_numpy())
def stats(x):
    # last two axes architect, seed
    w=x.var(-1,ddof=1).mean(-1)
    b=x.mean(-1).var(-1,ddof=1)-w/3
    e=abs((x.sum(-1,keepdims=True)-x)/2-x)
    return dict(sd_within=w**.5,sd_between=b**.5,noise_ratio=(w/b)**.5,rel=b/(b+w),mae=np.exp(np.median(e,axis=(-1,-2))),p90=np.exp(np.quantile(e,.9,axis=(-1,-2))),coverage=(e<=np.log(1.01)).mean(axis=(-1,-2)))
ids=np.random.default_rng(8763).integers(0,len(x),(10000,len(x)))
a,b=stats(x),stats(y);A,B=stats(x[ids]),stats(y[ids])
z=[]
for k in a:
    for op,point,draw in [('single',a[k],A[k]),('window',b[k],B[k]),('delta',b[k]-a[k],B[k]-A[k])]:
        q0,q1=np.quantile(draw,[.025,.975])
        z.append(dict(metric=k,op=op,value=point,lo=q0,hi=q1))
d=pd.DataFrame(z)
d.to_csv(p/'window_uncertainty.csv',index=False)
print(d.query("op=='delta' or metric=='noise_ratio'").round(5))
