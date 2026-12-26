"""Check sensitivity to stricter sustained first passage and tied estimands."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path('results')
a=np.load('data/nds100.npz')['error_pct']
i=pd.read_csv('data/nds_index.csv.gz',usecols=['job','row']).set_index('job').row
p=pd.read_csv(R/'nds_pairs.csv.gz')
X=a[i.loc[p.job_p]];Y=a[i.loc[p.job_r]]
def first(x,t,m):
    mask=np.lib.stride_tricks.sliding_window_view(x,m,axis=1).max(-1)<=t
    return np.where(mask.any(1),mask.argmax(1)+1,np.nan)
rows=[]
for t in [10,20,30]:
    for m in [1,2,4]:
        f=first(X,t,m);g=first(Y,t,m)
        for name,sel in [('all',p.blocks_p>0),('shallow',p.blocks_p<=9),('mid',p.blocks_p.between(10,19)),('deep',p.blocks_p>=20)]:
            v=np.array((f/g/p.cost_ratio)[sel])
            delay=((f+m-1)/(g+m-1)/p.cost_ratio)[sel]
            full=((f/g/p.cost_ratio)[sel&(p.factor_10.notna())])
            rows.append(dict(t=t,required=m,depth=name,n=sum(sel),reached=np.isfinite(v).sum(),ratio=np.nanmedian(v),delay_ratio=np.nanmedian(delay),hard_overlap=np.nanmedian(full),fraction_min=np.sum(v>1)/len(v),fraction_max=1-np.sum(v<=1)/len(v)))
z=pd.DataFrame(rows)
print(z[(z.depth=='all')|(z.t.eq(20)&z.required.eq(2))].round(3).to_string(index=False))
z.to_csv(R/'threshold_sensitivity.csv',index=False)
