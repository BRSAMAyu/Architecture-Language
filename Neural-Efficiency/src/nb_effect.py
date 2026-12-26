"""Matched comparisons, not cross-schedule trajectories."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
root=Path('data/nb101')
a=np.load(root/'full.npz')
d=pd.read_csv(root/'counts.csv.gz')
assert (d.key==a['keys'].astype(str)).all() and d.valid.all() and (a['rep']==3).all()
ep=a['epochs'];F=d.mat.to_numpy()[:,None]*((ep*40000//256)*256)
Y=100*(1-a['score'][:,:,:,2,2].astype(float))
report=[]
for k,e in enumerate(ep):
 x=Y[:,k,:]
 report.append(dict(epochs=e,steps=e*40000//256,median=np.median(x.mean(1)),bad=(x>80).sum(),over20=(x.mean(1)>20).sum(),minF=F[:,k].min(),medF=np.median(F[:,k]),maxF=F[:,k].max()))
pd.DataFrame(report).to_csv('results/nb_budget.csv',index=False)
assert not d.groupby('menu')[['p','mac','mat']].nunique().gt(1).any().any()
assert not d.groupby('strict').menu.nunique().gt(1).any()
rng=np.random.default_rng(247)
out=[];panels=[]
for s in ['menu','strict']:
 for col,other in [('depth','paths'),('paths','depth')]:
  for fixed in [False,True]:
   cols=[s]+([other] if fixed else [])
   code=d.groupby(cols).ngroup().to_numpy();n=code.max()+1
   x=d[col].to_numpy()
   lo=np.full(n,1000);hi=np.full(n,-1)
   np.minimum.at(lo,code,x);np.maximum.at(hi,code,x)
   ids=np.flatnonzero(hi>lo)
   if not len(ids):continue
   def contrast(z):
    def avg(val):
     take=x==val[code]
     freq=np.bincount(code[take])
     return np.stack([np.bincount(code[take],weights=v[take])/freq for v in z.T],1)[ids],freq[ids]
    l,nl=avg(lo);h,nh=avg(hi)
    return l-h,nl,nh
   gain,nl,nh=contrast(Y.mean(2))
   robust,*_=contrast(np.median(Y,axis=2))
   keys=d[cols].drop_duplicates().sort_values(cols).iloc[ids].reset_index(drop=True)
   keys['op']=col;keys['hold']=other if fixed else 'none';keys['set']=s
   keys['nlow']=nl;keys['nhigh']=nh;keys['low']=lo[ids];keys['high']=hi[ids]
   for k,e in enumerate(ep):keys['gain'+str(e)]=gain[:,k]
   panels.append(keys)
   # Resample whole menu, even if there are several fixed path or depth levels.
   group=pd.factorize(keys[s])[0];ng=group.max()+1
   values=np.c_[gain,gain[:,3]-gain[:,0]]
   total=np.stack([np.bincount(group,weights=u) for u in values.T],1)
   ns=np.bincount(group)
   boot=[]
   for j in range(40):
    r=rng.integers(0,ng,(50,ng))
    boot.append(total[r].sum(1)/ns[r].sum(1)[:,None])
   ci=np.quantile(np.concatenate(boot),[.025,.975],axis=0)
   for i,e in enumerate([*ep,'108-4']):
    v=values[:,i]
    out.append(dict(group=s,feature=col,hold=other if fixed else 'none',epoch=e,n=len(ids),clusters=ng,graphs=sum(nl+nh),gain=v.mean(),lo=ci[0,i],hi=ci[1,i],robust=robust[:,i].mean() if i<4 else np.nan,median=np.median(v),fraction_positive=(v>0).mean()))
pd.concat(panels).to_csv('results/nb_groups.csv.gz',index=False)
z=pd.DataFrame(out);z.to_csv('results/nb_effects.csv',index=False)
print(pd.DataFrame(report).round(2).to_string(index=False))
print(z[z.epoch.isin([4,108])].round(3).to_string(index=False))
