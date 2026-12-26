import pandas as pd,numpy as np
from itertools import combinations
d=pd.read_csv('data/lc_trials.csv.gz')
d['learner']=d.learner.str.split('.').str[-1]
d=d[d.inner_seed<5]
rows=[]
for n in [32,128,512,2048,8192]:
 z=d[d.size_train==n].pivot(index=['openmlid','outer_seed','inner_seed'],columns='learner',values='score_test')
 m=z.groupby(level=0).mean().where(z.groupby(level=0).count()==25)
 for i,j in combinations(m.columns,2):
  g=(m[i]-m[j]).dropna()
  if len(g)<12:continue
  a=(z[i]-z[j]).groupby(level=[0,1]).mean().unstack().loc[g.index]
  for margin in [0,.01,.05]:
   wins=np.sign(g.where(g.abs()>margin+1e-9,0))
   total=wins.sum()
   # estimate rank by other tasks without seeing results on test task
   keep=wins!=0
   if not keep.sum():continue
   stable=(np.sign(a).mul(np.sign(g),axis=0)>0).all(axis=1)
   rows.append([n,i,j,margin,len(g),keep.sum(),sum(wins>0),sum(wins<0),max(sum(wins>0),sum(wins<0))/keep.sum(),(.5+.5*np.sign(total-wins)*wins)[keep].mean(),stable[keep].mean(),g.mean(),g.std()])
v=pd.DataFrame(rows,columns='n A B margin tasks distinct wins losses ceiling loo stable mean_gap sd'.split())
v.to_csv('results/classic.csv',index=False)
print(v.groupby(['n','margin']).agg(pairs=('A','size'),tasks=('distinct','sum'),best=('ceiling','mean'),transfer=('loo','mean'),stable=('stable','mean')).round(4))
# Multiple public weights per identical base, fixed resolution, crop, interpolation and parameters
t=pd.read_csv('data/timm.csv.gz')
t=t[t['match']&t.top1.notna()]
w=t.groupby(['suite','base','img_size','param_count','infer_gmacs','crop_pct','interpolation']).top1.agg(['min','max','size']).reset_index()
w=w[w['size']>=2].copy();w['range']=w['max']-w['min'];w.to_csv('results/checkpoints.csv',index=False)
print(w.groupby('suite').range.agg(['median','mean','size']))
print(w[w.suite=='results-imagenet'].range.gt(1).mean())
# domain transfer across same model set, paired rankings
p=t.pivot_table(index=['model','img_size'],columns='suite',values='top1')
p=p[['results-imagenet','results-imagenetv2-matched-frequency','results-sketch','results-imagenet-r','results-imagenet-a']].dropna()
i,j=np.triu_indices(len(p),1);r=p.values[i]-p.values[j]
arr=[]
for margin in [0,1,3]:
 h=r[(abs(r)>margin+1e-7).all(axis=1)]
 arr.append([len(p),margin,len(h),(abs(np.sign(h).sum(axis=1))==5).mean(),(.5+abs(np.sign(h).mean(axis=1))/2).mean()])
a=pd.DataFrame(arr,columns='models margin pairs consistent upper'.split());print(a);a.to_csv('results/timm_rank.csv',index=False)
# Where variation across domains survives the same training-set resampling test
from scipy.stats import rankdata
rng=np.random.default_rng(103)
matrix=[]
for n in [32,128,512,2048,8192]:
 h=d[d.size_train==n].groupby(['openmlid','outer_seed','learner']).score_test.agg(['mean','size'])
 m=h['mean'].where(h['size']==5).unstack().sort_index()
 ids=m.index.get_level_values(0).unique()
 a=m.reindex(pd.MultiIndex.from_product([ids,range(5)])).values.reshape(len(ids),5,-1)
 ix,jx=np.triu_indices(len(m.columns),1)
 diff=a[:,:,ix]-a[:,:,jx]
 for threshold in [0,.01]:
  wins=(diff>threshold+1e-9).all(axis=1);loss=(diff<-threshold-1e-9).all(axis=1)
  valid=(wins.sum(axis=0)+loss.sum(axis=0))>=12
  def summarize(weights):
   w=weights@wins[:,valid].astype(float);l=weights@loss[:,valid].astype(float)
   return np.nanmean(np.maximum(w,l)/np.where(w+l>0,w+l,np.nan),axis=1)
  est=summarize(np.ones((1,len(ids))))[0]
  ci=np.quantile(summarize(rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=1000)),[.025,.975])
  matrix.append([n,threshold,valid.sum(),int(((wins.sum(0)>0)&(loss.sum(0)>0)&valid).sum()),est,*ci])
z=pd.DataFrame(matrix,columns='n margin pairs both_directions ceiling q025 q975'.split())
print(z.round(4));z.to_csv('results/stable.csv',index=False)
