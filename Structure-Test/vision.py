import pandas as pd,numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import spearmanr
n=pd.read_csv('data/nb201.csv.gz')
t=n.query('task!="cifar10-valid" and zero==0 and n1+n3>0')
y=t.pivot(index='id',columns='task',values='acc').sort_index()
x=t[t.task=='cifar10'].set_index('id').loc[y.index]
assert len(x)==4032 and x.bag.nunique()==77
for k in ['MFLOPs','params_M']:assert t.groupby(['task','bag'])[k].nunique().max()==1
i,j=np.hstack([np.array([u[a],u[b]]) for u in x.groupby('bag').indices.values() for a,b in [np.triu_indices(len(u),1)]])
delta=y.values[i]-y.values[j]
rows=[]
for margin in [0,.25,.5,1,2]:
 keep=(abs(delta)>margin+1e-6).all(axis=1)
 agreement=(np.abs(np.sign(delta[keep]).sum(axis=1))==3).mean()
 rows.append([margin,keep.sum(),agreement,1-(1-agreement)/3])
o=pd.DataFrame(rows,columns='margin_pp n unanimous observed_upper'.split());print(o);o.to_csv('results/task_bound.csv',index=False)
desc=['no_conv_paths','paths3','deepest','shortest','sumdepth','direct_skip','spatial_depth']
b=x[['n1','n3','pool','skip']].copy()
p=b.copy()
for k in range(6):
 for op in 'absp':p[f'pos{k}{op}']=(x.index.str[k]==op).astype(int)
# Targets are percentile ranks within each exact bag, not raw accuracy. New task and new bag never enter fit.
ranks=y.groupby(x.bag).rank(pct=True)
ans=[];predout=[]
for task in y:
 train_score=ranks.drop(columns=task).mean(axis=1)
 fset=[('counts',b),('skip',b.join(x[['direct_skip']])),('depth',b.join(x[['deepest','shortest','sumdepth']])),('paths',b.join(x[desc])),('positions',p)]
 for label,features in fset:
  pred=np.zeros(len(x))
  for tr,te in GroupKFold(5).split(x,groups=x.bag):
   r=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=3,random_state=780,n_jobs=4)
   assert set(x.bag.iloc[tr]).isdisjoint(x.bag.iloc[te])
   pred[te]=r.fit(features.iloc[tr],train_score.iloc[tr]).predict(features.iloc[te])
  score=y[task].values
  predout.append(pd.DataFrame(dict(id=x.index,bag=x.bag.values,task=task,label=label,predicted=pred,acc=score)))
  for name,mask in [('all',np.ones(len(x),bool)),('top10',score>=np.quantile(score,.9))]:
   for gap in (0,1):
    sub=mask[i]&mask[j]&(abs(score[i]-score[j])>gap+1e-6)
    z=(pred[i]-pred[j])*(score[i]-score[j])
    right=np.where(abs(z)<1e-10,.5,z>0)
    q=pd.DataFrame({'bag':x.bag.values[i][sub],'acc':right[sub]})
    ans.append([task,label,name,gap,sub.sum(),right[sub].mean(),q.groupby('bag').acc.mean().mean()])
d=pd.DataFrame(ans,columns='heldout model subset gap_pp pairs accuracy equal_bag'.split());d.to_csv('results/task_transfer.csv',index=False)
pd.concat(predout).to_csv('results/task_predictions.csv.gz',index=False)
print(d.query('gap_pp==0').pivot(index=['model','subset'],columns='heldout',values='accuracy').round(3))
# Closed form, alternative path summaries with no fitted coefficients.
rr=[]
for label,vec in [('max_depth',x.deepest),('min_depth',-x.shortest),('range',x.deepest-x.shortest),('conv_uses',x.sumdepth),('paths3',x.paths3),('bypass',x.no_conv_paths),('reused_and_direct',x.sumdepth-4*x.shortest)]:
 h=vec.values[i]-vec.values[j]
 for task in y:
  score=y[task].values;gain=score[i]-score[j];nz=abs(gain)>1e-6
  for tag,mask in [('all',nz),('top10',nz&(score[i]>=np.quantile(score,.9))&(score[j]>=np.quantile(score,.9)))]:
   good=(1+np.sign(gain[mask]*h[mask]))/2
   rr.append([label,task,tag,len(good),good.mean(),(h[mask]==0).mean()])
v=pd.DataFrame(rr,columns='rule task subset n accuracy ties'.split());v.to_csv('results/closed.csv',index=False)
print(v.groupby(['rule','subset']).accuracy.mean().unstack())
