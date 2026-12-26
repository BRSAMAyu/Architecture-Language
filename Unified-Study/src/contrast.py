from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
R=Path('results')
a=pd.read_csv(R/'gpqa_panel.csv');a['y']=a.y.astype(int)
a['cluster']=a.org.fillna(a.provider).str.lower()
cost=a.F.to_numpy()
def pair(x,y):
 l=np.log(x.F.to_numpy());r=np.log(y.F.to_numpy())
 if not len(l)*len(r):return []
 diff=abs(l[:,None]-r)
 return [(x.iloc[i],y.iloc[j]) for i,j in enumerate(diff.argmin(1)) if diff[i,j]<=np.log(1.25) and diff[:,j].argmin()==i]
out=[]
for tag,q in [('observed',a),('ops',a[a.op_only]),('non_speculative',a[a.confidence.isin(['Confident','Likely'])])]:
 for yr,yr2 in [(2024,2025),(2025,2026),(2024,2026)]:
  p=pair(q[q.y==yr].sort_values('model'),q[q.y==yr2].sort_values('model'))
  for b,c in p:
   out.append(dict(pool=tag,period=str(yr)+'-'+str(yr2),model1=b.model,model2=c.model,org1=b.cluster,org2=c.cluster,F1=b.F,F2=c.F,ratio=c.F/b.F,pp=100*(c.mean_score-b.mean_score),pp_min=100*(c.min_perf-b.max_perf),pp_max=100*(c.max_perf-b.min_perf)))
p=pd.DataFrame(out);p.to_csv(R/'year_pairs.csv',index=False)
print(p.groupby(['pool','period']).pp.agg(['size','median','min','max']).round(2))
# Accessible completed-model cost by score. Each model supplies only completed cost, never an earlier crossing.
out=[]
for tag,q in [('all',a),('ops',a[a.op_only]),('disclosed_or_counted',a[a.method.str.contains('Operation counting|Reported',na=False)&a.confidence.isin(['Confident','Likely'])])]:
 for mode in ['mean_score','min_perf','max_perf','score_low']:
  for y in [2024,2025,2026]:
   for score in [.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9]:
    v=q[(q.y<=y)&(q[mode]>=score)].sort_values(['F','model'])
    out.append(dict(pool=tag,mode=mode,year=y,threshold=score,n=len(v),winner=v.model.iloc[0] if len(v) else None,F=v.F.iloc[0] if len(v) else np.nan,second=v.F.iloc[1] if len(v)>1 else np.nan))
f=pd.DataFrame(out);f.to_csv(R/'menu.csv',index=False)
print(f.query('mode=="mean_score" and pool=="all"').pivot(index='threshold',columns='year',values='F').div(1e24).round(3))
# No unlabelled dense imputation. Leave all models from one organization out together.
q=a[(a.active>0)&(a.P>=a.active)].copy()
q['time']=(pd.to_datetime(q.date)-pd.Timestamp('2024-01-01')).dt.days/365.25
q['logF']=np.log(q.F);q['logP']=np.log(q.P);q['sparse']=np.log(q.P/q.active)
res=[];pred=[]
for mode in ['mean_score','min_perf','max_perf']:
 for spec,cols in [('compute',['logF']),('cost_size',['logF','logP']),('cost_size_sparse',['logF','logP','sparse']),('cost_size_date',['logF','logP','time']),('full',['logF','logP','time','sparse'])]:
  x=q[cols].values;y=q[mode].values;z=np.zeros_like(y)
  for org in q.cluster.unique():
   te=(q.cluster==org).to_numpy();tr=~te
   w=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-12)
   coef=np.linalg.solve(w[tr].T@w[tr]+np.eye(w.shape[1]),w[tr].T@(y[tr]-y[tr].mean()))
   z[te]=w[te]@coef+y[tr].mean()
  err=100*abs(z-y)
  res.append(dict(mode=mode,spec=spec,n=len(y),org=q.cluster.nunique(),mae=err.mean(),org_mae=pd.Series(err).groupby(q.cluster.to_numpy()).mean().mean(),median=np.median(err),rho=spearmanr(y,z).statistic))
  for k,v,yp,oe in zip(q.model,y,z,q.cluster):pred.append(dict(model=k,org=oe,truth=v,pred=yp,mode=mode,spec=spec))
g=pd.DataFrame(res);g.to_csv(R/'gpqa_logo.csv',index=False);pd.DataFrame(pred).to_csv(R/'gpqa_predictions.csv',index=False)
print(g.head().round(3).to_string(index=False))
print('multimode median',100*(a.max_perf-a.min_perf)[a.modes>1].median())
print('2025+',a[a.y>=2025].groupby('scale').size())
