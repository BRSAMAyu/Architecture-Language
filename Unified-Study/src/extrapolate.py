from pathlib import Path
import pandas as pd,numpy as np
R=Path('results')
a=pd.read_csv(R/'gpqa_panel.csv')
q=a[(a.active>0)&(a.P>=a.active)].copy()
q['time']=(pd.to_datetime(q.date)-pd.Timestamp('2024-01-01')).dt.days/365.25
q['logF']=np.log(q.F);q['logP']=np.log(q.P);q['sparse']=np.log(q.P/q.active)
rec=[]
for y in (2025,2026):
 for block in ('time','time_org'):
  for name,cols in [('compute',['logF']),('cost_size',['logF','logP']),('sparse',['logF','logP','sparse']),('date',['logF','logP','time']),('full',['logF','logP','time','sparse'])]:
   for _,v in q[q.y==y].iterrows():
    tr=q[q.y<y]
    if block=='time_org':tr=tr[tr.org!=v.org]
    X=tr[cols].values;z=tr.mean_score.to_numpy()
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1;X=(X-mu)/sd;T=(v[cols].values.astype(float)-mu)/sd
    coeff=np.linalg.solve(X.T@X+np.eye(len(cols)),X.T@(z-z.mean()))
    est=T@coeff+z.mean()
    rec.append(dict(split=block,y=y,model=v.model,org=v.org,features=name,nfit=len(tr),obs=v.mean_score,pred=est,error=100*abs(est-v.mean_score),clipped=100*abs(np.clip(est,0,1)-v.mean_score)))
p=pd.DataFrame(rec);p.to_csv(R/'time_test.csv',index=False)
print(p.groupby(['split','y','features']).error.mean().unstack().round(2))
print('2026',len(q[q.y==2026]),q[q.y==2026].org.nunique())
d=pd.read_csv(R/'paper_endpoints.csv',dtype={'paper':str})
rec=[]
for src,g in d[d.unit=='percent'].groupby('paper'):
 scores=g.pivot(index='task',columns='model',values='score')
 f=g.groupby('model').F6.first()
 for ref in scores:
  for eps in [0,1,2,5]:
   ratio=scores.sub(scores[ref],axis=0).ge(-eps-1e-9).mean()
   for k in [0.5,0.75,0.9,1]:
    win=f[ratio>=k].idxmin()
    rec.append(dict(paper=src,ref=ref,allowed_pp_loss=eps,share=k,n=len(scores),winner=win,actual_share=ratio[win],F6=f[win],ratio=f[ref]/f[win]))
p=pd.DataFrame(rec);p.to_csv(R/'basket.csv',index=False)
print(p.query('allowed_pp_loss==0 and ((paper=="2412.19437" and ref=="L405") or (paper=="2507.20534" and ref=="V3"))').to_string(index=False))
print(pd.read_csv(R/'menu.csv').query('threshold==.5 and mode in ["mean_score","score_low"] and pool in ["all","ops"]').to_string(index=False))
print(a[a.y>2024].groupby(['scale','y']).size())
print(a[a.modes>1][['model','modes','min_perf','max_perf']])
