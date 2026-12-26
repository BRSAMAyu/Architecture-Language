from pathlib import Path
import numpy as np,pandas as pd
R=Path('results');de=Path('../Design-Evidence/results')
v=pd.read_csv(de/'downstream.csv');a=pd.read_csv(de/'task_nll.csv')
x=a.merge(v,left_on=['protocol','arm','depth'],right_on=['protocol','arm','depth'],validate='many_to_one')
assert np.allclose(x.F,x.compute_flops)
# Hold baseline and candidate pretraining NLL equal. Interpolate within the same corpus only.
res=[]
for (p,k),g in x.groupby(['protocol','task']):
 for m,t in g.groupby('arm'):
  if m=='van':continue
  b=g[g.arm=='van']
  for c in [1e18,3e18,1e19,3e19,8e19]:
   def val(z,idx,src,dst):
    z=z.sort_values(src);return np.interp(idx,z[src],z[dst],left=np.nan,right=np.nan)
   b=b.copy();t=t.copy();b['lC']=np.log(b.F);t['lC']=np.log(t.F)
   y=val(b,np.log(c),'lC','val_loss');l0=val(b,np.log(c),'lC','nll')
   yf=val(t,np.log(c),'lC','val_loss');l1=val(t,np.log(c),'lC','nll')
   lm=val(t,y,'val_loss','nll')
   if not np.isfinite([l0,l1,lm]).all():continue
   res.append([p,k,m,c,y,yf,l0,l1,lm,l0-l1,l0-lm,lm-l1])
r=pd.DataFrame(res,columns='corpus task arm C Ybase Ycand ref fixed_cost fixed_loss total remaining along_curve'.split());r.to_csv(R/'utility.csv',index=False)
s=r.groupby(['corpus','arm','C']).agg(n=('task','size'),cost_wins=('total',lambda x:(x>0).sum()),matched_wins=('remaining',lambda x:(x>0).sum()),median_cost=('total','median'),median_matched=('remaining','median')).reset_index()
s.to_csv(R/'utility_summary.csv',index=False);print(s.query('arm=="dep_grow" or C==8e19').round(4).to_string(index=False))
w=r[r.arm=='dep_grow'].pivot(index='task',columns=['corpus','C'],values='remaining')
q=pd.DataFrame(dict(all_win=(w>0).all(axis=1),all_lose=(w<0).all(axis=1),positive=(w>0).sum(axis=1),n=w.count(axis=1)))
print(q.query('all_win or all_lose'));q.to_csv(R/'transfer_tasks.csv')
# Leave corpus and all later scales out. Check if per-task signed change transfers.
z=[]
for m in ['total','remaining']:
 u=r[r.arm=='dep_grow'].pivot(index='task',columns=['corpus','C'],values=m)
 for c in sorted(u['Edu'].columns):
  p=u['FineWeb'][1e18];y=u['Edu'][c]
  z.append([m,c,len(p),(y>0).sum(),(np.sign(p)==np.sign(y)).sum(),p.rank().corr(y.rank()),abs(y-p).mean(),abs(y).mean()])
pd.DataFrame(z,columns='metric C n always_positive agree spearman mae mae_zero'.split()).to_csv(R/'task_forecast.csv',index=False)
# Examine which information/fidelity changes under a targeted topology intervention.
t=pd.read_csv('../Unified-Study/results/three_gates.csv');t=t[(t['closed']==0)&t['kind'].str.startswith('att')].copy();t.to_csv(R/'readout.csv',index=False)
print(t[['ver','kind','read','hits','n','rate']].round(4).to_string(index=False))
