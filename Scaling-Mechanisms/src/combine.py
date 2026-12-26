"""Compare complementarity in cost with complementarity in downstream loss."""
import numpy as np, pandas as pd
from pathlib import Path
R=Path('results')
x=pd.read_csv(R/'utility.csv').query("corpus=='FineWeb'")
a=pd.read_csv(R/'frontiers.csv').query("panel=='FineWeb'")
out=[]; task=[]
for C,t in x.groupby('C'):
 assert t.Ybase.nunique()==1
 y=t.Ybase.iloc[0]
 def diff(v):return v.dep_grow-v.deep_van_grow-v.dep+v.deep_van
 u=pd.DataFrame({col:diff(t.pivot(index='task',columns='arm',values=col)) for col in ['total','remaining','along_curve']})
 assert np.allclose(u.total,u.remaining+u.along_curve)
 u['C']=C;task.append(u.reset_index())
 for name,f in [('linear',np.asarray),('log',np.log)]:
  def cost(k):
   g=a[a.arm==k].iloc[::-1]
   return np.interp(f(y),f(g.loss),np.log(g.F),left=np.nan,right=np.nan)
  vals=pd.Series({k:np.log(C)-cost(k) for k in ('dep_grow','deep_van_grow','dep','deep_van')})
  assert vals.notna().all()
  out.append([C,y,name,np.exp(diff(vals)),len(u),*[(u[k]>0).sum() for k in ['total','remaining','along_curve']],*u[['total','remaining','along_curve']].mean()])
pd.concat(task).to_csv(R/'joint_tasks.csv',index=False)
o=pd.DataFrame(out,columns='C target cost_interp complementarity n cost_positive matched_positive along_positive mean_total mean_matched mean_along'.split())
o.to_csv(R/'joint.csv',index=False)
print(o.to_string(index=False))
