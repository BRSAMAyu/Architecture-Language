"""Additional sensitivity analyses. Run after analyse.py."""
from pathlib import Path
import numpy as np,pandas as pd
out=Path(__file__).resolve().parent/'results'
s=pd.read_csv(out/'transfer_tasks.csv').query("depth>=10")
m=s.groupby(['task','protocol','arm']).gap_equal_val.mean().unstack(['protocol','arm'])
m.columns=['_'.join(k) for k in m.columns]
assert s.groupby(['protocol','arm','task']).size().min()==6
t=m.pop('Edu_dep_grow')
u=m.pop('FineWeb_dep_grow')
b=m.mean(axis=1)
q=pd.read_csv(out/'transfer_robust.csv')
x=q.query('protocol=="FineWeb"').groupby('task').nll.mean()
h=pd.concat([m,b.rename('other_six'),u.rename('same'),x.rename('baseline_nll')],axis=1)
def remove(v,k):
    Z=np.column_stack([np.ones(len(v)),k])
    return v-Z@np.linalg.lstsq(Z,v,rcond=None)[0]
r=[]
for name,vec in h.items():
    r.append(dict(source=name,rho=vec.corr(t,method='spearman'),MAE=abs(vec-t).mean(),relative_rho=(vec/x).corr(t/x,method='spearman') if name!='baseline_nll' else np.nan))
print(pd.DataFrame(r))
print('partial',remove(u.rank(),b.rank()).corr(remove(t.rank(),b.rank())),remove(u.rank(),x.rank()).corr(remove(t.rank(),x.rank())))
pd.DataFrame(r).to_csv(out/'other_variants.csv',index=False)
print('task controls',s.groupby(['protocol','arm']).gap_equal_val.mean())
print(q.groupby(['protocol','depth']).relative.mean())
d=pd.read_csv(out/'C4_frontier.csv').query('omit==0').pivot(index=['account','confirm','C'],columns='arm',values='L').reset_index()
ss=[]
for (acc,n),z in d.groupby(['account','confirm']):
 for i,j in [(0,1),(1,2),(2,3),(0,2),(1,3),(0,3)]:
    w=z.iloc[i];v=z.iloc[j]
    A=w.lstm-1.9;B=w.modern-1.9;a=v.lstm-1.9;b=v.modern-1.9
    diff=np.log(B/b)-np.log(A/a)
    ss.append(dict(acc=acc,n=n,c0=w.C,c1=v.C,absolute_gain=(B-b)-(A-a),beta_gap=diff/np.log(v.C/w.C),fraction=(np.log(B/(a-A+B))-np.log(A/a))/diff))
ss=pd.DataFrame(ss);print(ss.round(4).to_string(index=False));ss.to_csv(out/'C4_windows.csv',index=False)
