import numpy as np,pandas as pd
from scipy.optimize import linprog
from compare import weights,names,fit
d=pd.read_csv('results/contrasts.csv')
def check(g,kind):
 # one free score per family & configuration across domains, or per study, or per cell
 def key(r,f):
  p,task,t,s=r.cell.split('/')
  return (f,t,s, p if kind=='study' else r.cell if kind=='cell' else '')
 keys=sorted(set(key(r,f) for r in g.itertuples() for f in (r.A,r.B)))
 x=np.zeros((len(g),len(keys)))
 for i,r in enumerate(g.itertuples()):
  x[i,keys.index(key(r,r.A))]=1
  x[i,keys.index(key(r,r.B))]=-1
 if kind=='linear':x=g[names].values
 a=np.vstack([x,-x]);a=np.c_[a,-np.ones(len(a))]
 ans=[]
 for l,u in [(g.lower,g.upper),(g.mid,g.mid)]:
  sol=linprog([0]*x.shape[1]+[1],A_ub=a,b_ub=np.r_[u,-l],bounds=[(None,None)]*x.shape[1]+[(0,None)],method='highs')
  assert sol.success;ans.append(np.expm1(sol.fun))
 return ans
rows=[]
for omit in ['none',*d.paper.unique(),'DNA']:
 t=d[d.paper!=omit] if omit!='DNA' else d[~d.cell.str.contains('DNA')]
 for kind in ['common','study','cell','linear']:
  rows.append([omit,kind,*check(t,kind)])
o=pd.DataFrame(rows,columns='remove rule lower_bound point_bound'.split())
print(o.round(4));o.to_csv('results/impossibility.csv',index=False)
for cell,g in d.groupby('cell'):
 for r in g.itertuples():
  for s in g[g.A==r.B].itertuples():
   v=g[(g.A==r.A)&(g.B==s.B)]
   if len(v):assert abs(r.mid+s.mid-v.mid.iloc[0])<1e-9
print('overlap log-loss', (d.qhigh-d.qlow).min())
a=d[d.cell.str.startswith('MAD/')]
z=[]
for (i,j),g in a.groupby(['A','B']):
 gap=max(0,g.lower.max()-g.upper.min())/2
 for unc in [0,.01,.05,.1,.2,.25]:
  z.append([i,j,unc,np.expm1(max(0,gap-2*np.log1p(unc)))])
o=pd.DataFrame(z,columns='A B cost_uncertainty lower_bound'.split());print(o.round(4));o.to_csv('results/collision.csv',index=False)
# Pairwise extrapolation with fixed settings and penalty sensitivity.
r=[]
for penalty in [.005,.05,.5,5]:
 for k,cols in [('read',['select']),('both',['select','paircost']),('extended',names)]:
  y=d.mid.to_numpy();pred=np.zeros(len(y))
  for p,g in d.groupby('paper'):
   tr=d[d.paper!=p];pred[g.index]=g[cols].values@fit(tr,cols,penalty)
  w=weights(d)
  r.append([k,penalty,np.expm1(abs(y-pred)@w),1-((y-pred)**2@w)/(y**2@w)])
o=pd.DataFrame(r,columns='method penalty typical skill'.split()); print(o.round(3));o.to_csv('results/regularization.csv',index=False)
