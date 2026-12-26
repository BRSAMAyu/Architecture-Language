"""Exploratory sensitivity to accounting variables and common support."""
from scipy.stats import rankdata,spearmanr
import pandas as pd,numpy as np
a=pd.read_csv('results/r14_w512.csv')
s=[]
for mask in ['all','same17','TF13','dense10']:
 d=a if mask=='all' else a[a['198log'].notna()]
 if mask=='TF13':d=d[d.fam.str.startswith('Transformer')]
 if mask=='dense10':d=d[d.fam=='Transformer']
 for target in ['commonlog','114log','198log','last']:
  q=d.dropna(subset=[target]);x=rankdata(q.phi_depth);y=rankdata(q[target])
  for ctrl in [[],['c_unit'],['c_unit','params_active']]:
   U=np.ones((len(x),1))
   for k in ctrl:U=np.c_[U,rankdata(q[k])]
   a0=x-U@np.linalg.lstsq(U,x,rcond=None)[0]
   b0=y-U@np.linalg.lstsq(U,y,rcond=None)[0]
   s.append(dict(group=mask,target=target,control=','.join(ctrl) or 'none',n=len(x),rho=np.corrcoef(a0,b0)[0,1],remaining=np.std(a0)/np.std(x)))
z=pd.DataFrame(s);z.to_csv('results/r14_depth.csv',index=False);print(z[z.target.eq('198log')&~z.group.eq('same17')].round(4).to_string(index=False))
