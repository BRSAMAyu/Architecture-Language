import pandas as pd,numpy as np
from scipy.stats import hypergeom
d=pd.read_csv('data/nds.csv.gz',low_memory=False)
d=d[d.space.isin(['Vanilla','ResNet'])].copy()
r=[]
for resolution in (4,8,12):
 d['bin']=np.floor(resolution*np.log2(d.MACs/1e6))
 for t in (7,8,9,10):
  d['hit']=d.error<=t
  q=d.groupby(['bin','space']).hit.agg(['size','sum']).reset_index()
  b=q.pivot(index='bin',columns='space',values='size').dropna()
  q=q[q.bin.isin(b[b.min(axis=1)>=50].index)].copy()
  for k in (1,2,5,10,20,50):
   q['success']=hypergeom.sf(0,q['size'],q['sum'],k)
   z=q[q.success>=.5].groupby('space').bin.min().reindex(['Vanilla','ResNet'])
   x,y=2**((z+1)/resolution)
   r.append([resolution,t,k,x,y,x/y])
f=pd.DataFrame(r,columns='bins_per_doubling error_target K plain_MMAC res_MMAC ratio'.split())
f.to_csv('analysis/search_budget.csv',index=False)
print(f[f.error_target==8].pivot(index='K',columns='bins_per_doubling',values='ratio'))
