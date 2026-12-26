import pandas as pd, numpy as np
from pathlib import Path
source=Path('../Neural-Efficiency/results');R=Path('results')
f=[]
for k,t in [('e18','last'),('e20','gate')]:
 z=pd.read_csv(source/(k+'_pairs.csv.gz'))
 z['delta']=(z['test_'+t]-z['test_full_'+t])-(z.test_all-z.test_full_all)
 assert np.allclose(z.delta,z.gain)
 for keys,g in z.groupby(['ds','kind','policy','budget']):
  means=g.groupby('seed').delta.mean()
  cuts=g.groupby(['n','h']).delta.mean()
  f.append([k,*keys,len(g),len(means),means.mean(),len(cuts),sum(cuts>0),sum(means>0),cuts.min(),cuts.max()])
a=pd.DataFrame(f,columns='experiment domain arm policy budget pairs seeds effect cells positive_cells positive_seeds min_cell max_cell'.split());a.to_csv(R/'credit.csv',index=False)
print(a.groupby(['experiment','policy']).effect.agg(['size',lambda x:sum(x>0)]));print(a[a.policy=='512'].round(4).to_string(index=False))
z=pd.read_csv(source/'e19_ranks.csv')
z.groupby('ds')[['initial_high','final_high','ref']].median().to_csv(R/'interaction_rank.csv')
z=pd.read_csv(source/'e06_effects.csv')
z[z.perm==0].pivot(index='ds',columns='contrast',values='mean').to_csv(R/'sharing.csv')
