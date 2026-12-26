"""Conditional randomization diagnostic. Keep architecture, LR, width, head and initialization distribution fixed."""
from analysis31 import *
pairs=list(itertools.combinations(range(8),2))
perm=list(itertools.permutations(range(8)))
indices=np.asarray([[pairs.index(tuple(sorted((p[i],p[j])))) for i,j in pairs] for p in perm])
z=pd.read_csv(R/'e32_forecasts.csv');stats=[]
for label,pos in [('29to30',7),('29to32',3)]:
 d=z.query('spec=="simple" and block=="plain" and test==@label')
 out=[]
 for key,g in d.groupby(['kind','lr','h']):
  if len(g)!=28:continue
  g=g.sort_values(['i','j']);assert list(zip(g.i,g.j))==pairs
  v=g.forecast.values
  out.append((key[0],np.abs(g.logsteps.values-v[indices]).mean(1)))
 for kind in ['pooled',*sorted({k for k,x in out})]:
  v=np.mean([x for k,x in out if k==kind or kind=='pooled'],axis=0)
  for test,mask in [('permute_all',np.ones(len(perm),bool)),('keep_readout',np.asarray(perm)[:,pos]==pos)]:
   a=v[mask];stats.append(dict(test=label,kind=kind,control=test,permutations=mask.sum(),actual=v[0],null_mean=a.mean(),fraction_as_good=(a<=v[0]+1e-12).mean()))
s=pd.DataFrame(stats);s.to_csv(R/'position_test.csv',index=False)
print(s[s.kind.isin(['pooled','att2'])].round(5).to_string(index=False))
