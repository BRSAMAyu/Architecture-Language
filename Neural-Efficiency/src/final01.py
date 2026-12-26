"""E01 CIFAR sensitivity with full 2048 steps, three ways to group, paired selection."""
from followup import summarize
import pandas as pd,numpy as np
from cost import read
a=read('e01').query('ds=="cifar"').copy()
assert a.job.nunique()==288 and a.step.max()==2048
a=a[a.step.isin([32,64,128,256,512,1024,2048])]
k=['n','h','seed','step','perm']
d=a.sort_values(['val','lr']).drop_duplicates(k+['g'])
p=d[d.g==16].merge(d[d.g!=16],on=k,suffixes=('_p','_s'),validate='1:m')
assert (p.idx_hash_p==p.idx_hash_s).all() and (p.mm_p==p.mm_s).all()
p['gain']=p.test_p-p.test_s
p.to_csv('results/e01_cifar_grid.csv',index=False)
s=summarize(p,['n','h','perm','g_s','step'])
s.to_csv('results/e01_cifar_summary.csv',index=False)
print(s.query('perm==0 and g_s==1').pivot(index=['n','h'],columns='step',values='mean').round(4))
z=p.pivot(index=['n','h','step','seed','g_s'],columns='perm',values='gain').reset_index()
z['gain']=z[0]-z[1]
print(summarize(z,['g_s']).round(4))
print(summarize(p,['g_s','perm']).round(4))
# Single split at initialization. Correlation across seeds within each fixed condition.
from scipy.stats import spearmanr
q=pd.read_csv('results/e01_paired.csv.gz')
q['dcos']=q.grad_cos_1-q.grad_cos_0
q['ddot']=q.grad_dot_1-q.grad_dot_0
series=[]
for key,t in q.groupby(['ds','perm','h','n']):
    v=t.groupby('seed')[['dcos','ddot','gain']].mean()
    series.append(dict(zip(['ds','perm','h','n'],key))|dict(seeds=len(v),cos_rho=spearmanr(v.dcos,v.gain).statistic,dot_rho=spearmanr(v.ddot,v.gain).statistic))
s=pd.DataFrame(series)
s.to_csv('results/e01_gradient.csv',index=False)
print(s.groupby('ds')[['cos_rho','dot_rho']].median())
