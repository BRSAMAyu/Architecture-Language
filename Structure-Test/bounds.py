"""Identify which directions are fixed by the reported knots alone."""
import numpy as np
import pandas as pd
p=pd.read_csv('results/iso.csv', dtype={'stratum':str}).query('mode=="log"')
d=pd.read_csv('results/scored.csv', dtype={'stratum':str})
def interval(g,f,y):
 a=g[g.family==f].sort_values('cost')
 assert a.quality.is_monotonic_decreasing
 low=a.loc[a.quality>y,'cost'].max()
 high=a.loc[a.quality<=y,'cost'].min()
 assert high>0 and np.isfinite(high)
 return (low if np.isfinite(low) else 0),high
r=[]
for v in p.itertuples():
 g=d[(d.paper==v.paper)&(d.task==v.task)&(d.K==v.K)&(d.stratum==v.stratum)]
 l,h=interval(g,v.A,v.target)
 z,w=interval(g,v.B,v.target)
 sign=1 if h<=z else (-1 if w<=l else 0)
 assert sign==0 or np.sign(v.log_gain)==sign
 r.append([v.paper,v.task,v.K,v.stratum,v.A,v.B,v.quant,v.target,l,h,z,w,z/h,w/l if l else np.inf,sign,np.sign(v.density),.5+.5*np.sign(v.density)*sign if sign else np.nan])
a=pd.DataFrame(r,columns='paper task K stratum A B quant target A_fail A_hit B_fail B_hit ratio_lower ratio_upper sign S_sign correct'.split())
a.to_csv('results/intervals.csv',index=False,float_format='%.10g')
assert len(a)==189
print(a.groupby(['quant','paper']).correct.agg(['size','count','sum']))
print(a.groupby('quant').correct.agg(['size','count','sum']))
for q,g in a.groupby('quant'):
 for x in [1,1.25,1.5,2,4,10]:
  print(q,x,((g.ratio_lower>=x)|(g.ratio_upper<=1/x)).sum())
print('all targets',a.groupby(['paper','task','K','stratum','A','B']).sign.sum().abs().eq(3).sum())
b=a[a['quant']==.5].copy()
u=pd.read_csv('results/heldout.csv',dtype={'stratum':str})
b=b.merge(u[['paper','task','K','stratum','A','B','prediction']],on=['paper','task','K','stratum','A','B'],validate='1:1')
b['compatible']=(2**b.prediction>b.ratio_lower)&(2**b.prediction<b.ratio_upper)
b['null_compatible']=(b.sign==0)
b.to_csv('results/interval_fit.csv',index=False,float_format='%.10g')
print(pd.crosstab(b.compatible,b.null_compatible))
print(b.groupby('paper')[['compatible','null_compatible']].sum())
print(b.loc[b.sign!=0,['paper','task','K','A','B','ratio_lower','ratio_upper','correct']])
assert len(b)==63 and (b.sign!=0).sum()==17 and b.correct.sum()==15
