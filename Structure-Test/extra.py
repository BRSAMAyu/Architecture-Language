import numpy as np,pandas as pd
from scipy.stats import hypergeom
def file(s):return pd.read_csv(s+'.csv',dtype={'budget':float})
p=file('results/recipe_pairs')
n=file('results/nds94')
print('seed wins',(n.iloc[:,2:]>0).sum().to_numpy(), 'sign-changes',sum(np.sign(n.rng1)!=np.sign(n['lr-wd'])))
print('depth cohorts',p.query('usable and depth<28').gap.describe())
print('joint sizes',p.query('usable').groupby('budget').size())
# Hypergeometric probability conditional on archive. Does not model seed uncertainty or selection failure.
r=[]
for c,g in p[p.usable].groupby('budget'):
 for target in [2.75,2.8,2.9,3,3.04,3.1,3.2,3.3,3.4,3.5]:
  for k in [1,2,4,8,16,32,48]:
   for f in ['Q','O']:
    hits=(g['loss_est_'+f]<=target).sum()
    n=len(g)
    r.append([c,target,k,f,n,hits,hypergeom.sf(0,n,hits,k)])
d=pd.DataFrame(r,columns='budget target tries family n hits success'.split())
d.to_csv('results/probability.csv',index=False)
print(d.query('budget==1e19 and target==3.1 and tries in [1,4,16,48]'))
t=file('results/heldout')
print('largest MAD sign error floor',2**(np.ptp(t[(t.A=='Hyena')&(t.B=='TF')].log_gain)/2))
print('sensitivity values')
m=file('results/iso')
q=m.query('quant==.5 and mode=="grid"')
print(q[q.log_gain.abs()>=np.log2(10)][['paper','A','B','K','log_gain']].head())
# Numerical alternative for observed variation. Vary state expansion 8..64 for TTT paper's Mamba, and cutoff timeline.
s=file('results/scored')
from compare import evaluate
checks=[]
for state in [8,16,32,64]:
 for h in [64,96,128]:
  for length in [.5,1]:
   d=t.copy()
   def heat(fam,k):
    if fam=='Mamba':return 1-1/state
    if fam=='TF':return h/(k*1024*length)
    if fam=='TTT-Linear':return (h-1)/h
    if fam=='TTT-MLP':return .25
   for row in d[d.paper=='TTT'].itertuples():d.loc[row.Index,'density']=heat(row.A,row.K)-heat(row.B,row.K)
   a=evaluate(d,['density']).groupby('paper')[['sse','zero','mae','correct']].mean().mean()
   checks.append([state,h,length,a.correct,1-a.sse/a.zero,2**a.mae])
ck=pd.DataFrame(checks,columns='mamba_state head fraction sign skill factor'.split());ck.to_csv('results/assumptions.csv',index=False)
print(ck.describe())
