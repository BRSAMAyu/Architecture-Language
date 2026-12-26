from compare import *
from math import exp
v=read('results/recipe_pairs')
z=v.loc[v.usable].copy()
# Fixed common rule; independent of observed losses. Select the nearest feasible LR, batch to (.002,512).
v['dist']=np.log2(v.lr/.002)**2+np.log2(v.bs_K/512)**2
fixed=v.sort_values(['dist','lr','bs_K']).drop_duplicates(['budget','depth'])
print('fixed',fixed.usable.sum(),fixed.gap.median(),fixed.dist.value_counts())
save(fixed,'fixed')
f=fixed.groupby('budget')[['loss_est_Q','loss_est_O']].min().reset_index()
print('fixed frontier',f)
def ratio(d,y):
 x=d.budget.values
 return np.exp(np.interp(np.log(y),np.log(d.loss_est_O.values[::-1]),np.log(x[::-1]))-np.interp(np.log(y),np.log(d.loss_est_Q.values[::-1]),np.log(x[::-1])))
print('fixed ratios',np.round([ratio(f,c) for c in np.arange(2.8,3.41,.1)],3))
# same information proxy. Estimate performance at overlapping token counts using geometric center per depth.
tr=[]
for depth,h in read('data/arch_best').groupby('depth'):
 u,vv=[h[h.family==f].sort_values('tokens') for f in 'QO']
 y=(max(u.tokens.min(),vv.tokens.min())*min(u.tokens.max(),vv.tokens.max()))**.5
 vals=[]
 for g in [u,vv]:
  vals.extend([np.exp(np.interp(np.log(y),np.log(g.tokens),np.log(g.loss))),y*g.flops_per_token.iloc[0]])
 tr.append([depth,y,*vals,vals[2]-vals[0],vals[1]/vals[3]])
tr=pd.DataFrame(tr,columns='depth tokens q_loss q_cost o_loss o_cost gap ratio'.split());save(tr,'equal_tokens');print(tr.round(4))
# Clip sensitivity and variance in intact grids
keys=['budget','depth']
intact=v.groupby(keys).usable.all().reset_index().query('usable')[keys]
m=read('results/anova').merge(intact,on=keys)
print('intact',len(m),m.iloc[:,4:].sum()/m.total.sum())
print('independent upper/lower',[(z.assign(diff=z.gap.groupby([z.budget,z.depth]).transform('mean')).gap>i).mean() for i in [0,.004,.01,.02]])
# Joint draw of a depth and a recipe among matched feasible candidates, avoiding a second optimization over scale
from scipy.special import comb
def exbest(y,k):
 y=np.sort(y); n=len(y)
 return np.dot(y,comb(n-np.arange(n)-1,k-1))/comb(n,k)
rows=[]
for budget,g in z.groupby('budget'):
 for k in [1,2,4,8,16,32,48]:
  vals=[exbest(g['loss_est_'+family].values,k) for family in 'QO']
  rows.append([budget,len(g),k,*vals,vals[1]-vals[0]])
a1=pd.DataFrame(rows,columns='budget n K loss_est_Q loss_est_O gap'.split());save(a1,'finite_search')
w=[]
for k,g in a1.groupby('K'):
 for y in np.arange(2.8,3.41,.1):
  if min(g.loss_est_Q.max(),g.loss_est_O.max())>=y>=max(g.loss_est_Q.min(),g.loss_est_O.min()):
   w.append([k,y,ratio(g,y)])
w=pd.DataFrame(w,columns=['K','loss','ratio']);save(w,'finite_ratios');print('joint',w.groupby('K').ratio.agg(['min','median','max','size']).round(3))
# Attribution sensitivity including stricter family and qualitative tests
d=pairs.query('mode=="log" and quant==.5').copy()
def add_inputs(h):
 for ix,row in h.iterrows():
  g=df[(df.paper==row.paper)&(df.K==row.K)&(df.task==row.task)&(df.stratum==row.stratum)]
  dif=lambda a:a[g.family==row.A].mean()-a[g.family==row.B].mean()
  for width in [512,1024,2048]:
   h.loc[ix,'work'+str(width)]=dif(-np.log2(1+g.exposures/(12*width)))
  h.loc[ix,'MAD128']=row.density*(2 if row.paper=='MAD' and row.A=='Hyena' and row.B=='TF' else 1)
  if row.paper=='MAD' and row.A=='Mamba' and row.B=='TF':h.loc[ix,'MAD128']-=64/8192
  h.loc[ix,'mixer_share']=dif(-(g.attn>0).astype(float))
 return h
d=add_inputs(d)
conditions={'all':d,'noTTT':d[d.paper!='TTT'],'max8K':d[d.K<=8],'max4K_TTT':d[(d.K<=4)|(d.paper!='TTT')],'noDNA':d[d.task!='DNA'],'noMAD':d[d.paper!='MAD'],'noArch':d[d.paper!='ArchSpace'],'noGriffin':d[d.paper!='Griffin'],'no2point':d[~((d.paper=='MAD')&(d.task=='Pile')&((d.A=='Mamba')|(d.B=='Mamba')))],'stronger':d[abs(d.log_gain)>=np.log2(1.25)]}
rs=[]
for label,h in conditions.items():
 for k in ['work512','work1024','work2048','density','rank','slots','pooled','MAD128','mixer_share']:
  r=evaluate(h,[k])
  g=r.groupby('paper')[['sse','zero','mae','raw','correct']].mean().mean()
  rs.append([label,k,len(r),r.paper.nunique(),g.raw,g.correct,2**g.mae,1-g.sse/g.zero])
rr=pd.DataFrame(rs,columns='sample score n papers sign fitted_sign factor skill'.split())
save(rr,'sensitivity')
print(rr[rr.score.isin(['density','work1024','pooled','MAD128'])].pivot(index='sample',columns='score',values='skill').round(3))
# fixed compute check restricted to shared log midpoint and multiple matched budgets
r=[]
for v in d.itertuples():
 g=df[(df.paper==v.paper)&(df.K==v.K)&(df.task==v.task)&(df.stratum==v.stratum)]
 x,y=[g[g.family==name].sort_values('cost') for name in [v.A,v.B]]
 low=max(x.cost.min(),y.cost.min());high=min(x.cost.max(),y.cost.max())
 for quant in [.25,.5,.75]:
  c=low**(1-quant)*high**quant
  p,q=[np.exp(np.interp(np.log(c),np.log(l.cost),np.log(l.quality))) for l in [x,y]]
  r.append([v.paper,v.task,v.K,v.stratum,v.A,v.B,c,p,q,quant,*[.5+.5*np.sign((q-p)*k) for k in [v.density,v.pooled,v.work1024]]])
o=pd.DataFrame(r,columns='paper task K stratum A B budget A_score B_score quant density pooled work'.split())
save(o,'fixed_budget')
print(o.groupby(['quant','paper'])[['density','pooled','work']].mean().groupby(level=0).mean().round(4))
# raw/aggregate performance and multiplicative magnitude
print('raw',len(d),d.log_gain.abs().max(),2**d.log_gain.abs().median(),(d.log_gain.abs()>np.log2(10)).sum())
for k in ['density','pooled','work1024']:
 r=evaluate(d,[k])
 print(k,r.correct.mean(),1-r.sse.sum()/r.zero.sum(),(r.groupby('paper').prediction.apply(lambda v:len(v))).to_dict())
 print('slopes',r.loc[r[k]!=0].assign(s=lambda u:u.prediction/u[k]).groupby('paper').s.mean().to_dict())
print('per-study median',d.groupby('paper').log_gain.apply(lambda y:2**abs(y).median()))
# Exclude previously seen full family signatures across held-out sources. MQA and full TF counted together.
def signature(x):
 return {'MQA':'TF','TTT-MLP':'TTT','TTT-Linear':'TTT'}.get(x,x)
rows=[]
for feature in ['density','pooled','work1024']:
 for omit,g in d.groupby('paper'):
  blacklist=set(map(signature,[*g.A,*g.B]))
  r=d[(d.paper!=omit)&~d.A.map(signature).isin(blacklist)&~d.B.map(signature).isin(blacklist)]
  weights=1/r.groupby('paper').paper.transform('size')
  co=(r[feature]*r.log_gain*weights).sum()/(weights*r[feature]**2).sum()
  y=g.log_gain;pred=g[feature]*co
  rows.append([feature,omit,len(r),co,((pred-y)**2).mean(),(y**2).mean(),(.5+.5*np.sign(y*pred)).mean(),abs(y-pred).mean()])
s=pd.DataFrame(rows,columns='score omit train_n beta mse null correct mae'.split());save(s,'family_holdout')
sm=s.groupby('score').mean(numeric_only=True);print(sm.assign(skill=1-sm.mse/sm.null,factor=2**sm.mae).round(3))
# Calibration coefficients; no loss labels used to compute a model's features.
x=1/d.groupby('paper').paper.transform('size')
print('calibration')
cal=[]
for feature in ['density','pooled','work1024']:
 beta=(d[feature]*d.log_gain*x).sum()/(d[feature]**2*x).sum()
 cal.append([feature,beta]);print(feature,beta)
save(pd.DataFrame(cal,columns=['score','beta']),'calibration')
# With and without long-context fine-tuning for the transformer (confounds data quantity).
cf=[]
for (task,k),g in tt.groupby(['corpus','ctx_K']):
 if 'TF-ft' not in set(g.method):continue
 for v in d[(d.paper=='TTT')&(d.K==k)&(d.task==task)].itertuples():
  if 'TF' not in [v.A,v.B]:continue
  alt=g[g.method=='TF-ft'].rename(columns={'training_FLOPs_est':'cost','ppl_est':'quality'})
  c=crossing(alt,v.target,'log')
  if not np.isfinite(c):continue
  rat=(v.cost_A/v.cost_B if v.A=='TF' else v.cost_B/v.cost_A)
  cf.append([task,k,v.A,v.B,v.target,rat,min(c/(v.cost_B if v.A=='TF' else v.cost_A),rat)])
cf=pd.DataFrame(cf,columns='task K A B target original stronger'.split());save(cf,'schedule')
print('schedule',cf.groupby('K')[['original','stronger']].median())
print('quality range checks')
print('median ratios comparable',w[w.loss>2.85].groupby('K').ratio.median())
# replace TF scratch by the lower cost of scratch and two-stage TF, at exactly the same quality
alt=d.copy()
for r in cf.itertuples():
 mask=(alt.paper=='TTT')&(alt.K==r.K)&(alt.task==r.task)&(alt.A==r.A)&(alt.B==r.B)
 assert mask.sum()==1
 alt.loc[mask,'log_gain']=np.log2(r.stronger)*(-1 if r.A=='TF' else 1)
stress=[]
for label,dat in [('scratch',d),('alternative_TF',alt),('grid',pairs.query('mode=="grid" and quant==.5').copy())]:
 if label=='grid':
  dat['work1024']=d.work1024.values
 for ff in ['density','work1024','pooled']:
  est=evaluate(dat,[ff])
  g=est.groupby('paper')[['correct','mae','sse','zero']].mean().mean()
  stress.append([label,ff,g.correct,2**g.mae,1-g.sse/g.zero,sum(dat.log_gain==0)])
st=pd.DataFrame(stress,columns='data feature sign factor skill ties'.split())
print(st.round(3));save(st,'stress')
