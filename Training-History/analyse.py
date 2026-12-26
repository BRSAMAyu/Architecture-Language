from pathlib import Path
import pandas as pd,numpy as np,json,itertools
from scipy.stats import t
d=pd.concat([pd.read_csv(f).assign(supplement='extra' in f.name) for f in sorted(Path('data').glob('*.csv')) if f.stem.split('_')[0] in ['optdigits','pendigits','text','fashion']],ignore_index=True)
key=['model','year','supplement','task','seed','budget']
assert len(d)==4800 and d.groupby(key).size().eq(2).all()
assert np.allclose(d.score,100*(d.test-d.null)/(1-d.null))
a=d[d.budget!='sameD'].copy();a['util']=a.work/(a.budget.astype(float)*1e6)
print('budget used',a.groupby('budget').util.agg(['min','median','max']))
assert (a.util<=1).all()
assert d.query('budget=="sameD"').exposures.eq(8192).all()
def save(a,f):a.to_csv('results/'+f+'.csv',index=False,float_format='%.10g')
rows=[]
for name,g in [('regular',d),('tuned',d.sort_values('option').sort_values('valid',ascending=False,kind='stable').drop_duplicates(key)),('lr0',d[d.option==0]),('lr1',d[d.option==1])]:
 h=g.groupby(key)[['test','score','work','exposures','params','valid']].mean().reset_index()
 h['rule']=name; rows.append(h)
v=pd.concat(rows);save(v,'observations')
groups=['rule','budget','model','year','supplement']
ss=v.groupby(groups+['seed'])[['test','score','work','exposures']].mean().reset_index()
save(ss,'seed')
def summary(v):
 g=v.groupby(groups)
 z=g.agg(score=('score','mean'),sd=('score','std'),work=('work','mean'),test=('test','mean')).reset_index()
 z['halfwidth']=z.sd*t.ppf(.975,4)/np.sqrt(5)
 return z
s=summary(ss)
save(s,'overall')
u=s[(s.rule=='regular')].pivot(index=['year','model'],columns='budget',values='score')
print(u.round(2).to_string())
z=s[(s.rule=='regular')&~s.supplement].copy()
z['period']=pd.cut(z.year,[1949,1979,1999,2016,2019,2026])
ep=z.groupby(['period','budget'],observed=True).score.agg(['size','min','median','mean','max']).reset_index()
save(ep,'periods')
print(ep.pivot(index='period',columns='budget',values='median').round(1))
sub=v[(v.rule=='regular')]
r=[]
for rule,g in v.groupby('rule'):
 for b,h in g.groupby('budget'):
  m=h.pivot(index=['task','seed'],columns='model',values='score')
  for l,j in [('Att4','Att1'),('Experts','Att4'),('Experts8','Experts'),('Experts1','Thin'),('GateFF','Att4'),('LinAtt','Att4'),('GatedAtt','Att4'),('Skip','MLP'),('DepthAtt','DeepAdd'),('MLP','Delta'),('Mixer','MLP'),('GRUall','GRU'),('LSTMall','LSTM'),('RNNall','RNN'),('Att4','LSTM'),('Att4','LSTMall'),('Att4','MLP'),('Att4','GRUall')]:
   dx=m[l]-m[j];e=dx.groupby('seed').mean();p=dx.groupby('task').mean();avg=e.mean();ci=t.ppf(.975,4)*e.std()/np.sqrt(5)
   omit=[p.drop(y).mean() for y in p.index]
   r.append([rule,b,l,j,avg,avg-ci,avg+ci,min(omit),max(omit),*p])
r=pd.DataFrame(r,columns='rule budget A B gain low high omit_min omit_max fashion optdigits pendigits text'.split())
save(r,'paired')
print(r[(r.budget=='288')&(r.rule=='regular')].round(2).to_string(index=False))
print(r[(r.budget=='sameD')&(r.rule=='regular')][['A','B','gain']].round(2).to_string(index=False))
# targets by group and task. First eligible of four independently specified checkpoints.
out=[]
for (method,model),g in v[v.budget!='sameD'].groupby(['rule','model']):
 for task,h in [('macro',g),*g.groupby('task')]:
  q=h.groupby('budget').agg(score=('score','mean'),cost=('work','mean')).sort_values('cost')
  for y in [50,60,70]:
   hit=q[q.score>=y]
   out.append([method,model,task,y,hit.index[0] if len(hit) else None,hit.cost.iloc[0] if len(hit) else np.nan,q.score.max()])
o=pd.DataFrame(out,columns='rule model task target cap_M mean_work peak_test_for_audit_only'.split());save(o,'threshold')
print(o[(o.task=='macro')&(o.rule=='regular')].pivot(index='model',columns='target',values='cap_M').to_string())
# decomposition conditional on task and budget at the two matched optimizer settings
res=[]
for (task,b),g in d[(~d.supplement)&(~d.model.isin(['Vote','Delta']))].groupby(['task','budget']):
 x=g.pivot(index='model',columns=['option','seed'],values='score').to_numpy().reshape(-1,2,5)
 y=x-x.mean();sm=np.mean(y.mean((1,2))**2);sr=np.mean(y.mean((0,2))**2)
 sint=np.mean(y.mean(2)**2)-sm-sr
 tot=np.mean(y**2)
 res.append([task,b,sm,sr,sint,tot-sm-sr-sint,tot])
z=pd.DataFrame(res,columns='task budget model rate interaction residual total'.split());save(z,'anova')
print(z.groupby('budget').sum(numeric_only=True).apply(lambda x:x/x.total,axis=1).round(3))
print('tuning')
print(s[s.budget=='288'].pivot(index='model',columns='rule',values='score').round(1))
