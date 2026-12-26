import pandas as pd,numpy as np
from itertools import combinations
from math import log2
def read(s):return pd.read_csv(s+".csv",dtype={"budget":float})
def save(d,s):d.to_csv('results/'+s+'.csv',index=False,float_format='%.10g')
# each query-conditioned read vector has length m; q = maximum independent query degrees.
def profile(*parts):
 # (layer proportion, mixing slots, dimension of query)
 w,m,q=np.array(parts,float).T
 assert np.isclose(w.sum(),1) and min(m)>=1
 r=np.minimum(m-1,q)
 return np.array([w@(r/m),w@np.log2(1+r),w@np.log2(m), (w@r)/(w@m),w@(np.log2(1+r)/m)])
features=['density','rank','slots','pooled','log_density']
def att(d,t):return profile((1,t,d))
def interp(z,x,y):return np.interp(z,x,y)
# all costs log2; use log loss or log perplexity as plotted; no extrapolation
def crossing(g,y,mode):
 a=g.quality.to_numpy();x=g.cost.to_numpy()
 assert (np.diff(x)>0).all() and (np.diff(a)<0).all()
 if y>a[0] or y<a[-1]:return np.nan
 if mode=='grid':return x[a<=y].min()
 if mode=='linear':return interp(y,a[::-1],x[::-1])
 return 2**interp(log2(y),np.log2(a[::-1]),np.log2(x[::-1]))
t=read('results/tuned')
# Optimization opportunity under equal search rules
acc=[]
for rule,g in t.groupby('rule'):
 p=g.groupby('budget')[['Q','O']].min().reset_index()
 for y in [2.8,2.9,3,3.1,3.2,3.3,3.4]:
  for mode in ['log','linear','grid']:
   def cost(f):return crossing(p.rename(columns={'budget':'cost',f:'quality'}),y,mode)
   acc.append([rule,y,mode,cost('Q'),cost('O'),cost('O')/cost('Q')])
u=pd.DataFrame(acc,columns='rule loss mode Q O ratio'.split());save(u,'tuning_ratios')
print(u.query('mode=="log"').groupby('rule').ratio.agg(['min','median','max']).round(3))
# within-depth equal-FLOP Q/O contrasts; Q-DN 128-d vector reads and O window 4096
a=read('data/arch_best')
curves=[]
for v in a.itertuples():
 f=v.family
 if f=='Q':p=profile((.75,128,128),(.25,8192,256))
 else:
  h={8:64,12:96,16:64,20:80,24:64,28:64}[v.depth]
  p=profile((.75,4096,h),(.25,8192,h))
 curves.append(['ArchSpace','Dolma',8,str(v.depth),f,v.budget,v.loss,*p])
# 8K corpus × tokenization diagnostics (same FLOPs)
mad=read('data/mad')
r=[]
for dom,g in mad.groupby('domain'):
 z=g.pivot(index='cost',columns='method',values='ppl')
 for b in z.index[:4]:
  r.append([dom,b,z.loc[b,'TF'],z.loc[b,'Hyena'],np.log2(z.loc[b,'Hyena']/z.loc[b,'TF'])])
r=pd.DataFrame(r,columns='domain budget TF Hyena TF_gain_bits'.split());save(r,'domain')
print(r.round(4))
# actual curves for fixed designs across budgets
for v in read('data/griffin').itertuples():
 # 2 recurrent blocks per 1 local; idealized periodic composition
 p={'MQA':att(128,2048),'Hawk':profile((1,1,0)),'Griffin':profile((2/3,1,0),(1/3,1024,128))}[v.method]
 curves.append(['Griffin','MassiveText',2,'all',v.method,v.cost,v.loss,*p])
tt=read('data/ttt_curves')
for v in tt.itertuples():
 if v.method not in ['TF','TTT-Linear','TTT-MLP','Mamba']:continue
 h=[64,64,96,64][v.scale_order-1]
 p={'TF':att(h,v.ctx_K*1024),'Mamba':profile((1,16,16)),'TTT-Linear':profile((1,h,h)),'TTT-MLP':profile((1,4*h,h))}[v.method]
 curves.append(['TTT',v.corpus,v.ctx_K,'all',v.method,v.training_FLOPs_est,v.ppl_est,*p])
# stress test: MAD, pure mixers only. Common 8K schedule. Static Hyena read kernel, input/output gates excluded.
for v in mad.itertuples():
 if v.method not in ['TF','Mamba','Hyena']:continue
 p={'TF':att(64,8192),'Hyena':profile((1,8192,0)),'Mamba':profile((1,16,16))}[v.method]
 curves.append(['MAD',v.domain,8,'all',v.method,v.cost,v.ppl,*p])
df=pd.DataFrame(curves,columns='paper task K stratum family cost quality'.split()+features)
save(df,'scored')
pairs=[]
for (paper,task,K,stratum),d in df.groupby(['paper','task','K','stratum']):
 for fa,fb in combinations(sorted(d.family.unique()),2):
  A=d[d.family==fa].sort_values('cost');B=d[d.family==fb].sort_values('cost')
  lo=max(A.quality.min(),B.quality.min());hi=min(A.quality.max(),B.quality.max())
  if lo>=hi: continue
  for quant in [.25,.5,.75]:
   y=lo**quant*hi**(1-quant)
   def s(g):return g[features].mean().values # architecture panel, never access target loss
   diff=s(A)-s(B)
   for how in ['log','linear','grid']:
    x,z=crossing(A,y,how),crossing(B,y,how)
    pairs.append([paper,task,K,stratum,fa,fb,quant,y,how,x,z,np.log2(z/x),*diff])
pairs=pd.DataFrame(pairs,columns='paper task K stratum A B quant target mode cost_A cost_B log_gain'.split()+features)
save(pairs,'iso')
# equal study weight, equal row weight within paper. no family names, no task or test data in a score.
def evaluate(d,cols):
 d=d.copy(); X=d[cols].to_numpy();y=d.log_gain.to_numpy();pred=np.zeros(len(d)); wins=np.zeros(len(d))
 for hold in d.paper.unique():
  val=(d.paper==hold).to_numpy();tr=~val
  w=1/np.sqrt(d[tr].groupby('paper').paper.transform('size').values)
  co=np.linalg.lstsq(X[tr]*w[:,None],y[tr]*w,rcond=None)[0]
  pred[val]=X[val]@co
 d['prediction']=pred
 d['sse']=(pred-y)**2;d['zero']=y**2;d['mae']=abs(pred-y);d['correct']=.5+.5*np.sign(pred*y);d['raw']=.5+.5*np.sign(X[:,0]*y)
 return d
allout=[]
for (how,q),d in pairs.groupby(['mode','quant']):
 if how=='grid':continue
 for col in [[k] for k in features]+[['density','rank'],['density','rank','slots']]:
  res=evaluate(d,col)
  if how=='log' and q==.5 and col==['density']:save(res,'heldout')
  for label,sub in [*res.groupby('paper'),('macro',res)]:
   g=sub.groupby('paper')[['sse','zero','mae','raw','correct']].mean().mean()
   allout.append([how,q,'+'.join(col),label,len(sub),g.raw,g.correct,g.mae,2**g.mae,1-g.sse/g.zero])
a=pd.DataFrame(allout,columns='mode quant score test n raw_sign fitted_sign MAE_log2 typical_factor skill'.split());save(a,'transfer')
print(a.query('mode=="log" and quant==0.5 and (score=="density" or test=="macro")').round(3).to_string(index=False))
print(a.query('test=="macro" and score=="density"').round(3).to_string(index=False))
print(pairs.query('quant==0.5 and mode=="log"').groupby(['paper','A','B']).log_gain.agg(['min','median','max']).round(3))
# Calibration benchmark without using model names as inputs. Fraction of direct softmax attention versus other mixers.
def workrow(x):
 n=x.family
 k=x.K*1024
 if n=='O':return 1.,.25*8192+.75*4096
 if n=='Q':return .25,.25*8192
 if n=='Griffin':return 1/3,1024/3
 if n in ('MQA','TF'):return 1.,k
 return 0.,0.
df[['attn','exposures']]=[workrow(x) for x in df.itertuples()]
df['logp']=np.log2(1+df.exposures/12288)
# optimistic, causal pair score plus aggregation vs 12d^2 dense reference at d=1024
aos=[]
for (how,q),d in pairs.groupby(['mode','quant']):
 if how=='grid':continue
 d=d.copy()
 def ex(x):
  g=df[(df.paper==x.paper)&(df.K==x.K)&(df.task==x.task)&(df.stratum==x.stratum)]
  return g[g.family==x.B][['attn','logp']].mean().values-g[g.family==x.A][['attn','logp']].mean().values
 d[['neg_attn','work']]=[ex(x) for x in d.itertuples()]
 for cols in [['density'],['neg_attn'],['work'],['work','density'],['neg_attn','density'],['work','neg_attn']]:
  res=evaluate(d,cols)
  for lab,sub in [*res.groupby('paper'),('macro',res)]:
   g=sub.groupby('paper')[['sse','zero','mae','raw','correct']].mean().mean()
   aos.append([how,q,'+'.join(cols),lab,len(sub),g.raw,g.correct,g.mae,2**g.mae,1-g.sse/g.zero])
ab=pd.DataFrame(aos,columns=a.columns);save(ab,'baselines')
print(ab.query('mode=="log" and quant==.5 and test=="macro"').round(3).to_string(index=False))
