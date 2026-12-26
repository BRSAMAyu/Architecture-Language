from operators import Model,kinds
import torch as t,numpy as np,hashlib,pandas as pd,json
from pathlib import Path
from itertools import product
from scipy.stats import spearmanr
from predict import fit
R=Path('results');D=Path('../Neural-Efficiency');t.set_num_threads(2)
t.manual_seed(1955);t.use_deterministic_algorithms(True)
meta=pd.read_csv(D/'results/e14_meta.csv.gz');curve=pd.read_csv(D/'results/e14_curve.csv.gz')
assert set(meta.code)=={hashlib.sha256(Path('src/operators.py').read_bytes()).hexdigest()}
out=[]
for ds,c,h,seed in product(['cifar8','text'],[0],[32,64],range(20400,20408)):
 im=ds=='cifar8';c=10 if im else 27
 f=D/'data'/('cifar8.npz' if im else 'letters_wt.npz')
 assert set(meta[meta.ds==ds].source)=={hashlib.sha256(f.read_bytes()).hexdigest()}
 with np.load(f) as z:
  rng=np.random.default_rng(seed+321);ids=rng.choice(len(z['arr_1']),512,replace=False)
  x=t.tensor(z['arr_0'][ids]).float();y=t.tensor(z['arr_1'][ids]).long()
 if im:x=x.transpose(1,2).reshape(-1,8,24)
 v=t.nn.functional.one_hot(y,c).float();v=v-v.mean(0)
 shuff=v[rng.permutation(len(v))]
 for k in kinds:
  t.manual_seed(seed);m=Model(x.shape[-1],h,c,k)
  f=m(x);rms=(2*c/(c-1)*f.var(1,unbiased=False).mean()).sqrt().detach().item()
  rec=dict(ds=ds,h=h,kind=k,seed=seed,rms=rms)
  for label,q in [('real',v),('shuffle',shuff)]:
   g=t.autograd.grad(2*(q*f).sum(1).mean(),list(m.parameters()),retain_graph=label=='real')
   rec[label]=sum(w.double().abs().sum().item() for w in g)/(1+rms)
  out.append(rec)
p=pd.DataFrame(out);p.to_csv(R/'e34_probes.csv',index=False)
s=meta.merge(curve[curve.step.between(1,256)],on='job')
s['gain']=((1-s.test/np.log2(np.where(s.ds=='text',27,10)))/.9).clip(0,1)
s['area']=s.gain*np.log(s.groupby('job').step.shift(-1).fillna(256)/s.step)
q=s.groupby(['ds','n','kind','h','lr','job']).area.sum().groupby(level=[0,1,2,3,4]).mean().reset_index()
q['goal']=np.log(256)-q.area
key=['ds','kind','h']
q=q.merge(p.groupby(key,as_index=False)[['real','shuffle']].mean(),on=key)
a=pd.read_csv(R/'e29_predictions.csv').query('closed==0');m=fit();q['const']=a.logsteps.mean()
X=a.ll-a.ll.mean();q['lr_only']=a.logsteps.mean()+((X@a.logsteps)/(X@X+X.var(ddof=0)))*(np.log(q.lr)-a.ll.mean())
for k,u in [('real',q.real),('shuffle',q.shuffle),('ratio',q.real/q.shuffle)]:
 q['p_'+k]=m['intercept']+m['lr']*np.log(q.lr)+m['rho']*np.log(u)
q.to_csv(R/'e34_predictions.csv',index=False);rows=[]
for ds,d in q.groupby('ds'):
 for k in ['const','lr_only','p_real','p_shuffle','p_ratio']:
  e=abs(d.goal-d[k])
  ranks=[spearmanr(x.goal,x[k]).statistic for _,x in d.groupby(['h','n','lr']) if x[k].nunique()>1]
  rows.append(dict(ds=ds,method=k,n=len(d),mae=e.mean(),median=np.median(np.exp(e)),within1=(abs(np.exp(d[k]-d.goal)-1)<=.01).mean(),rank=np.mean(ranks) if ranks else np.nan))
d=pd.DataFrame(rows);print(d.round(4));d.to_csv(R/'e34_scores.csv',index=False)
