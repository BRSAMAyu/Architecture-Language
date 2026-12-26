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
from torch.nn.functional import cross_entropy
rows=[]
for ds,seed in product(['cifar8','text'],range(31200,31216)):
 im=ds=='cifar8';c=10 if im else 27
 f=D/'data'/('cifar8.npz' if im else 'letters_wt.npz')
 with np.load(f) as z:
  rng=np.random.default_rng(seed+562);ids=rng.choice(len(z['arr_1']),256,replace=False)
  x=t.tensor(z['arr_0'][ids]).float();y=t.tensor(z['arr_1'][ids]).long()
 if im:x=x.transpose(1,2).reshape(-1,8,24)
 yr=t.cat([z[rng.permutation(128)] for z in y.chunk(2)])
 for k,h in product(kinds,[32,64]):
  t.manual_seed(seed);m=Model(x.shape[-1],h,c,k)
  rec=dict(ds=ds,h=h,kind=k,seed=seed);theta=t.cat([v.detach().flatten() for v in m.parameters()]).double()
  f=m(x)
  for label,q in [('real',y),('shuffle',yr)]:
   a,b=[t.cat([g.flatten() for g in t.autograd.grad(cross_entropy(j,l),list(m.parameters()),retain_graph=True)]).double() for j,l in zip(f.chunk(2),q.chunk(2))]
   def upd(g):return g/(g.abs()+1e-8)+.01*theta
   rec[label]=((a@upd(b)+b@upd(a))/(2*np.log(c))).item()
  rows.append(rec)
p=pd.DataFrame(rows);p.to_csv(R/'e35_probes.csv',index=False)
key=['ds','h','kind'];i=key+['lr','n']
q=pd.read_csv(R/'e34_predictions.csv')[i+['goal']].merge(p.groupby(key,as_index=False)[['real','shuffle']].mean(),on=key)
u=curve[curve.step<=1].pivot(index='job',columns='step',values='test').merge(meta,on='job')
u['first']=(u[0]-u[1])/np.log2(np.where(u.ds=='text',27,10))
q=q.merge(u.groupby(i,as_index=False)[['first','P','mm']].mean(),on=i)
q['family']=q.kind.replace({'att1':'attention','att4':'attention'});q['diff']=q.real-q.shuffle
basic=[]
for k in ['h','P','lr','n']:
 q['log'+k]=np.log(q[k]);basic.append('log'+k)
out=[]
for ds in q.ds.unique():
 te=q[q.ds==ds]
 for tag,cols in dict(price=[],basic=basic,real=basic+['real'],shuffle=basic+['shuffle'],diff=basic+['diff']).items():
  for f,v in te.groupby('family'):
   tr=q[(q.ds!=ds)&(q.family!=f)];A=tr[cols].values;T=v[cols].values
   mu=A.mean(0);sd=A.std(0);sd[sd<1e-10]=1
   A=(A-mu)/sd;T=(T-mu)/sd;z=tr.goal.values
   w=np.linalg.solve(A.T@A+np.eye(len(cols)),A.T@(z-z.mean()))
   q.loc[v.index,'p_'+tag]=T@w+z.mean()
  v=q.loc[te.index];e=(v['p_'+tag]-v.goal).abs()
  y=v.lr*v[tag] if tag in ['real','shuffle','diff'] else None
  out.append(dict(test=ds,spec=tag,n=len(v),mae=e.mean(),med=np.exp(e).median(),first_rho=spearmanr(y,v['first']).statistic if y is not None else np.nan,first_group_rank=np.mean([spearmanr(t[tag],t['first']).statistic for _,t in v.groupby(['lr','n','h'])]) if y is not None else np.nan))
q.to_csv(R/'e35_predictions.csv',index=False);s=pd.DataFrame(out);s.to_csv(R/'e35_scores.csv',index=False);print(s.round(4))
