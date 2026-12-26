import numpy as np,pandas as pd,itertools,json,hashlib
from pathlib import Path
from scipy.stats import spearmanr
R=Path('results');D=Path('data/e29')
known=json.load(open(D/'checksums.json'));assert len(known)==4032
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
code=sha('src/pairs29.py');op=sha('src/operators.py')
probes=[];t=[];grids=[]
for filename,h in known.items():
 f=D/filename;assert sha(f)==h
 with np.load(f) as z:
  d=json.loads(z['meta'].item());assert d['code']==code and d['op']==op
  if d['lr']==0:probes.append(d);continue
  a=z['grid'];step,L,E=a.T; assert step[-1]==256 and np.isfinite(a).all()
  assert np.allclose(E,(((z['logits']>0)!=((np.array(list(itertools.product([-1.,1.],repeat=8)))[np.prod(np.array(list(itertools.product([-1.,1.],repeat=8))),axis=1)<0][:,[d['i'],d['j']]].prod(1))>0))).mean(1))
  keep=np.clip((1-L[1:-1])/.9,0,1)
  area=keep@np.diff(np.log(step[1:]))
  good=E<=.10;x=np.where(good[1:]&good[:-1]&(step[:-1]>0))[0]
  d.update(logsteps=np.log(256)-area,logcost=np.log(d['mm']*256)-area,hit=float(len(x)>0),firstF=d['mm']*step[x[0]] if len(x) else np.nan,enderr=E[-1],endbits=L[-1],area=area)
  t.append(d)
  grids.extend((d['job'],int(i),l,er,d['mm']*int(i)) for i,l,er in a)
p=pd.DataFrame(probes);r=pd.DataFrame(t)
pairs=list(itertools.combinations(range(8),2))
assert len(p)==1344 and len(r)==2688 and set(p.seed).isdisjoint(r.seed)
assert r.groupby(['kind','h','seed']).init.nunique().max()==1 and r.groupby(['h','seed']).shared.nunique().max()==1
assert r.groupby(['kind','h','lr','seed']).mm.nunique().max()==1
r.to_csv(R/'e29_runs.csv',index=False);p.to_csv(R/'e29_probe.csv',index=False)
pd.DataFrame(grids,columns=['job','step','bits','error','F_matrix']).to_parquet('data/e29_grid.parquet',index=False)
key=['kind','h','i','j']
a=r.groupby(key+['lr','P','mm'],as_index=False)[['logsteps','logcost','hit','enderr','endbits']].mean().merge(p.groupby(key,as_index=False).kappa.mean(),on=key,validate='m:1')
a['dist']=a.j-a.i;a['fold']=[pairs.index((i,j))%4 for i,j in zip(a.i,a.j)]
a['family']=a.kind.replace({'att1':'attention','att4':'attention'})
a['closed']=((a.kind=='conv')&(a.dist>2)).astype(int)
a['logk']=np.log(a.kappa.clip(lower=1e-12));a['lh']=np.log(a.h);a['ln']=np.log(a.P);a['ll']=np.log(a.lr)
basic=['lh','ll','ln','dist'];out=[]
def predict(A,target,tag,cols,elig):
 mat=A[cols].to_numpy(float);y=A[target].values;pred=np.full(len(y),np.nan)
 for family,fold in itertools.product(A.family.unique(),range(4)):
  tr=((A.family!=family)&(A.fold!=fold)&elig).to_numpy()
  te=((A.family==family)&(A.fold==fold)&elig).to_numpy()
  if not te.any():continue
  sd=mat[tr].std(0);sd[sd<1e-8]=1
  z=(mat-mat[tr].mean(0))/sd
  b=np.linalg.solve(z[tr].T@z[tr]+np.eye(len(cols)),z[tr].T@(y[tr]-y[tr].mean()))
  pred[te]=y[tr].mean()+z[te]@b
 return pred
for pool,elig in [('all',a.closed>=0),('reachable',a.closed==0)]:
 for tag,cols in [('price',[]),('basic',basic),('reach',basic+['closed']),('alignment',basic+['closed','logk']),('kappa',['logk'])]:
  pred=predict(a,'logsteps',tag,cols,elig);a[pool+'_'+tag]=pred
  for family,b in [('pooled',a[elig]),*a[elig].groupby('family')]:
   ix=b.index;v=pred[ix];yl=b.logsteps.to_numpy();err=abs(v-yl)
   out.append(dict(pool=pool,model=tag,family=family,n=len(b),mae=err.mean(),medfactor=np.median(np.exp(err)),p90=np.percentile(np.exp(err),90),within1=(abs(np.exp(v-yl)-1)<=.01).mean(),rho=spearmanr(v+np.log(b.mm),b.logcost).statistic,impossible=((v<0)|(v>np.log(256))).sum()))
z=pd.DataFrame(out)
z.to_csv(R/'e29_holdout.csv',index=False);a.to_csv(R/'e29_predictions.csv',index=False)
s=a.groupby(['kind','closed']).agg(n=('hit','size'),hit=('hit','mean'),geom_steps=('logsteps',lambda v:np.exp(v.mean())),med_k=('kappa','median'),end=('enderr','mean')).reset_index();s.to_csv(R/'e29_gates.csv',index=False)
print(s.round(6).to_string(index=False));print(z[z.family=='pooled'].round(4).to_string(index=False))
print(z.query('pool=="reachable" and family!="pooled"').pivot(index='family',columns='model',values='mae').round(4))
