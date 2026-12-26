from pathlib import Path
import hashlib,json,numpy as np,pandas as pd,torch as t
from window24 import window
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=Path('data/e26')
check=json.loads((root/'checksums.json').read_text());assert len(check)==32
rows=[];points=[]
for p,h in check.items():
 x=root/p;assert sha(x)==h
 u=t.load(x,weights_only=True,map_location='cpu')
 m=u['meta'];assert m['clip']==m['aug']==1 and m['code']==sha(Path('src/replicate26.py'))
 j=m['geometry']['job'];seed=m['seed'];q=t.load(Path(f'data/e07/{j}_{seed}.pt'),weights_only=True,map_location='cpu')
 assert all(m[k]==q['meta'][k] for k in ['init','geometry','idx_hash','data','geometry_code','lr','opt','schedule','mac','params'])
 assert t.equal(q['eval'][0]['test']['pred'],u['eval'][0]['test']['pred'])
 assert int(u['weights']['bn0.num_batches_tracked'])==u['k']==16875 and t.isfinite(u['trace']).all()
 for b,v in enumerate([q,u]):
  for k,r in v['eval'].items():
   points.append(dict(job=j,depth=','.join(map(str,m['geometry']['depths'])),skip=m['mid'],seed=seed,aug=b,mask=m['aug_hash'],step=k,mac=m['mac'],F=k*128*6*m['mac'],err=round(100*r['test']['error'],2),nll=r['test']['nll'],val=r['val']['error']))
a=pd.DataFrame(points);assert a.groupby('seed')['mask'].nunique().max()==1
a.to_csv('results/e26_points.csv',index=False)
for (seed,dep,aug),g in a.groupby(['seed','depth','aug']):
 c=g[g.skip==0].mac.iloc[0]
 w=[];hit=[];term=[]
 for side,j in g[g.step>0].groupby('skip'):
  j=j.sort_values('step');L=j.err.values;F=j.F.values/(50000*6*c)
  w.append(window(L[None],F,2,42)[0])
  ix=np.where((L[1:]<=20)&(L[:-1]<=20))[0]
  hit.append(F[ix[0]] if len(ix) else np.nan);term.append(L[-1])
 rows.append(dict(seed=seed,depths=dep,aug=aug,area=np.exp(w[1]-w[0]),ratio=hit[0]/hit[1],gap=term[0]-term[1]))
d=pd.concat([pd.DataFrame(rows),pd.read_csv('results/e22_pairs.csv').query('clip==1')[['depths','aug','area','ratio','gap']].assign(seed=1709)])
d.to_csv('results/e26_pairs.csv',index=False)
out=[]
for s,j in d.groupby('seed'):
 for m in ['area','ratio','gap']:
  x=j.pivot(index='depths',columns='aug',values=m).dropna();v=x[1]-x[0] if m=='gap' else np.log(x[1]/x[0])
  out.append(dict(seed=s,metric=m,n=len(v),positive=sum(v>0),effect=v.mean() if m=='gap' else np.exp(v.mean())))
f=pd.DataFrame(out);f.to_csv('results/e26_summary.csv',index=False);print(f.round(4))
