import json,numpy as np,pandas as pd,hashlib
from pathlib import Path
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=Path('data/e27');check=json.loads((base/'checksums.json').read_text())
assert len(check)==768
code=sha(Path('src/routes27.py'))
rows=[]
for p,h in check.items():
 f=base/p;assert sha(f)==h
 with np.load(f) as w:
  m=json.loads(w['meta'].item())
  assert m['code']==code and w['trace'].shape==(512,3) and np.isfinite(w['trace']).all()
  z=w['rows'];assert z[-1,0]==512 and np.isfinite(z).all()
  assert np.isclose(w['test_bits'].mean(),z[-1,3])
  for l in z:
   rows.append({**m,'step':int(l[0]),'valid':l[1],'bits':l[3],'error':l[4]})
d=pd.DataFrame(rows);d.to_csv('results/e27_points.csv.gz',index=False)
cols=['ds','seed','h','lr','step']
assert d.groupby(cols)[['mm','init','idx_hash','P','subset_hash']].nunique().max().max()==1
assert (d.groupby(cols).size()==8).all()
r=d[d.step.isin([128,512])].pivot(index=cols+['skip'],columns=['b','c'],values='bits')
e=pd.DataFrame({'same_paths':r[2,1]-r[4,1],'more_paths':r[2,3]-r[4,3]})
e['interaction']=e.more_paths-e.same_paths
e['late_gain']=(e.same_paths+e.more_paths)/2
e=e.reset_index()
e.to_csv('results/e27_paired.csv',index=False)
rng=np.random.default_rng(192)
results=[]
for (ds,k,skip),g in e.groupby(['ds','step','skip']):
 for m in ['same_paths','more_paths','interaction','late_gain']:
  v=g.groupby('seed')[m].mean().values;assert len(v)==12
  lo,hi=np.quantile(rng.choice(v,(10000,len(v))).mean(1),[.025,.975])
  results.append(dict(ds=ds,step=k,skip=skip,metric=m,mean=v.mean(),lo=lo,hi=hi,positive=(v>0).sum()))
s=pd.DataFrame(results);s.to_csv('results/e27_summary.csv',index=False)
print(s.query('step==512').round(5).to_string(index=False))
