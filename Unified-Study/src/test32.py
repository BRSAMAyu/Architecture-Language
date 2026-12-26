import numpy as np,pandas as pd,itertools,json,hashlib
from pathlib import Path
from scipy.stats import spearmanr
R=Path('results');D=Path('data/e32')
known=json.load(open(D/'checksums.json'));assert len(known)==2912
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
code=sha('src/pairs32.py');op=sha('src/operators.py')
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
assert not len(p) and len(r)==2912
assert r.groupby(['kind','h','seed']).init.nunique().max()==1 and r.groupby(['h','seed']).shared.nunique().max()==1
att=r[r.kind.str.startswith('att')];assert (att.groupby(['h','seed'])[['init','mm','P']].nunique()==1).all().all()
r.to_csv(R/'e32_runs.csv',index=False)
pd.DataFrame(grids,columns=['job','step','bits','error','F_matrix']).to_parquet('data/e32_grid.parquet',index=False)
