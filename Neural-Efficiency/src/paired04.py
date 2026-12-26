"""Validate all supplied weights and compare under matched BF16 evaluation."""
from pathlib import Path
import torch as t,pandas as pd,numpy as np,json,hashlib
P=Path('data/e04')
q=json.loads((P/'precision.json').read_text())
d=pd.read_csv('data/atg/run_live/live_curves.csv')
p=d[(d.task=='V')&d.model_id.isin([7,8])&(d.lr==.001)].copy()
rows=[];dev=[]
for j in p.itertuples():
    rows.append(['ATG','adamw','const',j.model_id,j.seed,j.step,j.actual_f,j.exposure,j.error_rate,j.nll_bits])
for f in sorted(P.glob('*.pt')):
    if f.stem not in q:continue
    a=q[f.stem]
    with f.open('rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==a['sha256']
    o=t.load(f,weights_only=True,map_location='cpu');m=o['meta']
    assert m['code']==hashlib.sha256(Path('src/cifar.py').read_bytes()).hexdigest()
    assert m['model_sha']==hashlib.sha256(Path('src/frozen_zoo.py').read_bytes()).hexdigest()
    assert t.isfinite(o['trace']).all() and o['k']==16875
    assert int(o['weights']['bn0.num_batches_tracked'])==16875
    for k,state in o['states'].items():assert int(state['bn0.num_batches_tracked'])==k
    ref=p[(p.seed==m['seed'])&(p.model_id==m['mid'])]
    init=ref[ref.step==0].iloc[0]
    assert abs(a['scores']['0']['bits']-init.nll_bits)<1e-4
    assert abs(a['scores']['0']['error']-init.error_rate)<1e-5
    # Same ATG accounting except for 12->4 operations per optimizer parameter for SGD, a proxy.
    geom=ref[ref.step==1].actual_f.iloc[0]
    cost=geom-(8*m['params'] if m['opt']=='sgd' else 0)
    dev.append([f.stem,m['seed'],m['idx_hash'],m['init'],m['params'],m['mac'],cost])
    for k,y in a['scores'].items():
        step=int(k)
        rows.append(['E04',m['opt'],m['schedule'],m['mid'],m['seed'],step,cost*step,m['B']*step,y['error'],y['bits']])
u=pd.DataFrame(dev,columns=['run','seed','index','init','params','MAC','ref'])
assert u.groupby('seed')[['index','init']].nunique().max().max()==1
u.to_csv('results/e04_integrity.csv',index=False)
df=pd.DataFrame(rows,columns='src opt schedule model seed step cost exposure error bits'.split())
df.to_csv('results/e04_curve.csv',index=False)
final=df[df.step==16875]
r=final.pivot(index=['opt','schedule','seed'],columns='model',values='error').dropna()*100
r['gap']=r[7]-r[8]
print(r.round(3))
r.to_csv('results/e04_pairs.csv')
print(r.groupby(['opt','schedule']).mean().round(3))
