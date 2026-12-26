"""Audit exported final training caps and score units, no edits to original runs."""
import pandas as pd,numpy as np,hashlib
from pathlib import Path
root=Path('data/atg')
out=Path('results')
plan=pd.concat([pd.read_csv(f) for f in sorted((root/'server_8h_v02').glob('matrix*.csv'))],ignore_index=True)
frames=[]
for f in [*sorted(root.glob('run*/*curves.csv')),root/'snapshot/run_wave5/wave5_curves.csv']:
    a=pd.read_csv(f)
    frames.append(a.assign(wave=f.parent.name,sha=hashlib.sha256(f.read_bytes()).hexdigest()))
d=pd.concat(frames,ignore_index=True)
x=d[d.is_gpu_parametric==1].copy()
x=x.merge(plan[['job','task','seed','model_id','scale','exposure_cap','cap_F']],on=['job','task','seed','model_id'],how='left',validate='m:1')
print('missing matches',x[x.scale.isna()].job.nunique())
x=x[x.scale.notna()].copy()
x['metric']=np.where(x.task.str.startswith(('W','S_')),'nll_bits','error_rate')
x['value']=np.where(x.metric=='nll_bits',x.nll_bits,x.error_rate)
assert not x.duplicated(['job','step']).any() and np.isfinite(x.value).all()
p=x[x.step>0].copy()
p['charge']=p.actual_f/p.step
p['unit']=p.exposure/p.step
z=p.groupby('job')[['charge','unit']].nunique()
assert z.charge.max()==1
p=p.sort_values('step').drop_duplicates('job',keep='last').copy()
p['budget_hit']=(p.exposure>=p.exposure_cap)|(p.actual_f>=p.cap_F)
p['excess']=(p.exposure-p.unit>=p.exposure_cap)|(p.actual_f-p.charge>=p.cap_F)
p.to_csv(out/'atg_checked.csv',index=False)
print(p.groupby('wave').agg(n=('job','size'),cap=('budget_hit','sum'),over=('excess','sum')))
print('unit shifts', (z.unit!=1).sum(),'NAs',p.exposure.isna().sum())
print(p[(p.metric=='nll_bits')&(p.task=='W512')].shape)
print('all exported',d.job.nunique(),len(d))
