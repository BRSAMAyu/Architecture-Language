import json,pandas as pd
from pathlib import Path
R=Path('results')
d=pd.read_csv(R/'r14_identification.csv')
j=pd.read_csv(R/'r14_jobs.csv')
u=j.merge(d,on='job',suffixes=('_c','_m'),validate='1:1')
assert len(u)==817
for a,b in [('task_c','task_m'),('model_id','model_m'),('lr_c','lr_m'),('scale_c','scale_m'),('seed_c','seed_m')]:assert (u[a]==u[b]).all(),a
f=json.load(open('../Antigravity-Research/experiments/server_8h_v02/results/unified_efficiency_law_audit.json'))['topology_features']
rows=[]
for r in u.itertuples():
 k=f'{r.tc}|{r.scale_c}|{r.model_id}'
 if k not in f:continue
 h=r.manifest
 m=json.load(open('data/r14_fix/blobs/'+h[:2]+'/'+h))
 rows.append(dict(job=r.job,feature=k,total=m['params']['total'],active=m['params']['active'],ft=f[k]['params_total'],fa=f[k]['params_active'],c_obs=r.actual_f/r.exposure,c_feature=f[k]['c_unit'],dup=r.dup))
a=pd.DataFrame(rows);a['diff']=a.c_feature/a.c_obs-1
a.to_csv(R/'r14_identity.csv',index=False)
print(len(a),a.feature.nunique(),sum(a.total!=a.ft),sum(a.active!=a.fa),sum(a['diff'].abs()>.01))
print(a[(a.total!=a.ft)|(a.active!=a.fa)|(a['diff'].abs()>.01)].groupby('feature')[['total','ft','active','fa','diff']].first().round(4).head(20))
print('coverage',set(f)-set(a.feature))
