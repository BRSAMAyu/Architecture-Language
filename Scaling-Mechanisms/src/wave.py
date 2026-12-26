"""Audit final Wave 6 receipts and pair two matched hybrids without selecting winners."""
from pathlib import Path
import hashlib,json,pandas as pd,numpy as np
R=Path('results')
root=Path('../Antigravity-Research/experiments/server_8h_v02')
w=root/'archives/wave6_complete_snapshot'
receipt=json.loads((w/'export_manifest.json').read_text())
hashes=[]
for f,rec in receipt['files'].items():
 p=w/f
 assert p.stat().st_size==rec['nbytes'] and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==rec['sha256'],f
 hashes.append([str(p),rec['nbytes'],rec['sha256']])
pd.DataFrame(hashes,columns=['path','bytes','sha256']).to_csv(R/'wave_receipts.csv',index=False)
m=json.loads((w/'wave6_manifests.json').read_text())
a=pd.read_csv(w/'wave6_curves.csv'); a['locator']=a.index+2
assert set(a.job)==set(m) and len(m)==receipt['sealed_runs']==260 and len(a)==receipt['n_curve_rows']==8540
assert not a.duplicated(['job','step']).any()
a=a.sort_values(['job','step'])
e=a.groupby('job').tail(1).copy()
for field in ['total','active']:
 e[field]=e.job.map(lambda j:m[j]['params'][field])
e['run_id']=e.job.map(lambda j:m[j]['run_id'])
assert e.run_id.nunique()==len(e)
e.to_csv(R/'wave_ends.csv',index=False)
keys=['task','scale','seed','world','lr','cap_f']
def arm(mid):return e[e.model_id==mid]
def join(i,j):
 return arm(i).merge(arm(j),on=keys,suffixes=('_d','_m'),validate='one_to_one')
h=join(51,52)
assert len(h)==len(arm(51))==len(arm(52))
x=pd.concat([h,join(45,46)])
probes=json.loads((w/'wave6_rich_probes.json').read_text())
def balance(job,step):
 pr=probes[job][-1]
 ls=pr['data']['moe']['layers']
 eff=[]
 for u in ls:
  p=np.asarray(u['loads'],dtype=float)/u['routed']
  assert abs(p.sum()-1)<1e-5
  eff.append(1/(p@p))
 return [pr['step'],pr['step']==step,np.mean(eff)]
z=[]
for v in x.itertuples():
 d=a[a.job==v.job_d];b=a[a.job==v.job_m]
 for r in [.25,.5,.75,1.]:
  F=min(v.actual_f_d,v.actual_f_m)*r
  def at(g,k):
   h=g[g.actual_f>0];assert h.actual_f.min()<=F<=h.actual_f.max()
   return np.interp(np.log(F),np.log(h.actual_f),h[k])
  z.append([*[getattr(v,k) for k in keys],v.job_d,v.job_m,v.model_id_d,*balance(v.job_m,v.step_m),r,F,v.actual_f_d/v.actual_f_m-1,v.exposure_d/v.exposure_m-1,v.total_m/v.total_d,v.active_m/v.active_d,at(d,'nll_bits'),at(b,'nll_bits'),at(d,'nll_bits')-at(b,'nll_bits'),at(d,'error_rate')-at(b,'error_rate'),v.nll_bits_d-v.nll_bits_m])
z=pd.DataFrame(z,columns=keys+['dense','moe','base_id','probe_step','final_probe','effective_experts','fraction','F','end_F_gap','end_D_gap','params_ratio','active_ratio','dense_loss','moe_loss','gap','err_gap','raw_last_gap'])
z.to_csv(R/'wave_matches.csv',index=False)
t=z[z.task.str.startswith(('V','W'))].copy()
t['domain']=np.where(t.task.str.startswith('W'),'language','vision')
u=t.groupby(['base_id','domain','fraction']).agg(n=('gap','size'),positive=('gap',lambda g:sum(g>0)),median=('gap','median'),lo=('gap','min'),hi=('gap','max'),positive_error=('err_gap',lambda g:sum(g>0)),raw_last_positive=('raw_last_gap',lambda g:sum(g>0))).reset_index()
u.to_csv(R/'wave_signs.csv',index=False)
print(u.to_string(index=False));print(t.groupby('domain')[['end_F_gap','end_D_gap','params_ratio','active_ratio']].agg(['min','max']).to_string())
