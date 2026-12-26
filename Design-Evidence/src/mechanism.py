from predict import *
from pathlib import Path
import zipfile,json
z=zipfile.ZipFile('raw/scaling-exponents.zip');R=Path('results')
def get(name):return json.loads(z.read(next(f for f in z.namelist() if f.endswith('/'+name+'.json'))))
x=pd.DataFrame([dict(arm=k,**v) for k,l in get('ladders').items() for v in l]).rename(columns={'compute':'compute_flops','loss':'val_loss'})
x.to_csv(R/'ladders.csv',index=False)
p=x[x.arm=='dep'];o=[]
for k in ['deep_van','dep_nonorm','dep_nci','dep_noinject']:
 q=p.merge(x[x.arm==k],on=['depth','parameters','effective_depth','width','tokens','compute_flops'],suffixes=('','_ref'))
 q['improve_pct']=100*(1-q.val_loss/q.val_loss_ref);o.append(q)
a=pd.concat(o);a.to_csv(R/'matched_operator.csv',index=False)
print(a.groupby('arm_ref').improve_pct.agg(['size','min','median','max']))
all_tasks=[];scores=[];edu=get('fineweb_edu_ladders')
for k,l in get('downstream').items():
 for v in l:
  scores.append(['FineWeb',k,v['depth'],v['compute'],v['loss'],v['metrics']['full_core'],v['metrics']['answer_nll']])
  for t,y in v['task_nll'].items():all_tasks.append(['FineWeb',k,v['depth'],v['compute'],t,y,t in edu['tasks']])
for k,l in edu['arms'].items():
 for v in l:
  key={'vanilla':'van','untied_grow':'dep_grow'}[k]
  scores.append(['Edu',key,v['depth'],v['compute_flops'],v['val_loss'],v['core_accuracy'],v['core_nll']])
  raw=next(r['raw'] for r in get('fineweb_edu')['Vanilla' if key=='van' else 'Dep Grow'] if r['depth']==v['depth'])
  assert abs(raw['core_loss']-v['core_nll'])<1e-6 and all(abs(raw['losses'][t]-y)<1e-6 for t,y in v['task_nll'].items())
  for t,y in raw['losses'].items():all_tasks.append(['Edu',key,v['depth'],v['compute_flops'],t,y,t in edu['tasks']])
pd.DataFrame([edu['d26']]).to_csv(R/'d26.csv',index=False)
sc=pd.DataFrame(scores,columns='protocol arm depth compute_flops val_loss full_core answer_nll'.split());sc.to_csv(R/'downstream.csv',index=False)
task=pd.DataFrame(all_tasks,columns='protocol arm depth F task nll in17'.split());task.to_csv(R/'task_nll.csv',index=False)
print(task.groupby('protocol').agg({'task':'nunique','in17':'sum'}))
out=[]
def contrast(x,ref,k,protocol,metric):
 for cap in [1e18,1e19,1e20]:
  g=x[x.arm==ref].sort_values('compute_flops')
  y=np.exp(np.interp(np.log(cap),np.log(g.compute_flops),np.log(g[metric]),left=np.nan,right=np.nan))
  tmp=x[['arm','compute_flops',metric]].rename(columns={metric:'val_loss'})
  try:p=np.exp(at(tmp,k,y))
  except AssertionError:p=np.nan
  out.append([protocol,ref,k,metric,cap,y,p,cap/p])
for k in ['dep','dep_nonorm','dep_noinject','dep_nci','deep_van_grow','dep_grow']:contrast(x,'deep_van',k,'FineWeb','val_loss')
for k in ['k1_glr','k1_van_recipe','deeper_van','deeper_k1']:contrast(x,'van',k,'FineWeb','val_loss')
for protocol,f in sc.groupby('protocol'):
 for metric in ['val_loss','answer_nll']:contrast(f,'van','dep_grow',protocol,metric)
s=pd.DataFrame(out,columns='protocol ref arm metric Fref target Fcand gain'.split());s.to_csv(R/'mechanisms.csv',index=False)
print(s.pivot(index=['protocol','ref','arm','metric'],columns='Fref',values='gain').round(3))
# compare raw task losses at the same budget; never average across different task scales
u=[]
for (reg,t),df in task.groupby(['protocol','task']):
 for k in ['dep_grow','dep','k2','k1_glr']:
  for cap in [1e18,1e19,1e20]:
   vals=[]
   for arm in ['van',k]:
    a=df[df.arm==arm].sort_values('F')
    vals.append(np.interp(np.log(cap),np.log(a.F),a.nll,left=np.nan,right=np.nan) if len(a) else np.nan)
   if np.isfinite(vals).all():u.append([reg,t,k,cap,*vals,vals[1]<vals[0]])
m=pd.DataFrame(u,columns='protocol task arm cap van_nll nll win'.split());m['in17']=m.task.isin(edu['tasks']);m.to_csv(R/'task_check.csv',index=False)
print(m.groupby(['protocol','arm','cap']).win.agg(['size','sum']))
# Transport the gain, not the raw loss. Reference-only choice of targets in each corpus.
d=[]
for metric in ['val_loss','answer_nll']:
 for cap in sc[(sc.arm=='van')&(sc.protocol=='Edu')].compute_flops:
  row=[metric,cap]
  for name in ['FineWeb','Edu']:
   p=sc[sc.protocol==name][['compute_flops','arm',metric]].rename(columns={metric:'val_loss'})
   r=p[p.arm=='van'].sort_values('compute_flops')
   target=np.exp(np.interp(np.log(cap),np.log(r.compute_flops),np.log(r.val_loss),left=np.nan,right=np.nan))
   try:fcand=np.exp(at(p,'dep_grow',target))
   except AssertionError:fcand=np.nan
   row.extend([target,fcand,cap/fcand])
  d.append(row)
d=pd.DataFrame(d,columns='metric B T_FW C_FW G_FW T_Edu C_Edu G_Edu'.split())
d['pred']=d.B/d.G_FW;d['ape']=100*abs(d.pred/d.C_Edu-1);d['ape_unit']=100*abs(d.G_Edu-1)
d.to_csv(R/'transfer.csv',index=False)
print(d.groupby('metric')[['ape','ape_unit']].agg(['count','mean','max']))
print(d[['metric','B','G_FW','G_Edu','ape']].round(3))
