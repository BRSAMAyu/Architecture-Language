from read_records import decode
import zipfile,pandas as pd,numpy as np,re
from pathlib import Path
z=zipfile.ZipFile('raw/xlstm_scaling_laws.zip');R=Path('results')
rows=[]
for f in z.namelist():
 if '/data/isoflop' not in f or not f.endswith('.pkl'):continue
 d=decode(z.read(f));ctx=int(re.search(r'ctx(\d+)',f)[1]);arm='xLSTM' if 'mlstm' in f else 'Transformer'
 for name,seq in d.items():
  for r0 in seq:
   r=r0['state'];s=r['summary'] or {};p=s.get('model/',{});q=s.get('dataset/',{})
   n=p.get('num_params');bs=q.get('global_batch_size');steps=q.get('num_train_steps');v=s.get('val/',{}).get('dclm_loss');k=s.get('_step')
   rows.append(dict(source=f.split('/')[-1],group=name,run=r['id'],label=r['name'],arm=arm,context=ctx,params=n,batch=bs,steps=steps,step=k,loss=v,main=not ('large_gbs' in f or 'chinchilla' in f)))
a=pd.DataFrame(rows)
a['loss']=pd.to_numeric(a.loss,errors='coerce');a['complete']=(a.steps==a.step)&(a.loss>0)&np.isfinite(a.loss)&(a.params>0)&(a.batch>0)
a['tokens']=a.batch*a.steps*a.context;a['F6']=6.*a.params*a.tokens
a.to_csv(R/'xlstm.csv',index=False)
print(a.groupby(['arm','main','context']).agg(n=('run','size'),complete=('complete','sum'),unique=('run','nunique')))
q=a[a.complete&a.main].drop_duplicates(['run'])
print(len(q),q.run.nunique(),q.label.nunique());print(q.groupby(['arm','context']).F6.agg(['min','max']))
o=[]
for ct,t in q.groupby('context'):
 for cap in [1e19,1.5e19,2e19,3e19,5e19,8e19]:
  if cap>t.groupby('arm').F6.max().min():continue
  for arm,h in t.groupby('arm'):
   g=h[h.F6<=cap].sort_values('loss')
   if not len(g):continue
   r=g.iloc[0];o.append(dict(ctx=ct,cap=cap,arm=arm,n=len(g),F6=r.F6,params=r.params,tokens=r.tokens,loss=r.loss,run=r.run))
p=pd.DataFrame(o);p.to_csv(R/'xlstm_proxy.csv',index=False)
print(p.pivot(index=['ctx','cap'],columns='arm',values='loss').round(3))
