import pandas as pd,numpy as np,hashlib,json,zipfile,collections,re
from scipy.optimize import curve_fit
from pathlib import Path
R=Path("results");G=Path("raw/Experimental_Progress")
idx=[];frames=[];seen=set()
z=zipfile.ZipFile('raw/Experimental_Progress.zip')
for k in z.namelist():
 if not k.endswith('.csv'):continue
 rel=k.split('/',1)[1];f=G/rel;b=z.read(k);assert f.read_bytes()==b
 h=hashlib.sha256(b).hexdigest()
 cols=b.split(b'\n')[0]
 good=all(i in cols for i in (b'validation_loss',b'total_flops_profiler',b'step',b'tokens',b'theoretical_flops'))
 idx.append(dict(source=rel,sha=h,shape_ok=good))
 if good and h not in seen:
  d=pd.read_csv(f,on_bad_lines='error')
  d=d[['step','validation_loss','training_loss','total_flops_profiler','theoretical_flops','tokens']].apply(pd.to_numeric,errors='coerce').astype('float64')
  frames.append(d.assign(sha=h,line=np.arange(len(d))+2));seen.add(h)
x=pd.concat(frames,ignore_index=True).rename(columns={'validation_loss':'loss','total_flops_profiler':'F','theoretical_flops':'F6'})
x.to_parquet(R/'all_curves.parquet',index=False)
idx=pd.DataFrame(idx);idx.to_csv(R/'curve_index.csv',index=False)
print('csv,headers,unique,points',len(idx),idx.shape_ok.sum(),len(seen),len(x))
p=idx.set_index('source').sha.to_dict()
def grab(group,folder):
 sel=idx[idx.source.str.startswith(folder+'/')].copy()
 sel=sel[sel.source.str.endswith('d.csv')];sel['dim']=sel.source.str.extract(r'/(\d+)d.csv$').astype(int)
 sel['arm']=group;return sel
w=[32,48,64,80,96,112,128,160,192,224,256]
dirs={'modern':'x1_modern_all_lr_trend','retro':'x1_all_lr_historical_trend','lstm':'x1_lstm_layer1_lr_trend','lstm2':'x2_lstm_layer2_lr_trend'}
s=pd.concat([grab(g,'new_experiments_folder_1/'+k) for g,k in dirs.items()])
s['included']=s.apply(lambda r:r['dim'] in (w+[288,320,352,384] if r.arm.startswith('lstm') else w) and not (r.arm=='retro' and r['dim']==128),axis=1)
s.to_csv(R/'scale_manifest.csv',index=False)
a=x.merge(s[s.included],on='sha');print(a.groupby('arm').agg(n=('sha','nunique'),steps=('F','size'),minL=('loss','min'),maxF=('F','max'),maxD=('tokens','max')))
print('nulls',a.isna().sum().to_dict())
a=a.sort_values(['arm','dim','step']);assert a.groupby('sha').step.apply(lambda u:u.is_monotonic_increasing).all()
a.to_parquet(R/'C4.parquet',index=False)
def pareto(d,f):
 t=d[d[f].between(1e16,1e17)&np.isfinite(d.loss)].sort_values([f,'loss']).drop_duplicates(f)
 return t[t.loss<t.loss.cummin().shift(fill_value=np.inf)]
fits=[];hits=[];caps=[]
def fit(d,f,E):
 u=pareto(d,f);x0=u[f].values/1e16;target=u.loss.values-E
 (coef,beta),_=curve_fit(lambda x,A,b:A*x**(-b),x0,target,p0=(3,.09),maxfev=10000)
 return dict(points=len(u),used=u['dim'].nunique(),A=coef*(1e16**beta),beta=beta,at16=coef,lo=u[f].min(),hi=u[f].max())
def target_table(d,f,arm,variant):
 for order in [1,2]:
  mx=d.groupby('sha').loss.transform(lambda v:v.rolling(order).max())
  for y in np.arange(43,65)*.1:
   u=d[mx<=y+1e-10].sort_values([f,'step'])
   r=dict(arm=arm,account=f,order=order,target=round(y,1),variant=variant)
   if len(u):
    z=u.iloc[0];r.update(cost=z[f],width=z['dim'],exposure=z.tokens,sha=z.sha,step=z.step)
   hits.append(r)
for arm,d in a.groupby('arm'):
 for f in ['F','F6']:
  for E in [1.68,1.9,2.01]:
   for omit in [0,*d['dim'].unique()] if E==1.9 else [0]:
    fits.append(dict(arm=arm,account=f,E=E,omit=omit,**fit(d[d['dim']!=omit],f,E)))
  target_table(d,f,arm,'main')
  if arm=='retro':target_table(x.merge(s[(s.arm=='retro')&s['dim'].isin(w)],on='sha').sort_values(['sha','step']),f,arm,'include128')
  for B in [1e15,3e15,1e16,3e16,1e17]:
   for D in [1e8,2.5e8,5e8,1e9,2e9]:
    u=d[(d[f]<=B)&(d.tokens<=D)&np.isfinite(d.loss)].sort_values('loss')
    if len(u):
     r=u.iloc[0];caps.append(dict(arm=arm,account=f,budget=B,token_cap=D,loss=r.loss,tokens=r.tokens,spent=r[f],width=r['dim'],sha=r.sha,step=r.step))
z=pd.DataFrame(fits);z.to_csv(R/'exponents.csv',index=False);print(z.query('E==1.9 and omit==0').round(4).to_string(index=False))
z=pd.DataFrame(hits);z.to_csv(R/'targets.csv',index=False)
t=z.query('variant=="main" and order==1 and account=="F"').pivot(index='target',columns='arm',values='cost');print((t/t[['modern']].values).loc[4.6:5.8].round(2))
pd.DataFrame(caps).to_csv(R/'dual_caps.csv',index=False)
# Paired repeat filenames, no assumption of independent samples at each checkpoint
sel=idx[idx.source.str.startswith('experimental_data_folder_backup_/alg_mult/')].copy()
sel[['treatment','seed']]=sel.source.str.extract(r'/64d_(.+)_(101|123|456|789).csv$')
sel=sel.dropna();m=x.merge(sel,on='sha').sort_values(['sha','step'])
m.to_parquet(R/'component_curves.parquet',index=False)
points=[]
for (t,seed),b in m.groupby(['treatment','seed']):
 for k in [5.2,5.3,5.4,5.5,5.6,5.7,5.8,6.0]:
  for f in ['F','F6']:
   u=b[b.loss<=k]
   points.append(dict(treatment=t,seed=seed,account=f,target=k,cost=(u[f].min() if len(u) else np.nan),min_loss=b.loss.min(),sha=b.sha.iloc[0]))
v=pd.DataFrame(points);v.to_csv(R/'components.csv',index=False)
print(v.query('target==5.3 and account=="F"').groupby('treatment').cost.agg(['count','median']))
