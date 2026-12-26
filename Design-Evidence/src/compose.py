from pathlib import Path
import numpy as np,pandas as pd,zipfile
R=Path('results')
z=zipfile.ZipFile('raw/scaling-exponents.zip')
for f in z.namelist():
 if f.endswith('.csv'):
  (R/('chen_'+f.split('/')[-1])).write_bytes(z.read(f))
df=pd.read_csv(R/'chen_fineweb_ladders.csv')
def tocurve(x,y):return lambda u: np.interp(u,x,y,left=np.nan,right=np.nan)
models={};slopes={}
for k,g in df.groupby('arm'):
 g=g.sort_values('compute_flops');assert g.val_loss.is_monotonic_decreasing
 x=np.log(g.compute_flops);y=np.log(g.val_loss)
 models[k]=tocurve(-y,x)
 slopes[k]=tocurve(x,-y)
D,B,G,BG,L,T,V,O='deep_vanilla','untied_2','deep_vanilla_grow','untied_grow','loop_2','loop_grow','vanilla','operator_1'
rows=[]
for k,m in models.items():
 for ref in [V,D,B,L,G]:
  for c in [1e18,3e18,1e19,3e19,1e20]:
   target=slopes[ref](np.log(c));v=m(target)
   if np.isfinite(v):rows.append(dict(arm=k,ref=ref,B=c,target=np.exp(-target),cost=np.exp(v),gain=c/np.exp(v)))
r=pd.DataFrame(rows);r.to_csv(R/'chen_gains.csv',index=False)
print(r[r.ref==V].pivot(index='arm',columns='B',values='gain').round(3))
out=[]
for test,a,b,base in [('combine',B,G,D),('growth_from_untied',L,BG,B),('growth_from_tied',B,T,L)]:
 dest={'combine':BG,'growth_from_untied':T,'growth_from_tied':BG}[test]
 for q in df[df.arm==dest].itertuples():
  t=-np.log(q.val_loss);x,y,z0=[models[k](t) for k in [a,b,base]]
  if not np.isfinite([x,y,z0]).all():continue
  for method,p in [('compose',x+y-z0),('a_only',x),('b_only',y),('average',(x+y)/2),('base',z0)]:
   out.append(dict(test=test,a=a,b=b,ref=base,actual=dest,depth=q.depth,loss=q.val_loss,method=method,F=q.compute_flops,pred=np.exp(p),signed_pct=100*np.expm1(p-np.log(q.compute_flops))))
t=pd.DataFrame(out);t['ape']=abs(t.signed_pct);t.to_csv(R/'composition.csv',index=False)
print(t.groupby(['test','method']).ape.agg(['size','mean','median','max']).round(2))
# Predict cost at an unseen target using only points with budgets <= 1e19.
out=[]
for k,g in df.groupby('arm'):
 if k==V:continue
 train=df[df.compute_flops<=1e19]
 def small(arm):
  data=train[train.arm==arm].sort_values('compute_flops')
  return tocurve(-np.log(data.val_loss),np.log(data.compute_flops))
 # Gain at low-budget reference targets. Evaluate on independently observed high arm targets vs full reference.
 tr=train[train.arm==V].copy();tr['log_cost']=small(k)(-np.log(tr.val_loss))
 tr=tr.dropna()
 if len(tr)<2:continue
 a=np.log(tr.compute_flops/1e18);b=np.log(tr.compute_flops)-tr.log_cost
 for v in g[g.compute_flops>1e19].itertuples():
  zref=models[V](-np.log(v.val_loss))
  if not np.isfinite(zref):continue
  for tag,p in [('flat_mean',b.mean()),('flat_last',b.iloc[-1]),('trend',np.polyval(np.polyfit(a,b,1),zref-np.log(1e18))),('unit',0)]:
   out.append(dict(arm=k,nfit=len(a),test_depth=v.depth,method=tag,loss=v.val_loss,ref=np.exp(zref),pred_gain=np.exp(p),gain=np.exp(zref)/v.compute_flops,pred=np.exp(zref-p),cost=v.compute_flops,ape=100*abs(np.exp(zref-p)/v.compute_flops-1)))
u=pd.DataFrame(out);u.to_csv(R/'transport.csv',index=False);print(u.groupby('method').ape.agg(['size','mean','median','max']).round(2))
print(t.query('method=="compose" and test=="combine"')[['depth','loss','signed_pct']])
