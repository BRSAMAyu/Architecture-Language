"""Does an architecture improve the price of scale or what each scale learns?"""
import pandas as pd,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path('results')
d=pd.read_csv('../Transfer-Scale/data/ttt_curves.csv')
out=[]
for (corpus,k),g in d.groupby(['corpus','ctx_K']):
 def arm(m):return g[g.method==m].sort_values('scale_order').set_index('scale_order')
 for m in ['TTT-Linear','TTT-MLP','Mamba']:
  a,b=arm(m),arm('TF')
  assert len(a)==len(b)==4
  if m!='Mamba':assert np.all(a.nominal_M==b.nominal_M) and np.all(a.recipe_B_tokens==b.recipe_B_tokens)
  for i in b.index:
   f=b.training_FLOPs_est.loc[i];p=a.training_FLOPs_est.loc[i];target=np.log(b.ppl_est.loc[i]);lp=np.log(a.ppl_est.loc[i])
   matched=np.exp(np.interp(target,np.log(a.ppl_est)[::-1],np.log(a.training_FLOPs_est)[::-1],left=np.nan,right=np.nan))
   out.append([corpus,k,m,i,b.nominal_M.loc[i],a.nominal_M.loc[i],[768,1024,1536,2048][i-1],target,lp,f,p,matched,f/p,p/matched,f/matched])
x=pd.DataFrame(out,columns='corpus K arm scale ref_M candidate_M ref_width L_ref L_candidate F_ref F_nom F_match price quality gain'.split())
x.to_csv(R/'matched_price.csv',index=False)
# two interior targets with a nominal same-size counterpart in every cell
w=[]
for (corpus,k,m),t in x.groupby(['corpus','K','arm']):
 u,v=t.iloc[1],t.iloc[2]
 ratio=v.F_ref/u.F_ref
 def diff(c):return np.log(v[c]/u[c])/np.log(ratio)
 w.append([corpus,k,m,*[diff(c) for c in ['gain','price','quality']],u.gain,v.gain,u.price,v.price,u.quality,v.quality])
q=pd.DataFrame(w,columns='corpus K arm kappa k_price k_quality G2 G3 P2 P3 Q2 Q3'.split())
assert np.allclose(q.kappa,q.k_price+q.k_quality)
q.to_csv(R/'price_change.csv',index=False)
print(q.query('arm!="Mamba"').round(3).to_string(index=False))
# Fit nominal price shape p=a+b*T/d without any candidate performance labels.
# Leave an entire size out; predict at the two interior sizes by using only other sizes' prices.
b=x[x.corpus=='Books'].copy();b['shape']=b.K*1024/b.ref_width
pred=[]
for m,t in b[b.arm!='Mamba'].groupby('arm'):
 for j in [2,3]:
  v=t[t.scale==j];train=t[t.scale!=j]
  slope,offset=np.polyfit(train['shape'],train.price,1)
  for r in v.itertuples():
   for method,p in [('shape',offset+slope*r.shape),('constant',train.price.median()),('same_context',train[train.K==r.K].price.median()),('known_price',r.price),('unit',1)]:
    pred.append([m,j,r.K,method,p,r.gain,100*abs(r.gain/p-1),100*abs(p/r.price-1)])
z=pd.DataFrame(pred,columns='arm scale K method predicted_gain actual_gain cost_ape price_ape'.split());z.to_csv(R/'price_test.csv',index=False)
print(z.groupby('method')[['cost_ape','price_ape']].agg(['median','mean']))
# Local slope beyond the loss floor: pairs of endpoints over a shared target interval.
# Independent check: change trimming and interpolate log loss vs raw loss.
a=pd.read_csv(R/'frontiers.csv');pairs=pd.read_csv(R/'pairs.csv')
r=[]
for v in pairs.itertuples():
 t=a[a.panel==v.panel];A=t[t.arm==v.arm];B=t[t.arm==v.ref]
 if not np.isfinite(v.loose):continue
 for trans,fn in [('identity',np.asarray),('log',np.log)]:
  def cost(x,l):return np.interp(fn(l),fn(x.loss.values[::-1]),np.log(x.F.values[::-1]))
  for trim in [0,.1,.2]:
   span=(v.loose-v.strict)/.8
   lo=v.loose+(.1-trim)*span;hi=v.strict-(.1-trim)*span
   bx=cost(B,[lo,hi]); ax=cost(A,[lo,hi])
   if bx[1]<=bx[0]:continue
   r.append([v.panel,v.arm,trans,trim,1-(ax[1]-ax[0])/(bx[1]-bx[0])])
r=pd.DataFrame(r,columns='panel arm interpolation trim kappa'.split());r.to_csv(R/'robust.csv',index=False)
print(r[r.panel.str.startswith('TTT')].kappa.agg(['min','max']))
# Independent OLMo resource allocation surfaces. Both axes normalized to enhance conditioning.
o=pd.read_csv('../Transfer-Scale/results/ladder_end.csv')
def estimate(g):
 def calc(t,x):
  e,a,b,u,v=t
  return e+a*(x.F.to_numpy()/1e10)**(-u)+b*(x.D.to_numpy()/1e10)**(-v)
 t=least_squares(lambda t:calc(t,g)-g.loss.to_numpy(),[g.loss.min()*0.6,.5,.5,.2,.25],bounds=([0,0,0,.01,.01],[g.loss.min(),20,20,2,2]),max_nfev=3000).x
 return t,lambda h:calc(t,h)
def surface(g):
 t,p=estimate(g);E,a,b,u,v=t
 return [E,u,v,u*v/(u+v),v/(u+v),np.mean(abs(p(g)-g.loss))]
res=[];tests=[]
for domain,allrows in o.groupby('domain'):
 g=allrows[~allrows.run.str.endswith('rerun')]
 for key in ['all',*sorted(g['shape'].unique())]:
  t=g[g['shape']!=key];res.append([domain,key,*surface(t)])
  if key=='all':continue
  h=g[g['shape']==key];fit,p=estimate(t)
  # controls: same E+a*C^-b fit only, and structural law, both omit one entire shape
  cf=least_squares(lambda q:q[0]+q[1]*(t.C.to_numpy()/1e20)**-q[2]-t.loss.to_numpy(),[t.loss.min()*0.6,1,.12],bounds=([0,0,.01],[t.loss.min(),20,2])).x
  cr=cf[0]+cf[1]*(h.C.to_numpy()/1e20)**-cf[2]
  for row,ph,pc in zip(h.itertuples(),p(h),cr):
   tests.append([domain,key,row.run,row.loss,ph,pc,abs(ph-row.loss),abs(pc-row.loss)])
s=pd.DataFrame(res,columns='domain omit floor a b gamma opt_price_share mae'.split());s.to_csv(R/'allocation.csv',index=False)
u=pd.DataFrame(tests,columns='domain omit run truth prediction cost_only error error_cost'.split());u.to_csv(R/'allocation_test.csv',index=False)
print(s.query('omit=="all"').round(4).to_string(index=False));print(u.groupby('domain')[['error','error_cost']].mean().round(4));print(u[['error','error_cost']].mean())
