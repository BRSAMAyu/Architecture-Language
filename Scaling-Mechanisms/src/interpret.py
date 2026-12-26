from pathlib import Path
import pandas as pd,numpy as np
from scipy.optimize import least_squares
R=Path('results');de=Path('../Design-Evidence/results')
# Compute law summaries from paper-reported coefficients (not new experiments).
rows=[]
def append(paper,page,table,k,a,b,E):
 rows.append([paper,page,table,k,E,a,b,a*b/(a+b),b/(a+b),a/(a+b)])
for i,l in enumerate((de.parent/'txt/2502.05172.txt').read_text().split('\n'),1):
 v=l.replace('−','-').split()
 if len(v)==6 and v[-1]=='1.3637' and v[0].isdigit(): append('2502.05172',14,4,'E'+v[0],-float(v[2]),-float(v[4]),float(v[-1]))
for v in [('baseline',.3703,.6594,1.4439),('SMELT',.3892,.7011,1.4493)]:append('2609.01343',10,6,*v)
assert len(rows)==8
t=pd.DataFrame(rows,columns='paper page table_id arm floor a b gamma elasticity_a elasticity_b'.split())
t.to_csv(R/'coefficients.csv',index=False);print(t.round(5).to_string(index=False))
x=pd.read_csv(R/'matched_price.csv');x=x[(x.arm!='Mamba')].copy()
x['prediction']=1+x.K*1024/(6*x.ref_width)
x['ape_price']=100*abs(x.prediction/x.price-1);x['ape_cost']=100*abs(x.gain/x.prediction-1)
x.to_csv(R/'arithmetic.csv',index=False)
# How much of the final gap came from scaling? Exact log-accounting over shared reference budgets.
df=pd.read_csv(R/'frontiers.csv');out=[]
for tag in ['FineWeb','FineWebEdu','Dolma3','Griffin_MassiveText_2K','C4_F','C4_F6','W512_W3C']:
 g=df[df.panel==tag];ref=g.ref.iloc[0]
 c0,c1={'FineWeb':(1e18,8e19),'FineWebEdu':(1e18,8e19),'Dolma3':(3e18,1e20),'Griffin_MassiveText_2K':(4e18,3e21),'C4_F':(1e16,7e16),'C4_F6':(1e16,7e16),'W512_W3C':(3e14,1e15)}[tag]
 b=g[g.arm==ref]
 for m,t in g.groupby('arm'):
  if m==ref:continue
  def interp(c):return np.interp(np.log(c),np.log(b.F),b.loss,left=np.nan,right=np.nan)
  y0,y1=interp([c0,c1])
  a0,a1=np.exp(np.interp([y0,y1],t.loss.to_numpy()[::-1],np.log(t.F.to_numpy()[::-1]),left=np.nan,right=np.nan))
  g0,g1=c0/a0,c1/a1
  out.append([tag,ref,m,c0,c1,y0,y1,g0,g1,g1/g0,np.log(g1/g0)/np.log(c1/c0),np.log(g1/g0)/np.log(g1) if g1>1 and g0>=1 else np.nan])
v=pd.DataFrame(out,columns='panel ref arm B0 B1 y0 y1 G0 G1 amplification kappa log_share'.split())
v.to_csv(R/'attribution.csv',index=False);print(v.query('arm in ["modern","retro","dep_grow","k1_glr","k1_van_recipe","k2","deep_van","dep","Qwen3.5","Griffin","k2_grow","Modern-TF"]').set_index(['panel','arm'])[['G0','G1','amplification','kappa','log_share']].round(4))
# Same compute trajectory, one previously unmeasured size evaluated from smaller models.
f=pd.read_csv(de/'downstream.csv').query('protocol=="Edu"');x=pd.read_csv(de/'d26.csv').iloc[0]
o=[]
for metric in ['val_loss','answer_nll']:
 for cutoff in [1e19,5e19,1e21]:
  q=f[f.compute_flops<=cutoff];b=q[q.arm=='van'];t=q[q.arm=='dep_grow']
  def fit(v):
   c=np.log(v.compute_flops/1e18);y=v[metric]
   return least_squares(lambda r:r[0]+r[1]*np.exp(-c*r[2])-y,[y.min()*.65,1,.15],bounds=([0,0,.001],[y.min(),20,2])).x
  E=fit(b)[0];truth=x.val_loss if metric=='val_loss' else x.core_nll
  for name,e in [('fit_van',E),('zero',0),('half',.5*t[metric].min())]:
   if e>=min(t[metric].min(),truth):continue
   def proj(v):return np.polyfit(np.log(v.compute_flops/1e18),np.log(v[metric]-e),1)
   beta,ic=proj(t);coef=proj(b)[0]
   for method,m,offset in [('own_slope',beta,ic),('same_slope',coef,np.mean(np.log(t[metric]-e)-coef*np.log(t.compute_flops/1e18)))]:
    pred=e+np.exp(offset+m*np.log(x.compute_flops/1e18));cost=1e18*np.exp((np.log(truth-e)-offset)/m)
    o.append([metric,cutoff,name,e,method,-m,len(t),truth,pred,100*abs(pred/truth-1),x.compute_flops,cost,100*abs(cost/x.compute_flops-1)])
o=pd.DataFrame(o,columns='metric cutoff assumption floor method exponent n truth pred loss_ape Ftrue Fpred cost_ape'.split())
o.to_csv(R/'scale_holdout.csv',index=False);print(o.query('cutoff==1e21 and metric=="val_loss"')[['assumption','floor','method','exponent','loss_ape','cost_ape']].round(3))
# Estimate the price of holding the model fixed, from actual shared support.
z=pd.read_parquet(de/'C4.parquet').dropna(subset=['loss']);r=[]
for arm,d in z.groupby('arm'):
 for c in [1e15,3e15,1e16,3e16]:
  for h in [3,9]:
   u=d[d.F<=c].sort_values('loss').iloc[0];t=d[d.F<=c*h]
   if d.F.max()<c*h:continue
   w=t[t.sha==u.sha];end=t.sort_values('loss').iloc[0]
   if w.F.max()<.95*c*h: continue
   r.append([arm,c,h,u['dim'],end['dim'],u.loss,w.loss.min(),end.loss,(w.loss.min()-end.loss)/(u.loss-end.loss)])
pd.DataFrame(r,columns='arm C factor start_width end_width initial frozen adaptive fraction'.split()).to_csv(R/'allocation_penalty.csv',index=False)
