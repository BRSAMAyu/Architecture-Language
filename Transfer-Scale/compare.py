import pandas as pd,numpy as np,json
from scale import features,names
from itertools import combinations
from math import log,exp
from pathlib import Path
def integrate(A,B,band=None):
 # First column positive work, second column loss lower better
 def xy(a):
  a=a[a[:,0].argsort()]
  assert np.all(np.diff(a[:,0])>0)
  keep=np.r_[True,a[1:,1]<np.minimum.accumulate(a[:,1])[:-1]]
  a=a[keep][::-1]
  return a[:,1],np.log(a[:,0])
 a,x=xy(A);b,y=xy(B)
 lo,hi=max(a.min(),b.min()),min(a.max(),b.max())
 if band is not None:lo,hi=band
 if hi<=lo:return
 grid=np.unique(np.clip(np.r_[a,b],lo,hi))
 mid=(grid[1:]+grid[:-1])/2;w=np.diff(grid)/(hi-lo)
 u=np.searchsorted(a,mid);v=np.searchsorted(b,mid)
 low=y[v]-x[u-1];high=y[v-1]-x[u]
 z=np.interp(grid,b,y)-np.interp(grid,a,x)
 return (lo,hi,low@w,np.trapezoid(z,grid)/(hi-lo),high@w,z.min(),z.max(),w@((low>=0)|(high<=0)))
def maps(f,t,depth):
 dim={'8':64,'12':96,'16':64,'20':80,'24':64,'28':64}.get(str(depth),64)
 return {'Q':[[3,0,128,128,1,0],[1,8192,8192,256,0,0]],'O':[[3,4096,4096,dim,0,0],[1,8192,8192,dim,0,0]],'Hyena':[[1,0,t,0,0,0]],'Mamba':[[1,0,16,16,1,0]],'Hawk':[[1,0,1,0,1,0]],'Griffin':[[2,0,1,0,1,0],[1,1024,1024,128,0,0]],'MQA':[[1,t,t,128,0,0]],'TF':[[1,t,t,64,0,0]],'TTT-Linear':[[1,0,64,64,1,0]],'TTT-MLP':[[1,0,256,64,1,1]]}[f]
def weights(d):
 # Equal studies, equal settings inside study, equal pairs within setting
 return 1/(d.paper.nunique()*d.groupby('paper').cell.transform('nunique')*d.groupby(['paper','cell']).A.transform('size'))
def fit(d,cols,ridge=.05):
 w=weights(d).to_numpy(); X=d[cols].to_numpy();y=d.mid.to_numpy()
 return np.linalg.solve((X.T*w)@X+ridge*np.eye(len(cols)),(X.T*w)@y)
def group(k):
 return {'TF':'TF','MQA':'TF','O':'TF','TTT-MLP':'TTT','TTT-Linear':'TTT','Griffin':'gated','Hawk':'gated'}.get(k,k)
def run():
 d=pd.read_csv('data/seq.csv',dtype={'stratum':str})
 rows=[];forms=[]
 for (p,task,k,s),g in d.groupby(['paper','task','K','stratum']):
  t=int(k)*1024
  for f in g.family.unique():forms.append([p,task,k,s,f,str(maps(f,t,s))])
  for i,j in combinations(sorted(g.family.unique()),2):
   a,b=[g[g.family==f][['cost','quality']].to_numpy() for f in (i,j)]
   if p in ['TTT','MAD']:
    for ar in [a,b]:ar[:,1]=np.log(ar[:,1])
   h=g.groupby('family').quality
   band=np.array([h.min().max(),h.max().min()])
   if p in ['TTT','MAD']:band=np.log(band)
   out=integrate(a,b,band)
   if out is None:continue
   h,l=[np.array(features(maps(f,t,s),t)) for f in (i,j)]
   rows.append([p,f'{p}/{task}/{k}/{s}',i,j,*out,*(h-l)])
 o=pd.DataFrame(rows,columns='paper cell A B qlow qhigh lower mid upper min_target max_target resolved_share'.split()+names)
 pd.DataFrame(forms,columns='paper task ctx_k stratum model mapping'.split()).to_csv('data/mapping.csv',index=False)
 print('intervals',len(o),((o.upper<=0)|(o.lower>=0)).sum(),sum(o.upper-o.lower<=2*log(1.01)),np.exp((o.upper-o.lower).median()/2))
 print(o.groupby('paper').resolved_share.mean())
 models={'equal':[],'read':['select'],'work':['paircost'],'both':['select','paircost'],'extended':names}
 coef={};metrics=[];folds=[];preds=[]
 for label,cols in models.items():
  coef[label]=dict(zip(cols,fit(o,cols)))
  for fold in ['study','family','chronology']:
   pred=np.full(len(o),np.nan)
   for p,g in o.groupby('paper'):
    tr=o[o.paper!=p]
    if fold=='family':
     bad=set(map(group,[*g.A,*g.B]));tr=tr[~tr.A.map(group).isin(bad)&~tr.B.map(group).isin(bad)]
    if fold=='chronology':
     order=['Griffin','MAD','TTT','ArchSpace']
     tr=tr[tr.paper.isin(order[:order.index(p)])]
    if tr.empty:continue
    beta=fit(tr,cols)
    pred[g.index]=g[cols].to_numpy()@beta
    folds.append([label,fold,p,len(tr),json.dumps(dict(zip(cols,beta)))])
   h=o[np.isfinite(pred)].copy();h['pred']=pred[h.index];h['protocol']=fold;h['formula']=label;preds.append(h)
   y=h.mid;z=h.pred;w=weights(h);err=abs(y-z)
   metrics.append([label,fold,len(h),w@(.5+.5*np.sign(y*z)),np.expm1(w@err),w@np.expm1(err),w@(err<=log(1.01)),np.expm1(err.max()),1-w@(err**2)/(w@(y*y)),w@((z>=h.lower-log(1.01))&(z<=h.upper+log(1.01))),w@np.maximum(0,np.maximum(h.lower-z,z-h.upper))])
 met=pd.DataFrame(metrics,columns='model split n direction geometric_error mean_error hit1 worst skill possible min_mae_log'.split())
 print(met.round(4).to_string(index=False));met.to_csv('results/scores.csv',index=False)
 pd.concat(preds).to_csv('results/pred.csv',index=False)
 pd.DataFrame(folds,columns='model split test n beta'.split()).to_csv('results/folds.csv',index=False)
 o.to_csv('results/contrasts.csv',index=False)
 Path('results/coefficients.json').write_text(json.dumps(coef,indent=2))
 # Directly test domain-independent ratios at identical shapes.
 a=pd.read_csv('results/ladder_end.csv');a=a[~a.run.str.endswith('rerun')]
 rr=[]
 for dom,g in a.groupby('domain'):
  for i,j in combinations(sorted(g['shape'].unique()),2):
   out=integrate(*[g[g['shape']==f][['C','loss']].to_numpy() for f in [i,j]])
   if out is not None:rr.append([i,j,dom,*out])
 u=pd.DataFrame(rr,columns='A B domain qlow qhigh lower mid upper min_target max_target resolved_share'.split())
 u.to_csv('results/domain.csv',index=False)
 v=u.groupby(['A','B']).agg(domains=('domain','size'),worst_lo=('lower','max'),worst_hi=('upper','min'),mingain=('mid','min'),maxgain=('mid','max'))
 v['minimax_point_error']=np.expm1((v.maxgain-v.mingain)/2);v['minimax_bound']=np.expm1(np.maximum(v.worst_lo-v.worst_hi,0)/2)
 print(v.round(3));v.to_csv('results/domain_bounds.csv')
if __name__=='__main__':run()
