import pandas as pd,numpy as np
from itertools import combinations
from collections import Counter
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
d=pd.read_csv('data/timm.csv.gz').query('match==True and img_size==224').copy()
d=d[d.model.str.contains('in1k$')&~d.model.str.contains('ft_|dist|clip|ssl|swsl|dino|mim_|ig_|soup|swag')]
s=d.model.str.split('.'); d['line']=s.str[0].str.split('_').str[0].str.replace(r'\d+$','',regex=True)
d=d[~d.line.isin(['tf','legacy'])]
d['family']=d.line.replace({'regnetx':'regnet','regnety':'regnet','resnetv':'resnet','resnext':'resnet','res2net':'resnet','seresnext':'resnet','resnest50d':'resnet','tresnet':'resnet','swinv':'swin','poolformerv':'poolformer','deit':'vit','convit':'vit','caformer':'metaformer','convformer':'metaformer','mambaout':'metaformer','repghostnet':'ghostnetv','coatnet':'maxvit'})
d['series']=d.line+'@'+s.str[1]
mix={'attention':'coat convit deit gcvit mvitv nest pit pvt shvit swin swinv tnt twins vit volo xcit','hybrid':'caformer coatnet efficientvit maxvit nextvit','other':'focalnet poolformer poolformerv resmlp sequencer2d'}
d['type']=d.line.map({t:k for k,l in mix.items() for t in l.split()}).fillna('conv')
t={'results-imagenet':(70,75,80),'results-imagenetv2-matched-frequency':(58,63,68),'results-sketch':(15,25,35),'results-imagenet-r':(25,35,45),'results-imagenet-a':(5,10,20)}
d=d[d.suite.isin(t)]
d=d.groupby('series').filter(lambda x:x.suite.nunique()==5 and x.model.nunique()>=3 and x.infer_gmacs.nunique()>=3 and len(x)==5*x.model.nunique())
d.to_csv('results/vision_panel.csv',index=False)
print('series/families/models',d.series.nunique(),d.family.nunique(),d.model.nunique())
def summarize():
 obs=[]
 for (suite,series),g in d.groupby(['suite','series']):
  c=np.log(g.infer_gmacs)
  for j,q in enumerate(t[suite]):
   h=g[g.top1>=q]
   obs.append([suite,series,g.family.iloc[0],g.type.iloc[0],j,q,c.min(),c.median(),c.max(),np.log(len(g)),np.log(g.param_count).median(),np.log(h.infer_gmacs.min()) if len(h) else np.nan])
 return pd.DataFrame(obs,columns='suite series family mixer level target cheap middle high count params label'.split())
a=summarize();a.to_csv('results/vision_targets.csv',index=False)
print('coverage',a.label.count(),len(a))
# predict cross-suite cost differences, only evaluate feasible pairs
r=[];missing=0
for (suite,level),group in a.groupby(['suite','level']):
 for i,j in combinations(group.itertuples(),2):
  if i.family==j.family:continue
  if not np.isfinite(i.label+j.label):missing+=1;continue
  r.append([suite,level,i.Index,j.Index,i.family,j.family,j.label-i.label,j.cheap-i.cheap,j.middle-i.middle])
z=pd.DataFrame(r,columns='suite tier i j f g true cheap mid'.split())
print('pairs',len(z),missing)
# sufficient statistics by family, to keep training weights independent of number of observations
for model,cols in [('range',['cheap','middle','high','count','level']),('profile',['cheap','middle','high','count','level','params']),('class',['cheap','middle','high','count','level','params','mixer'])]:
 x=pd.get_dummies(a[cols],dtype=float).to_numpy()
 for suite,test in z.groupby('suite'):
  mask=(a.suite!=suite)&a.label.notna()
  # Fit with a fixed intercept, ridge 1. Exclude both families including related lines and all observations of test task
  X=np.c_[np.ones(len(x)),x];Y=a.label.fillna(0).values
  W=pd.Series(0.,index=a.index);W[mask]=1/a[mask].groupby('family').label.transform('size')
  M={}
  for f,g in a[mask].groupby('family'):
   v=X[g.index];t=v.T*W.loc[g.index].values
   M[f]=(t@v,t@Y[g.index])
  L=sum(h[0] for h in M.values());R=sum(h[1] for h in M.values())
  for (f,g),sub in test.groupby(['f','g']):
   mat=L.copy();vec=R.copy()
   for k in [f,g]:
    if k in M:mat-=M[k][0];vec-=M[k][1]
   coeff=np.linalg.solve(mat+np.diag([0]+[1]*x.shape[1]),vec)
   z.loc[sub.index,model]=(X[sub.j]-X[sub.i])@coeff
z.to_csv('results/vision_predictions.csv.gz',index=False)
out=[]
z['equal']=0
for method in ['equal','cheap','mid','range','profile','class']:
 err=abs(z.true-z[method])
 q=pd.DataFrame({'suite':z.suite,'tier':z.tier,'pair':['/'.join(sorted(e)) for e in zip(z.f,z.g)],'dir':.5+.5*np.sign(z.true*z[method]),'logerr':err,'hit':err.le(np.log(1.01)),'mse':err**2,'base':z.true**2})
 for task,g in [('all',q),*q.groupby('suite')]:
  c=g.groupby(['suite','tier','pair']).mean().groupby(level=[0,1]).mean().mean()
  out.append([method,task,len(g),c.dir,np.expm1(c.logerr),c.hit,1-c.mse/c.base])
v=pd.DataFrame(out,columns='method suite pairs sign error hit1 skill'.split());v.to_csv('results/vision_summary.csv',index=False)
print(v.query('suite=="all" or method=="class"').round(4).to_string(index=False))
# Condition on catalog overlap using costs alone. Diagnostic of naive success.
o=[]
for rule,keep in [('all',np.ones(len(z),bool)),('min25',abs(z.cheap)<=np.log(1.25)),('shape25',(abs(z.cheap)<=np.log(1.25))&(abs(z.mid)<=np.log(1.25))),('widely_separated',abs(z.cheap)>np.log(4))]:
 for k in ['cheap','range','class']:
  h=z[keep];err=abs(h.true-h[k])
  o.append([rule,k,len(h),(.5+.5*np.sign(h.true*h[k])).mean(),np.expm1(err.mean()),err.le(np.log(1.01)).mean(),1-err.pow(2).mean()/h.true.pow(2).mean()])
s=pd.DataFrame(o,columns='rule method n direction error hit1 skill'.split())
print(s.round(4).to_string(index=False));s.to_csv('results/overlap.csv',index=False)
