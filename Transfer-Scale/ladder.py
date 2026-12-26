import pandas as pd,numpy as np
from scipy.optimize import least_squares
from scipy.optimize import brentq
sizes={'190M':(190354176,1903391232),'370M':(371262464,3443922944),'760M':(758220288,6373843968),'1B':(1279395840,10109071360),'3B':(3169537280,22970355200)}
def endpoint():
 x=pd.read_csv('data/ladder.csv.gz')
 x=x[x.run.str.contains('xC')].sort_values('_step').groupby('run').tail(1)
 fields=x.filter(regex='validation/Cross').columns
 assert x[fields].notna().all().all()
 allrows=[]
 for v in x.to_dict('records'):
  model=v['run'].split('-')[0];n,f=sizes[model];d=v['throughput/total_tokens']
  assert abs(d*f/(v['throughput/total_training_Gflops']*1e9)-1)<.001
  for k in fields:allrows.append([model,v['run'],n,f,d,d*f,k.split('/')[1].split('-validation')[0],v[k]])
 a=pd.DataFrame(allrows,columns='shape run N F D C domain loss'.split())
 a.to_csv('results/ladder_end.csv',index=False)
 return a
def model(p,n,d):
 e,a,b,u,v=p
 return e+a*(n/1e9)**(-u)+b*(d/1e10)**(-v)
def law(n,d,y):
 return least_squares(lambda p:model(p,n,d)-y,[1.7,.5,.5,.3,.3],bounds=([0,0,0,.01,.01],[6,20,20,2,2]),max_nfev=3000).x
def fit():
 a=endpoint()
 obs=[];rep=[];fits=[];hits=[]
 for dom,t in a.groupby('domain'):
  g=t[~t.run.str.endswith('rerun')]
  for sh,b in g.groupby('shape'):
   b=b.sort_values('C')
   train=g[g['shape']!=sh]
   n,f=sizes[sh]
   p=law(train.N.values,train.D.values,train.loss.values)
   fits.append([dom,sh,*p])
   # exact inverse; if target below predicted floor no finite hit
   for v in b.itertuples():
    y=model(p,n,v.D)
    m=v.loss-p[0]-p[1]*(n/1e9)**(-p[3])
    ratio=(p[2]/m)**(1/p[4])*1e10/v.D if m>0 else np.inf
    obs.append([dom,sh,v.run,v.C,v.loss,y,ratio,abs(y/v.loss-1),max(ratio,1/ratio)-1])
   # targets fixed independently of reported loss points
   for target in np.arange(2.,5.001,.05):
    fails=b[b.loss>target];passed=b[b.loss<=target]
    if not len(fails) or not len(passed) or fails.C.max()>=passed.C.min():continue
    lo=fails.C.max();hi=passed.C.min()
    m=target-p[0]-p[1]*(n/1e9)**(-p[3])
    guess=(p[2]/m)**(1/p[4])*1e10*f if m>0 else np.inf
    interp=np.exp(np.interp(target,b.loss.values[::-1],np.log(b.C.values[::-1]))) if b.loss.is_monotonic_decreasing else np.nan
    hits.append([dom,sh,target,lo,hi,guess,interp,guess>lo/1.01 and guess<=hi*1.01,guess>=hi/1.01 and guess<=lo*1.01])
   mid=b.iloc[1];re=t[t.run==sh+'-1xC-rerun'].iloc[0]
   assert mid.run==sh+'-1xC' and re.C==mid.C
   slope=(b.iloc[0].loss-b.iloc[2].loss)/np.log(b.iloc[2].C/b.iloc[0].C)
   rep.append([dom,sh,mid.loss,re.loss,slope,abs(re.loss/mid.loss-1),np.expm1(abs(mid.loss-re.loss)/slope) if slope>0 else np.nan])
 for name,arr,cols in [('heldsize',obs,'domain model run cost true predicted ratio loss_err inverse_err'),('repeats',rep,'domain model first second slope loss_err local_cost_err'),('coeff',fits,'domain omit E A B alpha beta'),('targets',hits,'domain model target fail hit predicted interpolated possible guaranteed')]:
  z=pd.DataFrame(arr,columns=cols.split());z.to_csv('results/'+name+'.csv',index=False)
  if name in ('heldsize','repeats'):
   print(name,z.groupby('model')[cols.split()[-2:]].median().round(5))
   print(z.iloc[:,-2:].median(),(z.iloc[:,-2:]<=.01).sum(),z.iloc[:,-2:].isna().sum())
  elif name=='targets':
   print(len(z),z.possible.sum(),z.guaranteed.sum(),np.isfinite(z.predicted).sum(),z.interpolated.notna().sum())
   print('point error median',np.expm1(abs(np.log(z.predicted/z.interpolated))).median())
 print('factor', [round(f/(6*n),4) for n,f in sizes.values()])
if __name__=='__main__':fit()
