from ladder import *
from compare import integrate
from itertools import combinations
from functools import lru_cache
a=pd.read_csv('results/ladder_end.csv')
a=a[~a.run.str.endswith('rerun')]
def inverse(p,n,f,q):
 m=q-p[0]-p[1]*(n/1e9)**(-p[3])
 return np.where(m>0,(p[2]/np.maximum(m,1e-13))**(1/p[4])*1e10*f,np.nan)
rows=[]
@lru_cache(None)
def reg(domain,i,j):
 t=a[(a.domain==domain)&(~a['shape'].isin([i,j]))]
 assert len(t)==15
 return law(t.N.values,t.D.values,t.loss.values)
def forecast(p,i,j,lo,hi):
 q=np.linspace(lo,hi,501)
 x,y=[inverse(p,*sizes[k],q) for k in [i,j]]
 return np.trapezoid(np.log(y/x),q)/(hi-lo)
for r in pd.read_csv('results/domain.csv').itertuples():
 i,j=r.A,r.B
 z=forecast(reg(r.domain,i,j),i,j,r.qlow,r.qhigh)
 # No held-out domain or outcome used: predicted overlap from other domains, based on prescribed D=10N to 200N.
 prior=[]
 for domain in sorted(set(a.domain)-{r.domain}):
  p=reg(domain,i,j)
  l=max(model(p,sizes[k][0],200*sizes[k][0]) for k in [i,j])
  h=min(model(p,sizes[k][0],10*sizes[k][0]) for k in [i,j])
  if h>l:prior.append(forecast(p,i,j,l,h))
 work=np.log(sizes[j][1]/sizes[i][1])
 rows.append([i,j,r.domain,r.mid,r.mid-work,work,z,len(prior),np.median(prior) if prior else np.nan])
b=pd.DataFrame(rows,columns='A B domain measured token_term flop_term same_domain train_domains blind'.split())
b['equal']=0
b.to_csv('results/shape_transfer.csv',index=False)
for k in ['equal','flop_term','same_domain','blind']:
 t=b.dropna(subset=[k])
 err=abs(t.measured-t[k])
 print(k,len(t),np.expm1(err).median(),np.expm1(err).mean(),(np.expm1(err)<=.01).sum(),(.5+.5*np.sign(t.measured*t[k])).mean(),np.expm1(err.max()))
print(b.groupby(['A','B'])[['measured','token_term','flop_term','same_domain','blind']].mean().round(3))
# Independently re-fit on Chinchilla figure, held out full model size blocks.
d=pd.read_csv('data/chinchilla.csv.gz')
d['N']=d['Model Size'];d['C']=d['Training FLOP'];d['D']=d.C/(6*d.N)
d['fold']=pd.qcut(np.log(d.N),5,labels=False)
d['forecast']=np.nan;d['inverse']=np.nan
for i,g in d.groupby('fold'):
 t=d[d.fold!=i];p=law(t.N.values,t.D.values,t.loss.values)
 d.loc[g.index,'forecast']=model(p,g.N,g.D)
 d.loc[g.index,'inverse']=inverse(p,g.N,6*g.N,g.loss)
d['err']=np.expm1(abs(np.log(d.inverse/d.C)))
print('chinchilla',len(d),abs(d.forecast/d.loss-1).median(),d.err.count(),d.err.median(),(d.err<=.01).sum())
d.to_csv('results/chinchilla.csv',index=False)
