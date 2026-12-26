from pathlib import Path
import numpy as np,pandas as pd,itertools,hashlib
from functools import lru_cache
root=Path('data/nb101')
a=np.load(root/'full.npz');graph=a['graphs'];op=a['ops']
d=pd.read_csv(root/'counts.csv.gz')
assert (d.key==a['keys'].astype(str)).all() and d.valid.all()
Y=100*(1-a['score'][:,:,:,2,2].astype(float)).mean(2)
@lru_cache(None)
def canon(s):
 n=int(len(s)**.5)
 m=np.frombuffer(s,'u1').reshape(n,n)
 return min(m[np.ix_(p,p)].tobytes() for mid in itertools.permutations(range(1,n-1)) for p in [[0,*mid,n-1]])
@lru_cache(None)
def links(s):
 n=int(len(s)**.5)
 m=np.frombuffer(s,'u1').reshape(n,n)-48
 routes=[[(0,)]]
 for j in range(1,n):
  routes.append([q+(j,) for i in range(j) if m[i,j] for q in routes[i]])
 paths=routes[-1];inc=np.zeros((len(paths),n))
 for i,p in enumerate(paths):inc[i,list(p[1:-1])]=1
 freq=inc.mean(0);l=inc.sum(1)
 share=inc@inc.T
 common=(share.sum()-share.trace())/(len(paths)*max(len(paths)-1,1))
 # vertices available via a path to the output when any one intermediate vertex is removed
 return canon(s),inc,[len(paths),np.log(len(paths)),l.min(),l.max(),l.mean(),l.std(),freq.max(),np.sum(freq**2),common,((share==0).sum()-np.sum(np.diag(share)==0))/(len(paths)*max(len(paths)-1,1))]
def feat(i):
 s=graph[i]
 c,m,x=links(s);z=op[i].split(b',')
 kernels=np.array([2 if b'3x3-bn' in t else 1 if b'1x1' in t else 0 for t in z])
 for b in [kernels>0,kernels==2,kernels==0]:
  u=m@b
  x=x+[u.min(),u.max(),u.mean(),u.std(),np.mean(u==0),np.mean(u==1)]
 return c,x
g=d.groupby(['strict','depth']).paths
lo=g.transform('min');hi=g.transform('max');ok=hi>lo
k=['strict','depth']
L=d[(d.paths==lo)&ok][k].reset_index()
H=d[(d.paths==hi)&ok][k].reset_index()
u=L.merge(H,on=k,suffixes=('_l','_h'))
l=u.index_l.to_numpy();h=u.index_h.to_numpy()
used=np.unique(np.r_[l,h])
canonical={};C=np.full(len(d),-1)
X=np.zeros((len(d),28))
for i in used:
 c,X[i]=feat(i);C[i]=canonical.setdefault(c,len(canonical))
u['tl']=C[l];u['th']=C[h];u['pool']=d.pool.to_numpy()[l];u['direct']=d.direct.to_numpy()[l]
assert (C[l]!=C[h]).all()
w=1/u.groupby(k).strict.transform('size').to_numpy()
assert np.isclose(w.sum(),11901)
u['wt']=w
t=u.groupby(['tl','th']).ngroup().to_numpy()
z=Y[l]-Y[h]
A=X[h]-X[l]
for j,e in enumerate(a['epochs']):u['gain'+str(e)]=z[:,j]
def avg(v,m):return np.average(v,weights=m,axis=0)
print('topologies, pairs, rows',len(canonical),len(set(t)),len(t))
for tag,mask in [('no_pool',u.pool==0),('pool',u.pool>0),('direct',u.direct==1),('no_direct',u.direct==0)]:
 if mask.sum():print(tag,mask.sum(),np.round(avg(z[mask],w[mask]),3))
unique=u.groupby(['tl','th'])[['gain'+str(e) for e in a['epochs']]].mean()
unique.to_csv('results/nb_topologies.csv')
print('equal topologies, neg fraction',unique.mean().round(3).values,(unique<0).mean().round(3).values)
# Partition identical sets of blocked topology pairs; fit with weighted sufficient statistics.
models={'tie':np.zeros_like(z),'path':np.zeros_like(z),'shape':np.zeros_like(z),'operators':np.zeros_like(z)}
B=np.c_[np.ones(len(A)),A];nfold=0
for v in np.unique(t):
 test=t==v;i=np.flatnonzero(test)[0]
 train=~np.isin(C[l],[C[l[i]],C[h[i]]]) & ~np.isin(C[h],[C[l[i]],C[h[i]]])
 assert train.sum()>0 and not np.any(train&test)
 Bt=B[train];tw=w[train]
 S=(Bt.T*tw)@Bt;R=(Bt.T*tw)@z[train]
 for tag,n in [('path',3),('shape',11),('operators',29)]:
  beta=np.linalg.solve(S[:n,:n]+np.eye(n),R[:n])
  models[tag][test]=B[test,:n]@beta
 nfold+=1
out=[]
def wmed(v):
 order=np.argsort(v);return v[order[np.searchsorted(w[order].cumsum(),w.sum()/2)]]
for tag,p in models.items():
 for j,e in enumerate(a['epochs']):
  diff=p[:,j]-z[:,j];hit=(p[:,j]*z[:,j]>0).astype(float)
  hit[(p[:,j]*z[:,j])==0]=.5
  out.append(dict(model=tag,epochs=e,folds=nfold,graphs=len(used),pairs=len(t),rmse=np.sqrt(avg(diff**2,w)),mae=avg(abs(diff),w),median=wmed(abs(diff)),direction=avg(hit,w),overall_negative=avg((z[:,j]<0).astype(float),w)))
  u[f'{tag}{e}']=p[:,j]
u.to_csv('results/nb_route_pairs.csv.gz',index=False)
res=pd.DataFrame(out);res.to_csv('results/nb_route_metrics.csv',index=False)
print(res[res.epochs==108].round(4).to_string(index=False))
