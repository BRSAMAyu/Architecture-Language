"""Matrix count for NASBench-101, from model_builder.py and base_ops.py."""
from pathlib import Path
import numpy as np,pandas as pd,math
from functools import lru_cache
root=Path('data/nb101')
x=np.load(root/'full.npz')
P=x['P']
@lru_cache(None)
def parse(s):
 n=math.isqrt(len(s))
 assert n*n==len(s)
 last=n-1
 prev=[[j for j in range(i) if s[j*n+i]==49] for i in range(n)]
 nxt=[[j for j in range(i+1,n) if s[i*n+j]==49] for i in range(n)]
 direct=int(last in nxt[0])
 dims=[]
 for w in [128,256,512]:
  k=[w]+[0]*(n-2)+[w]; sources=[i for i in prev[last] if i]
  for r,i in enumerate(sources): k[i]=w//len(sources)+int(r<w%len(sources))
  for i in range(n-2,0,-1):
   if not k[i]:k[i]=max(k[j] for j in nxt[i])
  dims.append(k)
 paths=[1];short=[0]
 for i in range(1,n):
  paths.append(sum(paths[j] for j in prev[i]));short.append(min(short[j] for j in prev[i])+1)
 return n,prev,nxt,direct,list(zip(*dims)),paths[-1],short[-1]
codes={b'conv3x3-bn-relu':9,b'conv1x1-bn-relu':1,b'maxpool3x3':0}
@lru_cache(None)
def charges(op,ks,inp):
 p=m=0
 for w,h,k in zip([128,256,512],[32,16,8],ks):
  count=3*op*k*k+inp*k*(w*2+(w if w==128 else w//2))
  p+=count+6*k*(int(op>0)+inp);m+=count*h*h
 return p,m
p0=3*3*3*128+2*128+512*10+10
m0=3*3*3*128*1024+512*10
groups=[{} for _ in range(4)]
def row(s,o):
 n,pr,nx,d,ks,paths,short=parse(s)
 ops=[codes[t] for t in o.split(b',')[1:-1]]
 p,m=p0,m0
 dep=[0];prop=[];strict=[]
 for i,op in enumerate(ops,1):
  inp=int(0 in pr[i])
  a,b=charges(op,ks[i],inp)
  p+=a;m+=b
  dep.append(int(op>0)+max(dep[j] for j in pr[i]))
  v=(op,ks[i],inp,int(n-1 in nx[i]))
  prop.append(v);strict.append((*v,len(pr[i]),len(nx[i])))
 if d:
  a,b=charges(0,ks[-1],1);p+=a;m+=b
 edges=sum(map(len,nx))
 ids=[g.setdefault(k,len(g)) for g,k in zip(groups,[(d,edges,*sorted(prop)),(d,edges,*sorted(strict)),s,(p,m,*sorted(ops))])]
 return [p,m,6*m-2*3*3*3*128*1024,edges,d,ops.count(9),ops.count(1),ops.count(0),max(dep[i] for i in pr[-1]),paths,short,len(pr[-1]),len(nx[0]),*ids]
a=np.array([row(s,o) for s,o in zip(x['graphs'],x['ops'])],dtype=np.int64)
df=pd.DataFrame(a,columns='p mac mat edges direct k3 k1 pool depth paths shortest nout nin menu strict topology coarse'.split())
df['valid']=a[:,0]==P;df['p_source']=P
print(len(df),df.valid.sum(),[len(g) for g in groups],(df.p-P).value_counts().head())
df['key']=x['keys'].astype(str)
df.to_csv(root/'counts.csv.gz',index=False,compression={'method':'gzip','compresslevel':3})
