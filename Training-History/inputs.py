import io,zipfile,gzip,re,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
def save(name,x,y,u,v):
 x,y,u,v=[np.asarray(a) for a in (x,y,u,v)]
 i,j=train_test_split(np.arange(len(y)),train_size=3072,test_size=512,stratify=y,random_state=709)
 h=np.random.default_rng(707).permutation(len(v))[:1536]
 write(name,x[i],y[i],x[j],y[j],u[h],v[h])
def write(n,*a):
 a=[v.astype('int64' if i%2 else 'float32') for i,v in enumerate(a)]
 print(n,[(v.shape,v.min(),v.max()) for v in a])
 np.savez_compressed('data/'+n+'.npz',*a)
for stem,scale in [('optdigits',16),('pendigits',100)]:
 z=zipfile.ZipFile('raw/'+stem+'.zip')
 def get(k):
  x=np.loadtxt(z.open(stem+'.'+k),delimiter=',')
  return x[:,:-1].reshape(len(x),8,-1)/scale,x[:,-1]
 save(stem,*get('tra'),*get('tes'))
def clothes(k):
 x=np.frombuffer(gzip.open('raw/fashion_'+k+'.gz').read()[16:],dtype=np.uint8).reshape(-1,28,28)
 return x[:,2:26,2:26].reshape(-1,8,3,8,3).mean(axis=(2,4))/255,np.frombuffer(gzip.open('raw/fashion_'+k+'y.gz').read()[8:],dtype=np.uint8)
save('fashion',*clothes('train'),*clothes('test'))
s=re.sub('[^a-z]+',' ',Path('raw/shakespeare.txt').read_text().lower())
a=np.array([' abcdefghijklmnopqrstuvwxyz'.index(c) for c in s])
def lang(x,n):
 p=np.random.default_rng(713).permutation(len(x)//9)[:n]
 q=x[p[:,None]*9+np.arange(9)]
 return np.eye(27)[q[:,:8]],q[:,8]
write('text',*lang(a[:800000],3072),*lang(a[800000:900000],512),*lang(a[900000:],1536))
