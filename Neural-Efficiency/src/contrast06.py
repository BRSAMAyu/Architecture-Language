from followup import gather,summarize
from cost import read
import numpy as np,pandas as pd
a=read('e01');a=a[(a.ds!='cifar')&((a.g==1)|(a.g==a.P))].assign(power=0.)
b=read('e03')
c=gather('e06','accelerated')
k=['ds','h','seed','perm','n','step']
x=pd.concat([a,b,c],ignore_index=True)
x=x[x.step.isin([32,64,128,256,512,1024])]
x['shared']=x.g==1
x=x[x.groupby(k).job.transform('size')==18]
x=x[x.groupby(['ds','seed']).job.transform('size')==1296]
out=[]
for label,left,right in [('base',0,0),('projected',0,1),('scaled',1,0),('root',.5,.5),('symmetric',None,None)]:
    X=x[~x.shared];Y=x[x.shared]
    if left is not None:X=X[X.power==left];Y=Y[Y.power==right]
    def choose(z):return z.sort_values(['val','lr','power']).drop_duplicates(k)
    p=choose(X).merge(choose(Y),on=k,suffixes=('_0','_1'),validate='1:1')
    assert (p.idx_hash_0==p.idx_hash_1).all() and (p.mm_0==p.mm_1).all()
    p['gain']=p.test_0-p.test_1;p['contrast']=label
    out.append(p)
d=pd.concat(out);d.to_csv('results/e06_paired.csv.gz',index=False)
z=summarize(d,['ds','perm','contrast'])
print(z[z.perm==0].round(4).to_string(index=False))
z.to_csv('results/e06_effects.csv',index=False)
