from followup import gather,summarize
import pandas as pd
x=gather('e09','letters')
k=['ds','P','h','seed','n','step']
x=x[x.step.isin([32,64,128,256,512,1024])]
x['shared']=x.g==1
x=x[x.groupby(k).job.transform('size')==18]
x=x[x.groupby(['ds','seed']).job.transform('size')==1944]
out=[]
for label,left,right in [('base',0,0),('projected',0,1),('scaled',1,0),('root',.5,.5),('symmetric',None,None)]:
    X=x[~x.shared];Y=x[x.shared]
    if left is not None:X=X[X.power==left];Y=Y[Y.power==right]
    def choose(z):return z.sort_values(['val','lr','power']).drop_duplicates(k)
    p=choose(X).merge(choose(Y),on=k,suffixes=('_0','_1'),validate='1:1')
    assert (p.idx_hash_0==p.idx_hash_1).all() and (p.mm_0==p.mm_1).all()
    p['gain']=p.test_0-p.test_1;p['contrast']=label
    out.append(p)
d=pd.concat(out);d.to_csv('results/e09_paired.csv.gz',index=False)
z=summarize(d,['P','contrast'])
print(z.round(4).to_string(index=False))
z.to_csv('results/e09_effects.csv',index=False)
