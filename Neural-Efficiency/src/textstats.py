from followup import gather,summarize
import pandas as pd
a=gather('e08','text')
k=['ds','h','seed','opt','L','n']
a=a[a.step==512];a=a[a.groupby(k+['res']).job.transform('size')==2]
w=a.sort_values(['val','lr']).drop_duplicates(k+['res'])
p=w[w.res==0].merge(w[w.res==1],on=k,suffixes=('_0','_1'),validate='1:1')
assert (p.idx_hash_0==p.idx_hash_1).all()
p=p[p.groupby(['ds','seed']).job_0.transform('size')==36].copy()
p['gain']=p.test_0-p.test_1
p.to_csv('results/e08_pairs.csv.gz',index=False)
w=p.pivot(index=['ds','n','seed','opt','h'],columns='L',values='gain').reset_index()
w['gain']=w[10]-w[2]
z=summarize(w,['ds','n'])
print(z.round(4).to_string(index=False))
z.to_csv('results/e08_effects.csv',index=False)
v=w.pivot(index=['ds','seed','opt','h'],columns='n',values='gain').reset_index()
v['gain']=v[384]-v[3072]
print(v.groupby('seed').gain.mean().round(4))
