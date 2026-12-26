from pathlib import Path
import pandas as pd,numpy as np
from followup import gather,summarize
from cost import read
r=Path('results')
x=gather('e16','credit')
b=read('e14').query('kind=="lstm" or kind=="rnn"').copy()
b['chunk']=8;b['reduced']=b.ref
keys=['ds','n','seed','h','kind']
assert x.job.nunique()==1152 and b.job.nunique()==384
assert x.init_diff.max()<5e-5
ix=keys+['lr','init','ref','idx_hash','subset_hash','source']
m=x[x.step==0].merge(b[b.step==0],on=ix,validate='m:1')
assert len(m)==1152 and (m.test_x-m.test_y).abs().max()<1e-4
a=pd.concat([x,b],ignore_index=True)
a=a[a.step>0]
rows=[]
for rule in ['64','512','early','ref','reduced']:
    for budget in ([1,2,4,8] if rule in ['ref','reduced'] else [0]):
        if rule in ['64','512']:z=a[a.step==int(rule)]
        elif rule=='early':z=a
        else:z=a[a[rule]*a.step<=budget*1e9]
        w=z.sort_values(['val','step','lr']).drop_duplicates(keys+['chunk'])
        p=w[w.chunk!=8].merge(w[w.chunk==8],on=keys,suffixes=('','_full'),validate='m:1')
        assert len(p)==576
        p['gain']=p.test-p.test_full;p['policy']=rule;p['budget']=budget
        rows.append(p)
d=pd.concat(rows)
d.to_csv(r/'e16_pairs.csv.gz',index=False)
s=summarize(d,['ds','kind','chunk','policy','budget'])
s.to_csv(r/'e16_effects.csv',index=False)
t=summarize(d,['ds','kind','chunk','policy','budget','h','n'])
t.to_csv(r/'e16_fine.csv',index=False)
w=d.pivot(index=['seed','n','h','chunk','policy','budget','kind'],columns='ds',values='gain').reset_index()
w['gain']=w.text-w.cifar8
summarize(w,['kind','chunk','policy','budget']).to_csv(r/'e16_domain.csv',index=False)
print('prefix diff',x.init_diff.max())
print(s[s.budget==0].pivot(index=['ds','kind','chunk'],columns='policy',values='mean').round(4))
print(s[(s.budget==0)&(s.policy=='512')&(s.chunk==1)].round(4))
