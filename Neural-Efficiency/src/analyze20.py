import pandas as pd,numpy as np
from pathlib import Path
from followup import gather,summarize
from cost import read
r=Path('results')
x=gather('e20','gated')
assert x.job.nunique()==768
b=read('e14').query('kind=="rnn" or kind=="lstm"')
k=['ds','seed','kind','n','h']
ix=k+['lr','idx_hash','source','subset_hash','parent_init']
assert len(x[x.step==0].merge(b[b.step==0].rename(columns={'init':'parent_init'}),on=ix,validate='m:1'))==768
j=x[x.step==0].merge(b[b.step==0].rename(columns={"init":"parent_init"}),on=ix,validate="m:1")
for field in ["val","test","P","ref","mm"]:assert np.allclose(j[field+"_x"],j[field+"_y"],rtol=0,atol=1e-5)
assert x.groupby(k+['lr']).init.nunique().max()==1 and x.init_diff.max()<5e-5
x=x[x.step>0]
rows=[]
for rule in ['64','512','early','ref','reduced']:
    for budget in ([1,2,4,8] if rule in ['ref','reduced'] else [0]):
        if rule in ['64','512']:z=x[x.step==int(rule)]
        elif rule=='early':z=x
        else:z=x[x[rule]*x.step<=budget*1e9]
        w=z.sort_values(['val','step','lr']).drop_duplicates(k+['chunk'])
        p=w[w.chunk==1].merge(w[w.chunk==8],on=k,suffixes=('','_full'),validate='1:1')
        assert len(p)==192
        p['gain']=p.test-p.test_full;p['policy']=rule;p['budget']=budget
        rows.append(p)
a=pd.concat(rows)
a.to_csv(r/'e20_gate.csv.gz',index=False)
q=pd.read_csv(r/'e16_pairs.csv.gz').query('chunk==1')
keys=k+['policy','budget']
d=a[keys+['test','test_full','gain']].merge(q[keys+['test','test_full','gain']],on=keys,suffixes=('_gate','_all'),validate='1:1')
assert len(d)==192*11
d['gain']=d.gain_gate-d.gain_all
d.to_csv(r/'e20_pairs.csv.gz',index=False)
g=['ds','kind','policy','budget']
s=summarize(d,g)
s=s.merge(d.groupby(g)[['gain_gate','gain_all']].mean().reset_index(),on=g)
s.to_csv(r/'e20_interaction.csv',index=False)
summarize(d,g+['n','h']).to_csv(r/'e20_fine.csv',index=False)
print(s.query('budget==0').round(4).to_string(index=False))
