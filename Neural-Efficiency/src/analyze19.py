import json,pandas as pd,numpy as np,tarfile
from pathlib import Path
from scipy.stats import spearmanr
r=Path('results')
rows=[]
with tarfile.open('data/e19.tgz','r:gz') as z:
    for p in z:
        assert p.isfile() and p.name.endswith('.json')
        q=json.loads(z.extractfile(p).read())
        b={k:q[k] for k in ['group','job','diff']}
        for stage in ['initial','final']:
            energy=np.array(q[stage])[1:]
            assert np.isfinite(energy).all() and energy.sum()>0
            b[stage+'_sum']=energy.sum()
            b[stage+'_high']=energy[1:].sum()/energy.sum()
            b[stage+'_degree']=energy@np.arange(1,9)/energy.sum()
            b.update({stage+str(i+1):v for i,v in enumerate(energy)})
        rows.append(b)
d=pd.DataFrame(rows)
assert len(d)==4608 and not d.duplicated(['group','job']).any()
data=[]
for k in range(14,19):
    key='e'+str(k)
    m=pd.read_csv(r/(key+'_meta.csv.gz'))
    x=pd.read_csv(r/(key+'_curve.csv.gz'))
    data.append(m.merge(x[x.step==512],on='job',validate='1:1').assign(group=key))
a=d.merge(pd.concat(data,ignore_index=True),on=['job','group'],validate='1:1')
assert len(a)==4608
assert a[a.kind=='none'][['initial_high','final_high']].max().max()<1e-10
print('max prediction diff',a['diff'].max(),'max negative interaction',a[a.kind=='none'].final_high.max())
a.to_csv(r/'e19_detail.csv.gz',index=False)
h=a[a.group.isin(['e14','e17'])].groupby(['ds','kind'])[['initial_high','final_high','initial_degree','final_degree','test']].mean()
h.to_csv(r/'e19_summary.csv')
print(h.round(4).to_string())
k=['ds','n','lr','h']
w=a[a.group=='e14'].groupby(k+['kind'])[['initial_high','final_high','test','ref']].mean().reset_index()
v=[]
for ix,g in w.groupby(k):
    assert len(g)==6
    v.append(dict(zip(k,ix))|{m:spearmanr(g[m],-g.test).statistic for m in ['initial_high','final_high','ref']})
x=pd.DataFrame(v)
x.to_csv(r/'e19_ranks.csv',index=False)
print(x.groupby('ds')[['initial_high','final_high','ref']].median())
