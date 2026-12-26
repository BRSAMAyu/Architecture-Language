from pathlib import Path
import numpy as np,pandas as pd
def read(f):return pd.read_csv(f,low_memory=False)
d=read('data/catalog.csv')
assert (len(d),d.source.nunique(),d.comparison.nunique())==(1304,29,57)
assert d.groupby('metric').better.nunique().max()==1 and d.value.notna().all()
assert set(d[d.metric=='logPPL'].better)=={'lower'}
assert not d.duplicated(['comparison','model','task','metric']).any()
n=read('data/nds.csv.gz')
assert (len(n),n.job.nunique(),n.arch_id.nunique())==(200391,190391,154785)
t=read('data/nb201.csv.gz')
assert len(t)==62500 and t.id.nunique()==15625
p=read('analysis/nds_pairs.csv')
assert len(p)==2195 and np.isclose(p.gain.median(),2.07) and p.extra.min()>=0
s=read('analysis/nb_pairs.csv')
assert len(s)==3*5*4*256 and (s.direct.str.len()==6).all()
assert all(sorted(a)==sorted(b) and sum(i!=j for i,j in zip(a,b))==2 for a,b in zip(s.direct,s.alternative))
t=read('analysis/nb_order.csv').query('model=="paths" and gap_gt_pp==0')
assert len(t)==3 and t.micro.between(.79,.80).all()
t=read('data/ttt_points.csv')
assert len(t)==160 and (t.groupby(['corpus','ctx_K','method']).size()==4).all()
t=read('analysis/strong_baseline.csv').query('ctx_K==32 and interp=="log" and target_ppl==10').iloc[0]
assert np.isclose(t['TTT-Linear_gain'],1.245734,atol=1e-5)
assert np.isclose(t.TF/t['TTT-Linear'],4.25009,atol=1e-5)
for f in ['paths','residual','ttt']:assert Path('figures/'+f+'.png').stat().st_size>10000
print('Verified catalog, keys, record counts, matched pairs, swap integrity, prediction and cost landmarks, figures.')
