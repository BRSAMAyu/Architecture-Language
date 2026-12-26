from pathlib import Path
import pandas as pd,numpy as np
def r(f):return pd.read_csv('results/'+f+'.csv')
p=r('recipe_pairs');assert len(p)==468 and p.usable.sum()==457 and (p[p.usable].gap>0).all()
s=pd.read_csv('data/arch_sweeps.csv');assert len(s)==940 and s.at_best.sum()==54
assert len(pd.read_csv('data/arch_best.csv'))==54
assert len(pd.read_csv('data/griffin.csv'))==16 and len(pd.read_csv('data/mad.csv'))==48
assert len(r('nds94'))==94 and len(r('heldout'))==63
assert r('task_bound').iloc[0].n==188963
assert (r('task_transfer').query('gap_pp==0 and subset=="all" and model=="paths"').accuracy.between(.788,.794)).all()
assert len(r('tuned').query('rule=="paper" and gap>0'))==27
a=r('stress').set_index(['data','feature'])
assert abs(a.loc[('scratch','density'),'skill']-.13324)<.0001
assert a.loc[('alternative_TF','work1024'),'skill']<0
assert np.isclose(r('finite_ratios').query('K==48 and loss>=2.89').ratio.median(),1.271058,atol=.0001)
assert r('fixed_budget').shape[0]==189
assert len(pd.read_csv('data/depth_time.csv'))==28 and pd.read_csv('data/growing.csv').flops_1e18.min()>42
assert (r('domain').query('domain=="DNA"').TF_gain_bits<0).all()
for f in ['recipe','stress','vision']:assert Path('figures/'+f+'.png').stat().st_size>25000
print('Passed: extractions, family contrasts, observed signs, finite search, held-out transfer, sensitivity, auxiliary cases, graphics.')
