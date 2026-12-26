import duckdb,numpy as np
from pathlib import Path
d=duckdb.connect('scaling.duckdb',read_only=True)
def one(q):return d.execute(q).fetchone()[0]
def close(q,y):assert np.isclose(one(q),y,rtol=.0001),(q,one(q))
for t in ['library','groups','pairs','comparison','measured','claims','pending','pages']:print(t,one('select count(*) from '+t))
for k, in d.execute('select distinct artifact from claims').fetchall():assert one(f'select count(*) from "{k}"')>0
assert one("select count(*) from measured where F<=0 or loss<=0")==0
assert one("select count(*) from pairs where ratio<=1")==0
assert one("select count(*) from comparison where kmin>kappa+1e-6 or kmax<kappa-1e-6")==0
assert one('select count(*) from pairs')==one('select count(*) from comparison')
assert one("select count(*) from price_change where abs(kappa-k_price-k_quality)>1e-8")==0
assert one("select count(*) from utility where abs(total-remaining-along_curve)>1e-8")==0
assert one("select count(*) from evidence where path is null and source not in ('OLMo-ladder','local')")==0
close("select G1 from attribution where panel='C4_F' and arm='modern'",16.29443)
close("select median(cost_ape) from price_test where method='shape'",8.59273)
close("select avg(error) from allocation_test",.022755)
close("select cost_ape from scale_holdout where metric='val_loss' and cutoff=1e21 and method='own_slope' and assumption='fit_van'",43.247)
assert one("select count(*) from utility where arm='dep_grow' and C=8e19 and remaining>0")==31
assert one("select count(*) from observations where panel='SlimPajama300B'")==20
for s in d.execute('select * from pairs').df().itertuples():
 for e in np.linspace(0,s.E_upper*.9999,12):
  diff=(s.b1-e)/(s.b0-e)-(s.a1-e)/(s.a0-e)
  if s.sign=='higher':assert diff>=-1e-10
  if s.sign=='lower':assert diff<=1e-10
 if s.sign=='depends':
  e=s.E_switch;assert 0<e<s.E_upper and abs((s.b1-e)/(s.b0-e)-(s.a1-e)/(s.a0-e))<1e-8
print('verified keys, evidence, switch points, signs, identities and holdouts')
assert one('select count(*) from tradeoff where cost_rescue')==18
assert one('select count(*) from tradeoff where dominates_target')==28
assert one('select count(*) from price_change where arm!=\'Mamba\' and k_price<0 and k_quality<0')==16
assert one('select count(*) from margin where abs(after_10pct_growth-log((G1/G0)/1.1)/log(B1/B0))>1e-8')==0
assert one('select count(*) from wave_ends')==260
assert one("select sum(positive) from wave_signs where domain='language' and fraction=1")==19
assert one("select sum(positive) from wave_signs where domain='vision' and fraction=1")==2
assert one('select count(*) from wave_matches where fraction=1 and (task like \'W%\' or task like \'V%\') and (not final_probe or abs(end_F_gap)>.00121 or abs(end_D_gap)>.00186 or abs(active_ratio-1)>.00173)')==0
assert one('select count(*) from joint_tasks where abs(total-remaining-along_curve)>1e-8')==0
assert one('select count(*) from joint where abs(complementarity-1)>.024')==0
print('verified Wave 6 paired comparisons and four-arm interaction')
