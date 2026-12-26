"""How much unaccounted training work can an observed advantage tolerate?"""
import pandas as pd, numpy as np
from pathlib import Path
R=Path('results')
# Assume extra cost multiplies achieved cost, without any change of loss or trajectory.
g=pd.read_csv(R/'attribution.csv').dropna(subset=['G0','G1']).copy()
g['extra_at_start']=g.G0-1
g['extra_at_end']=g.G1-1
g['extra_growth_break_even']=g.G1/g.G0-1
g['after_10pct_growth']=g.kappa-np.log(1.1)/np.log(g.B1/g.B0)
g.to_csv(R/'margin.csv',index=False)
x=pd.read_csv(R/'matched_price.csv').query("arm!='Mamba' and scale in [2,3]").copy()
x['dominates_nominal']=x.quality>1
x['dominates_target']=x.gain>1
x['necessary_price_ratio']=1/x.quality
x['overhead_bound']=x.gain-1
x['cost_rescue']=(~x.dominates_nominal)&x.dominates_target
assert np.allclose(x.price*x.quality,x.gain)
x.to_csv(R/'tradeoff.csv',index=False)
print(x.groupby(['scale','arm'])[['dominates_nominal','dominates_target','cost_rescue']].sum())
