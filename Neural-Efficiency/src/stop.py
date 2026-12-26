from pathlib import Path
import pandas as pd,numpy as np
from cost import read
from followup import gather,summarize
r=Path('results')
for name in ['e02','e05','e08','e10','e11']:
    if name in ('e10','e11'):
        if len(list((Path('data')/name).glob('*.npz')))!={'e10':1152,'e11':1536}[name]:continue
        x=gather(name,'transfer' if name=='e10' else 'cross')
    else:x=read(name)
    if name=='e02':x['n']=3072
    keys=['ds','n','h','opt','L','seed','res']
    rows=[]
    for D in ('64','512','early'):
        z=x[x.step==int(D)] if D!='early' else x[x.step>=1]
        w=z.sort_values(['val','step','lr']).drop_duplicates(keys)
        p=w[w.res==0].merge(w[w.res==1],on=keys[:-1],suffixes=('_0','_1'),validate='1:1')
        p['gain']=p.test_0-p.test_1
        p['method']=D
        rows.append(p)
    pairs=pd.concat(rows)
    pairs.to_csv(r/(name+'_stop_pairs.csv.gz'),index=False)
    h=pairs.pivot(index=['ds','n','method','h','seed','opt'],columns='L',values='gain').reset_index()
    h['gain']=h[10]-h[2]
    s=summarize(h,['ds','n','method'])
    s.to_csv(r/(name+'_stop.csv'),index=False)
    print(name,s.pivot(index=['ds','n'],columns='method',values='mean').round(4).to_string())
