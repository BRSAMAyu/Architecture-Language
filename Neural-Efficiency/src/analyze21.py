import numpy as np,pandas as pd,json
from pathlib import Path
c=pd.read_csv('results/e07_curves.csv')
checks=json.loads(Path('data/e07/checksums.json').read_text())
rows=[]
for f in sorted(Path('data/e21').glob('*.npz')):
    with np.load(f) as z:
        assert checks[f.stem+'.pt']==str(z['parent'])
        for k in [2048,8192,16875]:
            v=[(z[f'p{k}_{j}']!=z['target']).mean()*100 for j in range(5)]
            b=[z[f'b{k}_{j}'].mean() for j in range(5)]
            rows.append(dict(job=int(z['job']),seed=int(z['seed']),step=k,clean=v[0],cleanbits=b[0],shift=np.mean(v[1:]),shiftbits=np.mean(b[1:]),up=v[1],down=v[2],left=v[3],right=v[4]))
a=pd.DataFrame(rows).merge(c,on=['job','seed','step'],validate='1:1')
assert len(a)==144 and (a.clean-a.err).abs().max()<.021
a.to_csv('results/e21_shifts.csv',index=False)
p=a[a.skip==0].merge(a[a.skip==1],on=['seed','depths','step'],suffixes=('_p','_r'),validate='1:1')
p['gain_clean']=p.clean_p-p.clean_r;p['gain_shift']=p.shift_p-p.shift_r
p['change']=p.gain_shift-p.gain_clean
p.to_csv('results/e21_pairs.csv',index=False)
s=p.groupby(['step','depths'])[['gain_clean','gain_shift','change']].mean().reset_index()
s.to_csv('results/e21_summary.csv',index=False)
print(s[s.step==16875].round(3).to_string(index=False))
print(s.groupby('step')[['gain_clean','gain_shift','change']].mean())
