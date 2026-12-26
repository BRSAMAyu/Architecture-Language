import json,torch as t,pandas as pd,numpy as np,hashlib
from pathlib import Path
a=np.load('data/nds100.npz')['error_pct']
i=pd.read_csv('data/nds_index.csv.gz',usecols=['job','row']).set_index('job').row
z=pd.read_csv('results/nds_pairs.csv.gz').query('widths=="16,32,64"')
D={e['job']:e for e in json.loads(Path('data/bridge_design.json').read_text())}
raw=[]
for f in sorted(Path('data/e07').glob('*.pt')):
    o=t.load(f,weights_only=True,map_location='cpu')
    m=o['meta'];h=m['geometry']
    assert h==D[h['job']] and h['params']==m['params'] and h['mac']==m['mac'] and m['code']==hashlib.sha256(Path('src/bridge.py').read_bytes()).hexdigest()
    assert o['k']==16875 and int(o['weights']['bn0.num_batches_tracked'])==16875 and t.isfinite(o['trace']).all()
    for step,val in o['eval'].items():
        raw.append(dict(job=h['job'],depths=','.join(map(str,h['depths'])),skip=h['skip'],params=m['params'],seed=m['seed'],step=step,cost=step*128*6*h['mac'],published_proxy=step*128*6*h['published'],err=100*val['test']['error'],bits=val['test']['nll'],v_error=100*val['val']['error'],idx=m['idx_hash']))
d=pd.DataFrame(raw)
if len(d):
    d.to_csv('results/e07_curves.csv',index=False)
    j=d[d.step==16875]
    w=j[j.skip==0].merge(j[j.skip==1],on=['seed','depths','idx'],suffixes=('_p','_r'),validate='1:1')
    w['gain']=w.err_p-w.err_r
    for k in [48,100,43]:
        w['public_'+str(k)]=a[i.loc[w.job_p],k-1]-a[i.loc[w.job_r],k-1]
    w.to_csv('results/e07_pairs.csv',index=False)
    print(w[['seed','depths','gain','public_48','public_100','public_43']].round(2).to_string(index=False))
