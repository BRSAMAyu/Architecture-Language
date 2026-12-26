"""No test information in synthetic probes. Grouped transfer and incremental value."""
import hashlib,json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
d=pd.read_csv('results/nds_pairs.csv.gz')
f=[]
for path in Path('data/e13').glob('*.json'):
    trial=json.loads(path.read_text())
    assert len(trial['reps'])==24
    metrics=[]
    for r in trial['reps']:
        x=np.log(np.clip(r['layer'],1e-12,None))
        metrics.append([r['res'],*np.log(np.clip([r['direction'],r['stem']/max(1e-12,r['head']),r['out_rms']],1e-12,None)),r['cos'],r['grad_cos2'],np.std(x),x[0]-x[-1]])
    mat=np.array(metrics)
    A=mat[mat[:,0]==0,1:];B=mat[mat[:,0]==1,1:]
    f.append([int(trial['job']),*np.median(B-A,axis=0)])
cols=['derivative','grad_ratio','out_rms','cos','grad_cos2','layer_sd','layer_change']
x=pd.DataFrame(f,columns=['job_p',*cols]);x.to_csv('results/transport_features.csv',index=False)
assert len(x)==2195,'Partial data. No confirmatory scoring yet.'
d=d.merge(x,on='job_p',validate='1:1')
D=d.depths.str.split(',',expand=True).astype(float).to_numpy()
W=d.widths.str.split(',',expand=True).astype(float).to_numpy()
geom=np.log(np.c_[D,W])
diagnostic=d[cols].to_numpy()
def fold(s):return int(hashlib.sha256(s.encode()).hexdigest()[:12],16)%5
rows=[]
for t in [10,20,30]:
    y=np.log(d['factor_'+str(t)].to_numpy());ok=np.isfinite(y)
    for version,A in [('geometry',geom),('transport',diagnostic),('combined',np.c_[geom,diagnostic])]:
        pred=np.zeros_like(y)
        for k in range(5):
            te=d.depths.map(fold).to_numpy()==k
            mask=ok&~te&~d.widths.isin(set(d.widths[te])).to_numpy()
            m=A[mask].mean(0);s=A[mask].std(0);s[s<1e-7]=1
            Z=(A-m)/s
            b=np.linalg.solve(Z[mask].T@Z[mask]+np.eye(Z.shape[1]),Z[mask].T@(y[mask]-y[mask].mean()))
            pred[te]=y[mask].mean()+Z[te]@b
        err=np.exp(np.abs(pred[ok]-y[ok]))
        rows.append(dict(target=t,version=version,n=ok.sum(),median=np.median(err),p90=np.quantile(err,.9),rho=spearmanr(y[ok],pred[ok]).statistic,within101=(err<=1.01).mean()))
        d[f'pred_{version}_{t}']=np.exp(pred)
d.to_csv('results/transport_predictions.csv.gz',index=False)
s=pd.DataFrame(rows);s.to_csv('results/transport_metrics.csv',index=False)
print(s.round(4).to_string(index=False))
