"""Predict relative training compute in previously unseen geometries."""
import hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr
z=pd.read_csv('results/nds_pairs.csv.gz')
D=z.depths.str.split(',',expand=True).astype(float).to_numpy()
W=z.widths.str.split(',',expand=True).astype(float).to_numpy()
assert np.allclose(D.sum(1),z.blocks_p)
X={'constant':np.zeros((len(z),1)),'size':np.log(np.c_[z.params_p,z.F_epoch_proxy_p]),'depth':np.log(D.sum(1,keepdims=True)),'stages':np.log(np.c_[D,W])}
X['path_load']=np.c_[np.log(D.sum(1)),np.log((D/W).sum(1))]
def fold(s):return int(hashlib.sha256(s.encode()).hexdigest()[:12],16)%5
pred=[];summary=[]
for rule in ('widths','depths','joint'):
    for target in [20,30,10]:
        y=np.log(z['factor_'+str(target)].to_numpy())
        known=np.isfinite(y)
        for features,x in X.items():
            p=np.zeros_like(y); co=[]
            for k in range(5):
                axis='depths' if rule=='joint' else rule
                tst=z[axis].map(fold).to_numpy()==k
                tr=known&~tst
                if rule=='joint':
                    # leave out depth triples, remove any training width triples seen in held out subset
                    tr &= ~z.widths.isin(set(z.widths[tst])).to_numpy()
                assert not (set(z[axis][tr])&set(z[axis][tst]))
                if rule=='joint':assert not set(z.widths[tr])&set(z.widths[tst])
                m=x[tr].mean(0);s=x[tr].std(0);s[s<1e-9]=1
                a=(x-m)/s
                b=np.linalg.solve(a[tr].T@a[tr]+np.eye(x.shape[1]),a[tr].T@(y[tr]-y[tr].mean()))
                p[tst]=y[tr].mean()+a[tst]@b
                co.append(b/s)
            err=np.exp(abs(p[known]-y[known]))
            summary.append(dict(rule=rule,target=target,features=features,n=known.sum(),unresolved=(~known).sum(),median_factor=np.median(err),p90_factor=np.quantile(err,.9),within101=np.mean(err<=1.01),rho=spearmanr(y[known],p[known]).statistic if features!='constant' else None,coef=np.mean(co,axis=0).tolist()))
            if rule=='joint' and target==20:
                pred.append(pd.DataFrame(dict(job_p=z.job_p,job_r=z.job_r,features=features,pred_factor=np.exp(p),measured_factor=np.exp(y),reached=known)))
s=pd.DataFrame(summary)
s.to_csv('results/forecast.csv',index=False)
pd.concat(pred).to_csv('results/predictions.csv.gz',index=False)
print(s.query('rule=="joint" and target==20').round(3).to_string(index=False))
