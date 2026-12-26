import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
R=Path('results');a=pd.read_csv(R/'e29_predictions.csv');b=pd.read_csv(R/'e30_predictions.csv')
out=[]
for pool in ['all','reachable']:
 for block in ['readout','readout_family_pair']:
  for spec,cols in [('price',[]),('basic',['lh','ll','ln','dist']),('align',['lh','ll','ln','dist','logk']),('logk',['logk'])]:
   q=a if pool=='all' else a[a.closed==0];r=b if pool=='all' else b[b.closed==0]
   preds=np.zeros(len(r))
   for fam in r.family.unique():
    for fold in range(4):
     tr=q if block=='readout' else q[(q.family!=fam)&(q.fold!=fold)]
     te=((r.family==fam)&(r.fold==fold)).values
     if not te.any():continue
     X=tr[cols].values;T=r[te][cols].values
     mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1;X=(X-mu)/sd;T=(T-mu)/sd
     v=tr.logsteps.values
     coeff=np.linalg.solve(X.T@X+np.eye(len(cols)),X.T@(v-v.mean()))
     preds[te]=T@coeff+v.mean()
   key=pool+'_'+block+'_'+spec
   b.loc[r.index,key]=preds
   for fam in [*sorted(r.family.unique()),'pooled']:
    m=(r.family==fam).values if fam!='pooled' else np.ones(len(r),bool)
    truth=r.logsteps.values[m];y=preds[m];err=abs(y-truth)
    out.append(dict(pool=pool,block=block,model=spec,family=fam,n=len(y),mae=err.mean(),median=np.median(np.exp(err)),p90=np.percentile(np.exp(err),90),rho=spearmanr(y+np.log(r.mm.values[m]),r.logcost.values[m]).statistic,within1=(abs(np.exp(y-truth)-1)<=.01).mean()))
b.to_csv(R/'e30_transfer_rows.csv',index=False)
z=pd.DataFrame(out);z.to_csv(R/'e30_transfer.csv',index=False)
print(z.query('family=="pooled" and pool=="reachable"').round(4).to_string(index=False))
