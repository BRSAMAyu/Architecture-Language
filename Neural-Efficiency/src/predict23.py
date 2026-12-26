from pathlib import Path
import hashlib,numpy as np,pandas as pd,json
from scipy.stats import spearmanr
from scipy.optimize import minimize
from scipy.special import expit
R=Path('results');root=Path('data/e23')
checks=json.loads((root/'checksums.json').read_text());assert len(checks)==2195
feat=[]
for name,h in checks.items():
 b=(root/name).read_bytes();assert hashlib.sha256(b).hexdigest()==h
 d=json.loads(b);u=np.array(d['reps'])
 assert u.shape==(12,14) and np.isfinite(u).all()
 assert (u[:,0]==np.repeat(np.arange(6),2)).all() and (u[:,1]==np.arange(12)%2).all()
 # logarithms for positive amplitudes, asinh on signed finite-step values
 x=np.c_[u[:,2],np.log(u[:,3:6]),u[:,7],np.arcsinh(u[:,9:11]),np.arcsinh(u[:,12:14])]
 feat.append([d['job'],*np.median(x[1::2]-x[::2],0)])
cols='base g1 g2 w cos23 raw dev clipped devclip'.split()
f=pd.DataFrame(feat,columns=['job_p',*cols]);f.to_csv(R/'e23_features.csv',index=False)
s=pd.read_csv(R/'transport_features.csv')
d=pd.read_csv(R/'nds_window.csv.gz').merge(f,on='job_p',validate='1:1').merge(s,on='job_p',validate='1:1')
assert len(d)==2195
g=np.log(np.concatenate([d[k].str.split(',',expand=True).to_numpy(float) for k in ['depths','widths']],axis=1))
x=d[cols].to_numpy();syn=d[list(s.columns[1:])].to_numpy()
fold=d.depths.map(lambda a:int(hashlib.sha256(a.encode()).hexdigest()[:12],16)%5).to_numpy();d['fold']=fold
report=[]
for name,values in [('20',np.log(d.factor_20)),('window',np.log(d.area42)),('hit',d.factor_20.notna().astype(float))]:
 y=values.to_numpy();ok=np.isfinite(y)
 for tag,A in [('mean',g[:,:0]),('size',g),('syn',np.c_[g,syn]),('real',np.c_[g,x]),('both',np.c_[g,syn,x])]:
  pred=np.zeros(len(d))
  for i in range(5):
   te=fold==i;tr=~te&ok&~d.widths.isin(set(d.widths[te])).to_numpy()
   mu=A[tr].mean(0);sd=A[tr].std(0);sd[sd<1e-7]=1
   Z=(A-mu)/sd;T=Z[tr];v=y[tr]
   if name=='hit':
    T=np.c_[np.ones(len(v)),T]
    def fun(b):
     z=T@b
     return (np.logaddexp(0,z)-v*z).sum()+.5*(b[1:]@b[1:]),T.T@(expit(z)-v)+np.r_[0,b[1:]]
    out=minimize(fun,np.zeros(T.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-13})
    assert out.success
    pred[te]=expit(out.x[0]+Z[te]@out.x[1:])
   else:
    w=np.linalg.solve(T.T@T+np.eye(T.shape[1]),T.T@(v-v.mean()))
    pred[te]=v.mean()+Z[te]@w
  row=dict(target=name,method=tag,n=ok.sum())
  if name=='hit':row['brier']=np.mean((pred-y)**2)
  else:
   f=np.exp(abs(pred[ok]-y[ok]))
   row.update(median=np.median(f),p90=np.quantile(f,.9),in101=(f<=1.01).mean(),within1=(abs(np.exp(pred[ok]-y[ok])-1)<=.01).mean(),rho=spearmanr(y[ok],pred[ok]).statistic)
  d[name+'_'+tag]=pred if name=='hit' else np.exp(pred)
  report.append(row)
d.to_csv(R/'e23_predictions.csv.gz',index=False)
s=pd.DataFrame(report);s.to_csv(R/'e23_metrics.csv',index=False);print(s.round(5).to_string(index=False))
