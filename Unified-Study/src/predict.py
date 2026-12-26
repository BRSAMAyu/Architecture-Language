"""E29 calibration only. Input response is E_seed[||grad E_x(y*f)||_1 / (1 + RMS(f))]."""
from pathlib import Path
import json,math,argparse
import numpy as np,pandas as pd
U=Path(__file__).resolve().parents[1]
def fit():
 x=pd.read_parquet(U/'data/e31_grid.parquet');x=x[x.ver==29].copy()
 key=['kind','h','i','j'];x['rho']=x.L1/(1+x.rms)
 q=pd.read_csv(U/'results/e29_predictions.csv').query('closed==0').merge(x.groupby(key,as_index=False).rho.mean(),on=key,validate='m:1')
 X=np.log(q[['lr','rho']].to_numpy());y=q.logsteps.to_numpy()
 mu=X.mean(0);sd=X.std(0);X=(X-mu)/sd
 b=np.linalg.solve(X.T@X+np.eye(2),X.T@(y-y.mean()))/sd
 return dict(intercept=float(y.mean()-mu@b),lr=float(b[0]),rho=float(b[1]),fit_n=len(q),min_rho=q.rho.min(),max_rho=q.rho.max())
def predict(p,lr,rho,mm,closed=False):
 if not mm>0 or not lr>0 or not (rho>=0):raise ValueError('Invalid input')
 val=math.log(256) if closed else p['intercept']+p['lr']*math.log(lr)+p['rho']*math.log(max(rho,1e-12))
 return dict(F_eff=mm*math.exp(val),steps_eff=math.exp(val),outside_budget=not 0<=val<=math.log(256),outside_fit=not (p['min_rho']<=rho<=p['max_rho'] and .001<=lr<=.003) and not closed)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--lr',type=float);ap.add_argument('--rho',type=float);ap.add_argument('--mm',type=float);ap.add_argument('--closed',action='store_true')
 args=ap.parse_args();p=fit()
 if args.mm:print(json.dumps(predict(p,**vars(args)),indent=2))
 else:
  print(p);(U/'results/coefficients.json').write_text(json.dumps(p,indent=2))
  for v,w in [(30,31),(32,33)]:
   x=pd.read_parquet(U/f'data/e{w}_grid.parquet');x=x[x.ver==v].copy();x['rho']=x.L1/(1+x.rms)
   key=['kind','h','i','j']
   q=pd.read_csv(U/'results/e32_forecasts.csv').query('spec=="simple" and block=="plain" and test==@tag',local_dict=dict(tag='29to'+str(v))).merge(x.groupby(key,as_index=False).rho.mean(),on=key)
   assert len(q)=={30:564,32:508}[v]
   y=np.array([predict(p,r.lr,r.rho,r.mm)['steps_eff'] for r in q.itertuples()])
   assert np.allclose(np.log(y),q.forecast)
