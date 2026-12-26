import pandas as pd,numpy as np,json,hashlib,itertools
from pathlib import Path
R=Path('results');D=Path('data/e31')
basic=['lh','ll','ln','dist']
def compare(a,b,specs,pools=['reachable'],blocks=['plain','strict']):
 out=[];pred=[]
 for block,pool,(name,cols) in itertools.product(blocks,pools,specs.items()):
  tr0=a[a.closed==0] if pool!='all' else a
  te0=(b[b.closed==0] if pool=='reachable' else b).copy()
  for (fam,fold),t in te0.groupby(['family','fold']):
   q=tr0 if block=='plain' else tr0[(tr0.family!=fam)&(tr0.fold!=fold)]
   X=q[cols].values;T=t[cols].values;mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1
   X=(X-mu)/sd;T=(T-mu)/sd
   v=q.logsteps.values
   coeff=np.linalg.solve(X.T@X+np.eye(len(cols)),X.T@(v-v.mean()))
   te0.loc[t.index,'forecast']=T@coeff+v.mean()
  if pool=='gate':te0.loc[te0.closed==1,'forecast']=np.log(256)
  te0['block']=block;te0['pool']=pool;te0['spec']=name
  pred.append(te0[['kind','h','i','j','lr','family','block','pool','spec','logsteps','forecast','mm']])
  for fam,t in [('pooled',te0),*te0.groupby('family'),*te0[te0.family=='attention'].groupby('kind')]:
   y=t.forecast.to_numpy();e=y-t.logsteps.to_numpy()
   out.append(dict(pool=pool,block=block,spec=name,family=fam,n=len(y),mae=np.abs(e).mean(),medfactor=np.median(np.exp(abs(e))),p90=np.percentile(np.exp(abs(e)),90),within1=(abs(np.exp(e)-1)<=.01).mean(),impossible=((y<0)|(y>np.log(256))).sum()))
 z=pd.DataFrame(out);z=pd.concat([z,z[z.family.isin(a.family.unique())].groupby(['block','pool','spec'],as_index=False)[['mae','within1']].mean().assign(family='macro')],ignore_index=True)
 return z,pd.concat(pred)
if __name__=='__main__':
 known=json.load(open(D/'checksums.json'));assert len(known)==192
 probes=[]
 for fname,s in known.items():
  b=(D/fname).read_bytes();assert hashlib.sha256(b).hexdigest()==s
  records=json.loads(b);assert len(records)==28
  probes.extend(records)
 x=pd.DataFrame(probes);key=['ver','kind','h','i','j']
 assert (x.groupby(key).seed.nunique()==8).all() and len(x)==5376
 x['norm']=x.L1/(1+x.rms)
 x.to_parquet('data/e31_grid.parquet',index=False)
 y=x.groupby(key,as_index=False)[['norm','L1','L2sq']].mean()
 for k in ['norm','L1','L2sq']:y[k]=np.log(y[k].clip(lower=1e-12))
 a,b=[pd.read_csv(R/f'e{v}_predictions.csv').assign(ver=v).merge(y,on=key,validate='m:1') for v in [29,30]]
 assert len(a)==len(b)==672
 z,p=compare(a,b,dict(price=[],basic=basic,square=basic+['L2sq'],absolute=basic+['L1'],norm=basic+['norm'],simple=['ll','norm']))
 z.to_csv(R/'e31_transfer.csv',index=False);p.to_csv(R/'e31_transfer_rows.csv',index=False)
 print(z.query('family in ["pooled","macro"] and block=="strict"').round(4).to_string(index=False))
 for v,t in [(29,a),(30,b)]:
  z,p=compare(a,t,dict(price=[],basic=basic,kappa=['logk']),['all','gate'],['strict'])
  print(v,z.query('family=="pooled"').round(4).to_string(index=False))
  z.to_csv(R/f'e{v}_gate_test.csv',index=False)
