from pathlib import Path
import numpy as np,pandas as pd,itertools
from scipy.stats import binomtest
R=Path('results');rec=[];summary=[]
S=np.array(list(itertools.product([-1.,1.],repeat=8)));S=S[S.prod(1)<0]
for v,pos in [(29,-1),(30,7),(32,3)]:
 t=pd.read_csv(R/f'e{v}_runs.csv')
 maxerr=0;rows=[]
 for row in t.itertuples():
  with np.load(Path(f'data/e{v}/{row.job}.npz')) as z:
   f=z['logits'].astype('float64');steps,L,E=z['grid'].T
   assert np.isfinite(z['trace']).all() and len(z['trace'])==256
  signal=(f*S[:,row.i]*S[:,row.j]).mean(1)/2/np.log(2)
  pen=(np.logaddexp(f/2,-f/2).mean(1)-np.log(2))/np.log(2)
  maxerr=max(maxerr,abs(1-L-signal+pen).max())
  rows.extend(zip(itertools.repeat(row.job),steps.astype(int),signal,pen))
  if not row.kind.startswith('att'):continue
  group='full' if pos<0 else 'one' if pos in [row.i,row.j] else 'both'
  o=dict(ver=v,group=group,seed=row.seed,lr=row.lr,h=row.h,kind=row.kind,job=row.job,Fstep=row.mm,extra=128*12*64*int(row.kind[-1]))
  for cutoff in [.8,.9,.95,.99]:
   good=E<=1-cutoff+1e-12
   g=steps[1:][good[:-1]&good[1:]&(steps[:-1]>0)]
   rec.append(dict(**o,cutoff=cutoff,hit=int(len(g)>0),confirmed=g[0] if len(g) else np.nan,restricted=g[0] if len(g) else 256))
 print(v,'max residual',maxerr);assert maxerr<5e-6
 pd.DataFrame(rows,columns=['job','step','signal_bits','penalty_bits']).to_parquet(f'data/signal{v}.parquet',index=False)
g=pd.DataFrame(rec)
g.to_parquet('data/confirmed.parquet',index=False)
for (v,k,cut),x in g.groupby(['ver','group','cutoff']):
 for name,h in x.groupby('kind'):
  cens=h.restricted.sort_values().values
  med=cens[(len(h)-1)//2] if h.hit.mean()>=.5 else np.nan
  summary.append(dict(ver=v,group=k,kind=name,cutoff=cut,hit_rate=h.hit.mean(),median_confirm=med,mean_capped=h.restricted.mean(),capped_cost=(h.restricted*h.Fstep).mean(),sens=(h.restricted*(h.Fstep+h.extra)).mean()))
p=pd.DataFrame(summary)
p.to_csv(R/'confirmation.csv',index=False)
print(p.query('ver==32 and cutoff==0.9').to_string(index=False))
blocks=pd.read_csv(R/'head_blocks.csv')
r=blocks[blocks.ver==32].groupby(['other','seed','read']).mean().unstack()
s=[]
for m in ['att2','att4']:
 for col in ['delta','loggain']:
  d=r.loc[m,col][0]-r.loc[m,col][1]
  s.append(dict(kind=m,stat=col,mean=d.mean(),min=d.min(),max=d.max(),n=len(d),positive=(d>0).sum(),two_sided=binomtest(sum(d>0),len(d)).pvalue))
pd.DataFrame(s).to_csv(R/'seed_audit.csv',index=False)
