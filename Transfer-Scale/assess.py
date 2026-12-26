"""Offline new-paper intake, structure priors and identified bounds from archived curves."""
import argparse,json,math
from pathlib import Path
import numpy as np
from compare import integrate
from scale import predict
root=Path(__file__).parent
def assess(d):
 z={'status':'uncalibrated','certified_new_paper_1pct':False}
 if d.get('same_protocol') is not True or not d.get('protocol'):
  return dict(z,reason='Need shared evaluation, data-access and search protocol')
 a,b=d['A'],d['B']
 if d.get('architecture_only',False) and any('points' in s for s in [a,b]):raise ValueError('Blind forecast cannot contain measured points')
 if all('cost_per_unit' in s for s in (a,b)):
  fa,fb=[float(s['cost_per_unit']) for s in [a,b]]
  if not 0<min(fa,fb)<=max(fa,fb)<math.inf:raise ValueError('Positive cost required')
  z['A_wins_if_DA_over_DB_less_than']=fb/fa
 if d['protocol']=='causal_sequence' and all('layers' in s for s in (a,b)):
  if a['context']!=b['context']:raise ValueError('Context mismatch')
  if 1024<=a['context']<=32768:
   z['status']='exploratory'
   z['forecast_CB_over_CA']={k:predict(a,b,c) for k,c in json.load(open(root/'results/coefficients.json')).items() if k in ['read','work','both']}
 if not all('points' in s for s in (a,b)):return z
 if not d.get('unit') or d['unit'] in ['seconds','time','money']:raise ValueError('Shared theoretical cost unit required')
 def xy(s):
  p=np.array(s['points'],float)
  if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all() or np.min(p[:,0])<=0 or len(set(p[:,0]))<len(p):raise ValueError('Need two or more distinct positive costs; aggregate replicates first')
  if d['quality']=='higher':p[:,1]*=-1
  elif d['quality']=='ppl':
   if min(p[:,1])<1:raise ValueError('PPL must be >= 1')
   p[:,1]=np.log(p[:,1])
  elif d['quality']!='loss':raise ValueError('Unsupported quality')
  return p
 p,q=xy(a),xy(b)
 for s in (p,q):
  if (np.diff(s[s[:,0].argsort(),1])>=0).any():raise ValueError('Nonmonotone series; resolve uncertainty before inversion')
 r=integrate(p,q)
 if r is None:return dict(z,measurement='No overlap')
 lo,hi,l,m,u,_,_,_=r
 z['measurement']={'quality_band_lower_is_better':[lo,hi],'cost_unit':d['unit'],'CB_over_CA':[math.exp(l),math.exp(u)],'log_linear_point':math.exp(m),'minimax_error':math.expm1((u-l)/2),'direction':'A' if l>0 else 'B' if u<0 else 'uncertain','note':'Conditional on exact nodes. Excludes study uncertainty.'}
 return z
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');x=p.parse_args();print(json.dumps(assess(json.load(open(x.path))),indent=2))
