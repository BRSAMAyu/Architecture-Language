"""Pair scores, in natural-log compute. Local calibration, no benchmark labels required at query time."""
from math import log,log1p
def features(layers,context):
 # weight, explicit window, retained/compressed slots, read query dimensions,
 # conditional update of a persistent fixed-size state, nonlinear fast read
 if not isinstance(context,int) or context<1 or not layers:raise ValueError('Supply a positive context length and at least one layer')
 s=[0.]*6;total=0
 for weight,w,m,q,u,h in layers:
  if any(type(t)!=int for t in [weight,w,m,q,u,h]) or min(weight,m)<1 or min(w,q)<0 or w>context or max(u,h)>1 or min(u,h)<0:raise ValueError('Invalid layer')
  total+=weight
  for j,v in enumerate([min(m-1,q)/m,w,log1p(m)/log1p(context),u,h,int(w>0)]):s[j]+=weight*v
 s=[v/total for v in s];s[1]=-log1p(s[1]/12288)
 return s
names=['select','paircost','span','write','fast_mlp','attention']
def predict(x,y,co):
 import math
 if x['context']!=y['context']:raise ValueError('Different contexts')
 a,b=[features(i['layers'],i['context']) for i in [x,y]]
 return math.exp(sum((u-v)*co.get(k,0) for k,u,v in zip(names,a,b)))
if __name__=='__main__':
 import sys,json
 from pathlib import Path
 root=Path(__file__).parent
 d=json.load(open(sys.argv[1]))
 if d.get('protocol')!='causal_sequence' or d.get('same_protocol') is not True:sys.exit('No transferable coefficient for this protocol')
 co=json.load(open(root/'results/coefficients.json'))
 print(json.dumps({'experimental_only':{k:predict(d['A'],d['B'],v) for k,v in co.items()},'ratio':'C_B/C_A','certified_1pct':False},indent=2))
