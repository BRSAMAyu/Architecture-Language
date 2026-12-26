"""Verify two dimension mismatches via SHA-bound actual terminal weights; no retraining."""
from pathlib import Path
import sys,json,hashlib,torch as t,numpy as np
sys.dont_write_bytecode=True
root=Path('data/r14_live');D=Path('../Antigravity-Research/experiments/server_8h_v02')
sys.path.insert(0,str(D.resolve()))
import models_v02 as models
import fit_unified_efficiency_law as law
t.set_num_threads(1)
weights=[];result=[]
real=models.SelectiveSSMBlock
class Recorded(real):
 def __init__(self,*a,**k):
  k['d_state']=32
  super().__init__(*a,**k)
for row in json.loads((root/'weights.json').read_text()):
 mid=row['model'];h=row['sha'];p=root/'weights'/h[:2]/h
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 sd=t.load(p,map_location='cpu',weights_only=True)
 weights.append(sd)
 original=models.build_model(mid,'W512',scale='tiny')
 bkey='blocks.0.b_proj.weight';assert sd[bkey].shape==(32,192) and original.state_dict()[bkey].shape==(16,192)
 models.SelectiveSSMBlock=Recorded
 try:
  m=models.build_model(mid,'W512',scale='tiny')
  m.load_state_dict(sd,strict=True)
  params=sum(p.numel() for p in m.parameters())
  assert all(isinstance(b,real) for b in m.blocks)
  v=law.extract_topology_features('W512',mid,'tiny')
  mh=row['manifest'];manifest=json.loads((Path('data/r14_fix/blobs')/mh[:2]/mh).read_bytes())
  assert v['params_total']==params==manifest['params']['total']
  fwd=manifest['flop_audit_batch2']
  rate=((3*fwd['dispatch_fwd_matrix']+2*fwd['dispatch_fwd_scalar'])*16+12*params)/(32*512)
  assert np.isclose(v['c_unit'],rate)
  print(mid,params,rate,len(m.blocks))
  result.append(dict(**row,features=v))
 finally:models.SelectiveSSMBlock=real
print('same tensors',len(weights[0]),sum(t.equal(v,weights[1][k]) for k,v in weights[0].items()))
Path('results/r14_tiny.json').write_text(json.dumps(result,indent=1))
