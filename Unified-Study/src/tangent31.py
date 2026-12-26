from pathlib import Path
import torch as t,numpy as np,json,hashlib,tempfile,os,itertools,multiprocessing as mp
import pairs29,pairs30
base=Path('/root/autodl-tmp/codex-eff02/e31')
def run(spec):
 ver,k,h,seed=spec;fp=base/('_'.join(map(str,spec))+'.json')
 if fp.exists():return
 t.manual_seed(seed);m=(pairs29 if ver==29 else pairs30).Model(2,h,2,k)
 f=m(pairs29.x);d=f[:,1]-f[:,0];s=pairs29.s
 rms=d.detach().square().mean().sqrt().item()
 stats=[]
 for i,j in pairs29.pairs:
  z=(s[:,i]*s[:,j]*d).mean()
  g=t.autograd.grad(z,list(m.parameters()),retain_graph=True)
  l1=[w.double().abs().sum().item() for w in g]
  l2=[w.double().square().sum().item() for w in g]
  stats.append(dict(ver=ver,kind=k,h=h,seed=seed,i=i,j=j,rms=rms,L1=sum(l1),L2sq=sum(l2),groups_L1=l1,groups_L2sq=l2,init=z.detach().item()))
 with tempfile.NamedTemporaryFile(dir=base,mode='w',delete=False) as v:
  json.dump(stats,v,allow_nan=False);v.flush();os.fsync(v.fileno())
 os.replace(v.name,fp)
if __name__=='__main__':
 t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True);base.mkdir(exist_ok=True,parents=True)
 jobs=list(itertools.product([29,30],pairs29.kinds,[32,64],range(12700,12708)))
 with mp.get_context('fork').Pool(20) as p:
  for i,_ in enumerate(p.imap_unordered(run,jobs)):
   if i%20==0:print(i,flush=True)
