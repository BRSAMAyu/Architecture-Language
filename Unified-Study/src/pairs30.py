import torch as t,numpy as np,os,json,hashlib,itertools,tempfile,shutil,multiprocessing as mp
from pathlib import Path
from operators import Model as Parent,kinds
class Last(t.nn.Linear):
 def forward(self,x):return super().forward(x[:,-self.in_features:])
class Model(Parent):
 def __init__(self,d,h,c,k):
  super().__init__(d,h,c,k)
  with t.random.fork_rng(devices=[]):
   t.manual_seed(t.initial_seed()+3487)
   self.head=Last(h,c,bias=False)
import torch.nn.functional as F
out=Path('/root/autodl-tmp/codex-eff02/e30')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
code=sha(__file__);op=sha(Path(__file__).with_name('operators.py'))
pairs=list(itertools.combinations(range(8),2))
s=t.tensor(list(itertools.product([-1.,1.],repeat=8)))
x=F.one_hot((s>0).long(),2).float()
train=s.prod(1)>0
def run(q):
 k,h,a,b,seed,lr=q
 target=s[:,a]*s[:,b];labels=(target>0).long()
 assert target[train].sum()==target[~train].sum()==0
 name='_'.join(map(str,q));file=out/(name+'.npz')
 if file.exists():return
 if shutil.disk_usage(out).free<8*2**30:raise OSError('reserve')
 t.manual_seed(seed);m=Model(2,h,2,k)
 digest=lambda p:hashlib.sha256(b''.join(w.detach().numpy().tobytes() for w in p)).hexdigest()
 P=sum(p.numel() for p in m.parameters())
 mix={'linear':64*h,'conv':24*h*h,'rnn':16*h*h,'lstm':64*h*h}.get(k,32*h*h+128*h)
 mm=128*(4*8*2*h+6*(mix+32*h*h+h*2))
 meta=dict(job=name,kind=k,h=h,i=a,j=b,seed=seed,lr=lr,mm=mm,P=P,code=code,op=op,init=digest(m.parameters()),shared=digest(v for z,v in m.named_parameters() if not z.startswith(('mix','proj'))))
 save={}
 if lr==0:
  f=m(x);c=f[:,1]-f[:,0];z=(target*c).mean();z.backward()
  save['tangent']=np.array([w.grad.double().square().sum().item() for w in m.parameters()])
  save['initial']=c.detach().numpy();meta['kappa']=float(save['tangent'].sum())
 else:
  opt=t.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,foreach=False)
  xx=x[train];yy=labels[train];u=x[~train];v=labels[~train]
  trace=[];grid=[];snap=[]
  for step in range(257):
   if step:
    opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(xx),yy);loss.backward()
    trace.append([loss.item(),m.input.weight.grad.norm().item(),m.head.weight.grad.norm().item()])
    opt.step()
   if step<=16 or step%8==0:
    with t.no_grad():
     f=m(u);g=F.cross_entropy(f,v)/np.log(2);err=(f.argmax(1)!=v).float().mean()
     grid.append([step,g.item(),err.item()]);snap.append((f[:,1]-f[:,0]).numpy())
  save.update(trace=np.array(trace),grid=np.array(grid),logits=np.stack(snap))
  for key,w in m.state_dict().items():save[key]=w.numpy()
  for j,w in enumerate(m.parameters()):
   for n,val in opt.state[w].items():save[f'opt_{j}_{n}']=val.numpy()
 assert all(np.isfinite(v).all() for v in save.values())
 with tempfile.NamedTemporaryFile(dir=out,delete=False) as z:
  np.savez(z,meta=json.dumps(meta),**save);z.flush();os.fsync(z.fileno())
 os.replace(z.name,file)
if __name__=='__main__':
 out.mkdir(exist_ok=True,parents=True);t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True)
 jobs=[(k,h,a,b,9300+i if not lr else 10300+i,lr) for k in kinds for h in [32,64] for a,b in pairs for lr in [0,.001,.003] for i in range(4 if not lr else 2)]
 np.random.default_rng(812371).shuffle(jobs);print(len(jobs),code,op,flush=True)
 with mp.get_context('fork').Pool(22) as p:
  for i,_ in enumerate(p.imap_unordered(run,jobs),1):
   if i%100==0 or i==len(jobs):print(i,flush=True)
