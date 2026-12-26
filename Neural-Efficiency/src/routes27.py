"""Frozen E14. Matched operator replacements; train from scratch."""
import os,hashlib,math,multiprocessing as mp,json,tempfile,shutil
from itertools import product
from pathlib import Path
import numpy as np,torch as t
from torch import nn
from torch.nn.functional import cross_entropy,layer_norm
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
code=sha(__file__);root=Path("/root/autodl-tmp/codex-eff02/e27")
class Model(nn.Module):
    def __init__(self,d,h,C,b,c,skip):
        super().__init__()
        self.b=b;self.c=c;self.skip=skip
        self.input=nn.Linear(d,h,bias=False)
        self.layers=nn.ModuleList([nn.Conv1d(h,h,3,padding=1,bias=False) for i in range(5)])
        self.head=nn.Linear(8*h,C,bias=False)
        self.h=h
    def forward(self,x):
        z=[layer_norm(self.input(x),(self.h,))]
        for i,module in enumerate(self.layers,1):
            u=z[-1]
            if i==self.b:u=u+z[0]
            if i==5:u=u+z[self.c]
            z.append(layer_norm(module(u.transpose(1,2)).transpose(1,2),(self.h,)).relu())
        u=z[-1]+z[0] if self.skip else z[-1]
        return self.head(u.flatten(1))
def run(j):
    ds,seed,n,h,level,b,c,skip=j
    name='_'.join(map(str,j))
    fp=root/(name+'.npz')
    if fp.exists():return
    if shutil.disk_usage(root).free<8*2**30:raise OSError('reserve')
    im=ds=='cifar8'
    path=Path('data/cifar8.npz' if im else 'data/letters_wt.npz')
    check=Path('data/cifar8.sha').read_text().strip() if im else json.loads(Path('data/wtinfo.json').read_text())['sha']
    assert sha(path)==check
    with np.load(path) as raw:
        x,y,v,z,u,q=[t.from_numpy(raw["arr_"+str(i)]).long() if i%2 else t.from_numpy(raw["arr_"+str(i)]).float() for i in range(6)]
    if im:x,v,u=[a.transpose(1,2).reshape(-1,8,24) for a in (x,v,u)]
    ids=np.random.default_rng(43117+seed).permutation(len(x))[:n]
    x,y=x[ids],y[ids]
    B=128;steps=512;d=x.shape[-1];C=10 if im else 27
    rng=np.random.default_rng(seed+9411)
    ix=np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps*B/n))])[:steps*B].reshape(steps,B)
    lr=[.001,.003][level];t.manual_seed(seed+73133)
    m=Model(d,h,C,b,c,skip)
    digest=lambda vals:hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in vals)).hexdigest()
    init=digest(m.parameters());shared=digest(p for k,p in m.named_parameters() if not k.startswith(('mix','proj')))
    P=sum(p.numel() for p in m.parameters())
    opt=t.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,foreach=False)
    mm=B*(4*8*d*h+6*(5*24*h*h+8*h*C))
    adds=B*8*h*(2+skip)
    meta=dict(ds=ds,seed=seed,n=n,h=h,lr=lr,b=b,c=c,skip=skip,P=P,mm=mm,adds_forward=adds,job=name,code=code,torch=str(t.__version__),init=init,shared=shared,source=check,idx_hash=hashlib.sha256(ix.tobytes()).hexdigest(),subset_hash=hashlib.sha256(ids.tobytes()).hexdigest(),steps=steps,B=B)
    rows=[];trace=[];saved={}
    @t.no_grad()
    def evaluate(k):
        r=[k]
        for tag,X,Y in [('val',v,z),('test',u,q)]:
            a=t.cat([m(b) for b in X.split(512)])
            loss=cross_entropy(a,Y,reduction='none')/math.log(2)
            pred=a.argmax(1)
            r.extend([float(loss.mean()),float((pred!=Y).float().mean())])
            if k==steps:saved.update({tag+'_bits':loss.numpy(),tag+'_pred':pred.byte().numpy()})
        rows.append(r)
    evaluate(0)
    for k,I in enumerate(t.from_numpy(ix),1):
        opt.zero_grad(set_to_none=True);loss=cross_entropy(m(x[I]),y[I]);loss.backward()
        trace.append((float(loss.detach()),float(m.input.weight.grad.norm()),float(m.head.weight.grad.norm())))
        opt.step()
        if k&(k-1)==0 or k in (3,6,12,24,48,96,192,384):evaluate(k)
    assert np.isfinite(trace).all() and np.isfinite(rows).all()
    for j,u0 in enumerate(m.parameters()):
        for nm,tensor in opt.state[u0].items():saved[f'opt_{j}_{nm}']=tensor.detach().numpy()
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        np.savez(f,meta=json.dumps(meta),rows=np.array(rows),trace=np.array(trace),**{k:w.numpy() for k,w in m.state_dict().items()},**saved)
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,fp)
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True)
    jobs=list(product(['cifar8','text'],range(12),[12288],[32,64],range(2),[2,4],[1,3],[0,1]))
    np.random.default_rng(71639).shuffle(jobs)
    print(len(jobs),code,flush=True)
    with mp.get_context('fork').Pool(24) as pool:
        for i,_ in enumerate(pool.imap_unordered(run,jobs)):
            if i%24==0:print(i,flush=True)
