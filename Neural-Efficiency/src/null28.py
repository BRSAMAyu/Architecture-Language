import csv,json,math,torch as t,numpy as np,os,multiprocessing as mp,tempfile
from pathlib import Path
from transport import TestNet
from experiment import raw,hashes,sha
from torch.nn.functional import cross_entropy
out=Path('/root/autodl-tmp/codex-eff02/e28')
def pair(model,x,y):
    p=list(model.parameters())
    def grad(a,b):
        loss=cross_entropy(model(a)[0],b)
        g=t.autograd.grad(loss,p)
        return loss.item(),g
    _,g=grad(x[:16],y[:16])
    base,h=grad(x[16:],y[16:])
    def dot(g,h):return sum((u*v).sum() for u,v in zip(g,h)).item()
    a=math.sqrt(dot(g,g));b=math.sqrt(dot(h,h));w=math.sqrt(dot([u.detach() for u in p],[u.detach() for u in p]))
    d=dot(g,h)
    r=[base,a,b,w,d,d/max(a*b,1e-15)]
    with t.no_grad():
        vals=[u.clone() for u in p]
        for eta in [.1,.1/max(1,a)]:
            for v,u,dv in zip(p,vals,g):v.copy_(u).add_(dv,alpha=-eta)
            loss=cross_entropy(model(x[16:])[0],y[16:]).item()
            r.extend([eta,base-loss,eta*d-(base-loss)])
    return r
def run(row):
    dst=out/(row['job_p']+'.json')
    if dst.is_file():return
    D,W=[list(map(int,row[k].split(','))) for k in ('depths','widths')]
    reps=[]
    for seed in range(6):
        ix=np.random.default_rng(9461+seed).choice(len(X),32,replace=False)
        x,y=X[ix],Y[ix]
        rng=np.random.default_rng(152098+seed)
        perm=np.r_[rng.permutation(16),16+rng.permutation(16)]
        y=y[perm]
        for j,s in enumerate('pr'):
            t.manual_seed(seed+88137)
            model=TestNet(D,W,j)
            assert sum(p.numel() for p in model.parameters())==int(row['params_'+s])
            reps.append([seed,j,*pair(model,x,y)])
    with tempfile.NamedTemporaryFile(mode='w',dir=out,delete=False) as f:
        json.dump(dict(job=int(row['job_p']),reps=reps),f,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,dst)
if __name__=='__main__':
    t.set_num_threads(1);t.set_num_interop_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    f=raw/'cifar10_v.npz'
    assert sha(f)==hashes['cifar']
    with np.load(f) as d:X=t.from_numpy(d['x_tr']);Y=t.from_numpy(d['y_tr']).long()
    tasks=list(csv.DictReader(open('data/geometry.csv')))
    assert len(tasks)==2195
    with mp.get_context('fork').Pool(23) as pool:
        for i,_ in enumerate(pool.imap_unordered(run,tasks)):
            if i%50==0:print(i,flush=True)
