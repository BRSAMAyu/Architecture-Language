"""E01. Independent shared versus locally connected study. Run from project directory."""
import hashlib,json,os,sys,math,time,subprocess,shutil,tempfile,fcntl
from pathlib import Path
from itertools import product
import numpy as np
import torch as t
from torch.nn.functional import cross_entropy
import multiprocessing as mp

root=Path(__file__).resolve().parents[1]
out=root/'e03'
out.mkdir(exist_ok=True)
raw=Path('/root/autodl-tmp/ice-research/run_live/data')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
code=sha(Path(__file__))
hashes=dict(optdigits='4bda60fc04f1b1d884fe77fe4939f12e39879b4bccbcf60acdb83a7f437ea6f3',pendigits='309315941fc4043978f2b33531ac8ecc88f642bce5c06de32b0abae40c9dc255',fashion='e89e8b54f7373d2305996f06a8c8a1cea8b84b2a990905a0d0d8e9d35703cfe0',cifar='195b1812e313b72a1dfdcb131890c5112f3ed11fb8ed92849f47354251df4151')
cache={}
def load(ds,perm):
    if (ds,perm) in cache:return cache[ds,perm]
    fp=(root/'data/fashion.npz' if ds=='fashion' else raw/('cifar10_v.npz' if ds=='cifar' else ds+'.npz'))
    assert sha(fp)==hashes[ds]
    with np.load(fp) as f:
        a=[t.from_numpy(f[k].copy()) for k in (['x_tr','y_tr','x_va','y_va','x_te','y_te'] if ds=='cifar' else [f'arr_{i}' for i in range(6)])]
    xs=[]
    for x,y in zip(a[::2],a[1::2]):
        if ds=='pendigits':
            if perm:x=x[:,np.random.default_rng(17353).permutation(8)]
        else:
            n=len(x);side=32 if ds=='cifar' else 8
            x=x.reshape(n,-1,side*side)
            if perm:x=x[:,:,np.random.default_rng(17353).permutation(side**2)]
            # 4 x 4 regions, irrespective of image resolution
            x=x.reshape(n,-1,4,side//4,4,side//4).permute(0,2,4,1,3,5).reshape(n,16,-1)
        xs.extend([x.contiguous() if ds=='cifar' else (x.float()-.5)*2,y.long()])
    cache[ds,perm]=xs
    return xs
def jobs(gpu):
    for seed in range(4 if gpu else 12):
        for ds in (['cifar'] if gpu else ['optdigits','fashion','pendigits']):
            P=8 if ds=='pendigits' else 16
            for width,n,lr,perm,groups in product(([128,384] if gpu else [16,64,256]),([45000,11250] if gpu else [3072,768]),[.03,.1,.3],[0,1],[1,P,4]):
                if groups==1:
                    for power in (1,.5):yield (ds,seed,width,n,lr,perm,groups,power)
def key(j):return '_'.join(map(str,j))
def write(p,fn):
    with tempfile.NamedTemporaryFile(dir=out,delete=False) as f:
        fn(f); f.flush();os.fsync(f.fileno())
    os.replace(f.name,p)
def run(j):
    ds,seed,h,n,lr,perm,g,power=j; gpu=ds=='cifar'
    dev='cuda' if gpu else 'cpu'
    fp=out/key(j)
    end=Path(str(fp)+'.npz')
    if end.exists():return
    lock=open(str(fp)+'.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    if end.exists():return
    if shutil.disk_usage(out).free<3*2**30:raise OSError('reserve disk')
    x,y,v,z,u,q=load(ds,perm)
    n0,P,d=x.shape
    B=250 if gpu else 128
    assert n%B==0
    steps=2048 if gpu else 1024
    rng=np.random.default_rng(102931+seed)
    ids=rng.permutation(n0)[:n]
    index=np.concatenate([rng.permutation(ids) for _ in range(math.ceil(steps*B/n))])[:steps*B].reshape(steps,B)
    idx=t.from_numpy(index).to(dev)
    cpu=t.Generator().manual_seed(51237+seed)
    base=t.randn(d,h,generator=cpu)*math.sqrt(2/d)
    w=base.repeat(g,1,1).to(dev).requires_grad_()
    r=(t.randn(P*h,10,generator=cpu)/math.sqrt(P*h)).to(dev).requires_grad_()
    scale=math.sqrt(16/(P*h))
    def logits(X,W=w):
        blocks=X.reshape(-1,g,P//g,d).transpose(0,1).reshape(g,-1,d)
        hidden=t.bmm(blocks,W).reshape(g,len(X),-1).transpose(0,1).reshape(len(X),P*h)
        return (hidden.relu()@r)*scale
    # Initialization-only train split diagnostic. Same function and tied gradient projection.
    def grad(a):
        wi=base.repeat(P,1,1).to(dev).requires_grad_()
        b=x[a].transpose(0,1)
        scores=(t.bmm(b,wi).transpose(0,1).reshape(len(a),P*h).relu()@r)*scale
        assert t.allclose(scores,logits(x[a]),atol=2e-5,rtol=2e-5)
        gr=t.autograd.grad(cross_entropy(scores,y[a]),wi)[0]
        return gr.reshape(g,-1,d,h).sum(1).flatten()
    a,b=grad(idx[0]),grad(idx[1])
    dot=float(a@b);cos=dot/max(1e-20,float(a.norm()*b.norm()))
    pars=w.numel()+r.numel()
    # First matmul has no input gradient. Second has two backward matmuls.
    mm=B*P*h*(4*d+6*10)
    update=2*pars
    ref=mm+update+B*(P*h+10*2+10*5) # proxies for relu back, score scaling, softmax-loss
    meta=dict(power=power,job=key(j),ds=ds,seed=seed,h=h,n=n,lr=lr,perm=perm,g=g,P=P,d=d,B=B,steps=steps,params=pars,grad_dot=dot,grad_cos=cos,mm=mm,update=update,ref=ref,sha256=hashes[ds],code=code,torch=str(t.__version__),device=dev,idx_hash=hashlib.sha256(index.tobytes()).hexdigest())
    rows=[]; samples=[];trace=[]; states={}
    @t.no_grad()
    def evaluate(step):
        row=[step]
        for A,Y in [(v,z),(u,q)]:
            scores=t.cat([logits(chunk) for chunk in A.split(1024)])
            nll=cross_entropy(scores,Y,reduction='none')/math.log(2)
            pred=scores.argmax(1)
            row.extend([float(nll.mean()),float((pred!=Y).float().mean())])
            if step==steps:samples.extend([nll.cpu().numpy(),pred.byte().cpu().numpy()])
        assert np.isfinite(row).all()
        rows.append(row)
        if step in (32,256,1024,steps) and gpu:
            states['w'+str(step)]=w.detach().cpu().numpy().copy()
            states['r'+str(step)]=r.detach().cpu().numpy().copy()
    start=time.monotonic(); evaluate(0)
    for k,I in enumerate(idx,1):
        loss=cross_entropy(logits(x[I]),y[I])
        loss.backward()
        with t.no_grad():
            trace.append(t.stack([loss.detach(),w.grad.norm(),r.grad.norm()]))
            w.add_(w.grad,alpha=-lr/(P**power));r.add_(r.grad,alpha=-lr)
            w.grad=r.grad=None
        if k&(k-1)==0 or k in [48,96,192,384,768,1536]:evaluate(k)
        if gpu and k%32==0:
            t.cuda.synchronize()
            duration=time.monotonic()-start
            if k%128==0 or k==32:
                live=subprocess.check_output(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],'--query-compute-apps=pid','--format=csv,noheader'],text=True)
                others=sum(l.strip().isdigit() and int(l)!=os.getpid() for l in live.splitlines())
            if others: time.sleep(min(1.5,2*duration))
            start=time.monotonic()
    write(end,lambda f:np.savez(f,meta=json.dumps(meta),rows=np.array(rows),trace=t.stack(trace).cpu().numpy(),val_bits=samples[0],val_pred=samples[1],test_bits=samples[2],test_pred=samples[3],W=w.detach().cpu().numpy(),R=r.detach().cpu().numpy(),**states))
    return key(j)
if __name__=='__main__':
    gpu=False
    t.set_num_threads(1);t.set_num_interop_threads(1)
    t.use_deterministic_algorithms(True)
    todo=[j for j in jobs(gpu) if not (out/(key(j)+'.npz')).exists()]
    print(code,len(todo),flush=True)
    if gpu:
        t.backends.cuda.matmul.allow_tf32=False
        t.cuda.set_per_process_memory_fraction(.095)
        # A single copy per transformation. Stop before claiming further work on pressure.
        for perm in [0,1]:cache['cifar',perm]=[a.cuda() for a in load('cifar',perm)]
        for j in list(jobs(True))[int(sys.argv[2])::2]:
            if t.cuda.mem_get_info()[0]<4*2**30:break
            print(run(j),flush=True)
    else:
        with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:
            for k,j in enumerate(pool.imap_unordered(run,todo)):
                if k%40==0:print(k,j,flush=True)
