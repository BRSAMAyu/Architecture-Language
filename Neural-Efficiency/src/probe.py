import multiprocessing as mp, numpy as np, torch as t, json,math,itertools,hashlib,os,tempfile
from pathlib import Path
from torch.nn.functional import cross_entropy,layer_norm
from experiment import load
out=Path('e12');out.mkdir(exist_ok=True)
cache={}
def data(ds):
    if ds not in cache:
        if ds in ['wt','text','cifar8']:
            f={'wt':'letters_wt','text':'text','cifar8':'cifar8'}[ds]
            with np.load('data/'+f+'.npz') as z: x,y=t.from_numpy(z['arr_0']).float(),t.from_numpy(z['arr_1']).long()
        else:x,y,*_=load(ds,0)
        cache[ds]=x.flatten(1),y
    return cache[ds]
def jobs():
    for s,ds in itertools.product(range(8),['optdigits','fashion','pendigits','text','wt','cifar8']):
        ns=[3072,12288,40960] if ds in ('wt','cifar8') else [384,1536,3072]
        for n,h,L in itertools.product(ns,[48,128],[2,6,10]):yield ds,n,h,L,s
def job(j):
    ds,n,h,L,seed=j
    path=out/('_'.join(map(str,j))+'.json')
    if path.exists():return
    X,Y=data(ds)
    if n!=len(X):
        ids=np.random.default_rng(43117+seed).permutation(len(X))[:n]
        x,y=X[ids],Y[ids]
    else:x,y=X,Y
    d=x.shape[1];C=27 if ds in ['text','wt'] else 10
    gen=t.Generator().manual_seed(seed+73133)
    def make(a,b):return (t.randn(a,b,generator=gen)/math.sqrt(a)).requires_grad_()
    stem=make(d,h);head=make(h,C)
    W=[make(h,h) for _ in range(2*L)]
    def grads(u,v,res):
        z=layer_norm(u@stem,(h,))
        for a,b in zip(W[::2],W[1::2]):
            f=(z@a).relu()@b
            z=layer_norm(f+z if res else f,(h,))
        logits=z@head
        loss=cross_entropy(logits,v)
        G=t.autograd.grad(loss,[stem,*W,head])
        dot=t.cat([a.flatten() for a in G])
        return dot,float(G[0].norm()/G[-1].norm().clamp_min(1e-9)),float(-(logits.detach().softmax(1)*logits.detach().log_softmax(1)).sum(1).mean())
    a=[];probe=t.Generator().manual_seed(595051+seed)
    rng=np.random.default_rng(1367+seed)
    for rep in range(32):
        I=rng.choice(n,size=256,replace=False)
        for mode,U,V in [('real',x[I],y[I]),('scramble',x[I],y[rng.permutation(I)]),('synthetic',t.randn(256,d,generator=probe),t.randint(C,(256,),generator=probe))]:
            for res in (0,1):
                ga,r,e=grads(U[:128],V[:128],res)
                gb,r2,e2=grads(U[128:],V[128:],res)
                a.append([rep,mode,res,float(ga@gb),float(ga.norm()*gb.norm()),(r+r2)/2,(e+e2)/2])
    with tempfile.NamedTemporaryFile(dir=out,delete=False,mode='w') as f:
        json.dump(dict(config=j,d=d,c=C,rep=a),f,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)
if __name__=='__main__':
    t.set_num_threads(1);t.set_num_interop_threads(1)
    print(len(list(jobs())),flush=True)
    with mp.get_context('fork').Pool(22) as pool:
        for i,_ in enumerate(pool.imap_unordered(job,jobs())):
            if i%24==0:print(i,flush=True)
