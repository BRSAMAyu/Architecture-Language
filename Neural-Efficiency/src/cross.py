import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from experiment import load,sha,t,np,Path,mp,product,json,hashlib,shutil,math,tempfile,fcntl
from torch.nn.functional import layer_norm,cross_entropy
out=Path('e11')
out.mkdir(exist_ok=True)
code=sha(Path(__file__))
def grid():
    for seed,ds,h,L,opt,level,res in product(range(8),['cifar8','text'],[48,128],[2,10,6],['momentum','adamw'],[0,1],[0,1]):
        for n in ([3072,12288,40960] if ds=="cifar8" else [40960]):yield seed,ds,h,L,opt,level,res,n
def run(j):
    seed,ds,h,L,opt,level,res,n=j
    lr=([.01,.05] if opt=='momentum' else [.001,.003])[level]
    name='_'.join(map(str,j))
    fp=out/(name+'.npz')
    if fp.exists():return
    if shutil.disk_usage(out).free<3*2**30:raise OSError()
    if ds=="cifar8":
        f=Path('data/cifar8.npz')
        assert sha(f)==Path("data/cifar8.sha").read_text().strip()
        C=10
    else:
        f=Path("data/letters_wt.npz")
        assert sha(f)==json.loads(Path('data/wtinfo.json').read_text())['sha']
        C=27
    with np.load(f) as raw:
        x,y,v,z,u,q=[t.from_numpy(raw["arr_"+str(i)]).long() if i%2 else t.from_numpy(raw["arr_"+str(i)]).float() for i in range(6)]
    x,v,u=[a.flatten(1) for a in [x,v,u]]
    ids=np.random.default_rng(43117+seed).permutation(len(x))[:n]
    x,y=x[ids],y[ids]
    B=128;steps=512;d=x.shape[1]
    rng=np.random.default_rng(seed+9411)
    ix=np.concatenate([rng.permutation(len(x)) for _ in range(math.ceil(steps*B/len(x)))])[:steps*B].reshape(steps,B)
    gen=t.Generator().manual_seed(seed+73133)
    def make(a,b):return (t.randn(a,b,generator=gen)/math.sqrt(a)).requires_grad_()
    stem=make(d,h);head=make(h,C)
    W=[make(h,h) for _ in range(L*2)]
    weights=[stem,*W,head];P=sum(w.numel() for w in weights)
    def model(X):
        s=layer_norm(X@stem,(h,))
        for a,b in zip(W[::2],W[1::2]):
            f=(s@a).relu()@b
            s=layer_norm(f+s if res else f,(h,))
        return s@head
    optimizer=t.optim.SGD(weights,lr,momentum=.9,foreach=False) if opt=='momentum' else t.optim.AdamW(weights,lr,weight_decay=.01,foreach=False)
    rows=[];trace=[];saved={}
    @t.no_grad()
    def evaluate(k):
        row=[k]
        for var,X,Y in [('val',v,z),('test',u,q)]:
            logits=t.cat([model(batch) for batch in X.split(512)])
            bits=cross_entropy(logits,Y,reduction='none')/math.log(2)
            pred=logits.argmax(1)
            row.extend([float(bits.mean()),float((pred!=Y).float().mean())])
            if k==steps:
                saved[var+'_bits']=bits.numpy()
                saved[var+'_pred']=pred.byte().numpy()
        rows.append(row)
    evaluate(0)
    for k,I in enumerate(t.from_numpy(ix),1):
        optimizer.zero_grad(set_to_none=True)
        loss=cross_entropy(model(x[I]),y[I]);loss.backward()
        trace.append((float(loss.detach()),float(stem.grad.norm()),float(head.grad.norm())))
        optimizer.step()
        if k&(k-1)==0 or k in (48,96,192,384):evaluate(k)
    mm=B*(4*d*h+6*(2*L*h*h+C*h))
    update=(4 if opt=='momentum' else 12)*P
    add=2*res*B*L*h
    normalization=20*(L+1)*B*h
    ref=mm+add+update+normalization+B*(L*h+5*C)
    meta=dict(n=n,subset_hash=hashlib.sha256(ids.tobytes()).hexdigest(),job=name,seed=seed,ds=ds,h=h,L=L,opt=opt,level=level,res=res,lr=lr,P=P,d=d,B=B,steps=steps,mm=mm,add=add,update=update,norm_proxy=normalization,ref=ref,code=code,torch=str(t.__version__),idx_hash=hashlib.sha256(ix.tobytes()).hexdigest())
    with tempfile.NamedTemporaryFile(dir=out,delete=False) as f:
        np.savez(f,meta=json.dumps(meta),rows=np.array(rows),trace=np.array(trace),stem=stem.detach().numpy(),head=head.detach().numpy(),W=t.stack(W).detach().numpy(),**saved)
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,fp)
    return name
if __name__=='__main__':
    t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True)
    print(code,len(list(grid())),flush=True)
    with mp.get_context('fork').Pool(23) as p:
        for i,k in enumerate(p.imap_unordered(run,grid())):
            if i%24==0:print(i,k,flush=True)
