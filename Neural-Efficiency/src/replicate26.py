from pathlib import Path
import torch as t, numpy as np
from torch.nn.functional import cross_entropy
from bridge_net import Net
import json
import time,os,sys,math,tempfile,hashlib,shutil,random
from experiment import hashes,sha,raw
root=Path('/root/autodl-tmp/codex-eff02/e26');root.mkdir(exist_ok=True,parents=True)
dev=int(sys.argv[1]);N=16875;B=128
t.set_num_threads(1)
t.cuda.set_per_process_memory_fraction(.21)
t.backends.cudnn.benchmark=False
t.backends.cuda.matmul.allow_tf32=False
file=raw/'cifar10_v.npz'
assert sha(file)==hashes['cifar']
def save(obj,path):
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        t.save(obj,f);f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)
def task(mid,seed,opt,policy,geometry,aug,clip):
    name=f"{geometry['job']}_{seed}_a{aug}c{clip}"
    final=root/(name+'.pt');tmp=root/(name+'.resume')
    if final.exists():return
    random.seed(seed);np.random.seed(seed);t.manual_seed(seed)
    model=Net(geometry['depths'],mid).to('cuda',memory_format=t.channels_last)
    start_hash=hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes() for p in model.parameters())).hexdigest()
    pars=list(model.parameters())
    m=0
    def hook(module,inp,out):
        nonlocal m
        m+=out.numel()*module.weight[0].numel()
    hs=[l.register_forward_hook(hook) for l in model.modules() if isinstance(l,(t.nn.Conv2d,t.nn.Linear))]
    with t.no_grad():model.eval()(x[:1])
    for h in hs:h.remove()
    base=.001 if opt=='adamw' else .1
    groups=[dict(params=[p for p in pars if p.ndim>1],weight_decay=.01 if opt=='adamw' else .0005),dict(params=[p for p in pars if p.ndim<=1],weight_decay=0.)]
    optimizer=t.optim.AdamW(groups,lr=base,fused=True) if opt=='adamw' else t.optim.SGD(groups,lr=base,momentum=.9,foreach=True)
    ids=np.stack([np.random.permutation(45000)[:351*B].reshape(-1,B) for _ in range(49)]).reshape(-1,B)[:N]
    assert m==geometry["mac"] and sum(p.numel() for p in pars)==geometry["params"] and mid==geometry["skip"]
    meta=dict(aug=aug,clip=clip,geometry=geometry,geometry_code=sha(Path("src/bridge_net.py")),name=name,mid=mid,seed=seed,opt=opt,schedule=policy,lr=base,model_sha=sha(Path('src/frozen_zoo.py')),code=sha(Path(__file__)),data=hashes['cifar'],init=start_hash,idx_hash=hashlib.sha256(ids.tobytes()).hexdigest(),visible=dev,mac=m,params=sum(p.numel() for p in pars),torch=str(t.__version__),B=B)
    index=t.as_tensor(ids,device='cuda')
    if aug:
        g=np.random.default_rng(99076+seed)
        ops=g.integers(0,9,(N,B,2),dtype=np.int16)
        flip=g.integers(0,2,(N,B),dtype=np.int16)
        meta['aug_hash']=hashlib.sha256(ops.tobytes()+flip.tobytes()).hexdigest()
        offsets=t.as_tensor(ops,device='cuda',dtype=t.long)
        flips=t.as_tensor(flip,device='cuda',dtype=t.bool)
        offsets0=t.empty_like(offsets[0]);flips0=t.empty_like(flips[0])
        axis=t.arange(32,device='cuda')
        def get():
            r=offsets0[:,0,None]+axis[None]
            c=offsets0[:,1,None]+t.where(flips0[:,None],31-axis,axis)
            return xp[I[:,None,None],r[:,:,None],c[:,None,:]].permute(0,3,1,2)
    keep=[0,32,256,512,1024,1536,2048,3072,4096,6144,8192,10240,12288,14336,16384,N]
    k0=0;res={};trace=t.zeros(N,3,device='cuda');states={}
    if tmp.exists():
        check=t.load(tmp,map_location='cpu',weights_only=False)
        assert check['meta']==meta
        model.load_state_dict(check['weights']);optimizer.load_state_dict(check['optimizer'])
        k0=check['k'];trace.copy_(check['trace']);res=check['eval'];states=check['states']
    print('begin',name,k0,m,flush=True)
    @t.no_grad()
    def evaluate(k):
        model.eval();r={}
        for nm,A,Y in [('val',v,z),('test',u,q)]:
            scores=t.cat([model(batch) for batch in A.split(256)]).float()
            bit=cross_entropy(scores,Y,reduction='none')/math.log(2)
            pred=scores.argmax(1)
            assert t.isfinite(bit).all()
            r[nm]=dict(bits=bit.cpu(),pred=pred.byte().cpu(),error=float((pred!=Y).float().mean()),nll=float(bit.mean()))
        res[k]=r
        if k in [2048,8192,N]:states[k]={key:p.detach().cpu().clone() for key,p in model.state_dict().items()}
        model.train()
    if not k0:evaluate(0)
    model.train()
    I=t.empty(B,device='cuda',dtype=t.int64)
    def fb():
        optimizer.zero_grad(set_to_none=True)
        with t.autocast(device_type='cuda',dtype=t.bfloat16,cache_enabled=False):
            score=model(get() if aug else x.index_select(0,I).contiguous(memory_format=t.channels_last))
            loss=cross_entropy(score,y.index_select(0,I))
        loss.backward()
        norm=t.nn.utils.clip_grad_norm_(pars,1.) if clip else t.nn.utils.get_total_norm([p.grad for p in pars])
        return t.stack([loss.detach(),norm])
    graph=t.cuda.CUDAGraph()
    mark=time.monotonic()
    for k in range(k0+1,N+1):
        I.copy_(index[k-1])
        if aug:
            offsets0.copy_(offsets[k-1]);flips0.copy_(flips[k-1])
            if k==1:
                simple=[]
                for a,(r,c),flip0 in zip(ids[0,:8],ops[0,:8],flip[0,:8]):
                    w=t.nn.functional.pad(x[int(a)],(4,4,4,4))[:,r:r+32,c:c+32]
                    simple.append(w.flip(2) if flip0 else w)
                assert t.equal(get()[:8],t.stack(simple))
        if k<=k0+8:
            stats=fb()
        else:
            if k==k0+9:
                with t.cuda.graph(graph):static=fb()
            graph.replay();stats=static
        lr=base*min(k/32,1)
        if policy=='cos' and k>32:lr*=.5*(1+math.cos(math.pi*(k-32)/(N-32)))
        for g in optimizer.param_groups:g['lr']=lr
        optimizer.step()
        trace[k-1,:2].copy_(stats);trace[k-1,2]=lr
        if k%64==0:
            t.cuda.synchronize()
            if k%512==0:
                assert t.isfinite(trace[k-512:k]).all()
                print(name,k,round(float(stats[0]),4),round(time.monotonic()-mark,2),flush=True)
                mark=time.monotonic()
        if k in keep:evaluate(k)
        if k%2048==0 or k==N or k==256:
            assert int(model.bn0.num_batches_tracked)==k
            save(dict(meta=meta,weights=model.state_dict(),optimizer=optimizer.state_dict(),eval=res,trace=trace,states=states,k=k),final if k==N else tmp)
            if k==N:tmp.unlink(missing_ok=True)
            elif t.cuda.mem_get_info()[0]<7*2**30 or shutil.disk_usage(root).free<8*2**30 or Path('drain_e26').exists():sys.exit(0)
    print('done',name,flush=True)
if __name__=='__main__':
    with np.load(file) as arr:
        x,y,v,z,u,q=[t.from_numpy(arr[k]).to('cuda') for k in ('x_tr','y_tr','x_va','y_va','x_te','y_te')]
    y,z,q=[i.long() for i in (y,z,q)]
    xp=t.nn.functional.pad(x,(4,4,4,4)).permute(0,2,3,1).contiguous()
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.default_stream())
    with t.cuda.stream(stream):
        begin=time.monotonic()
        design=json.loads(Path('data/bridge_design.json').read_text())
        for j in [1,5,6,0,2,7,3,4]:
            for i,seed in enumerate([2713,3911]):
                aug,clip=1,1
                if shutil.disk_usage(root).free<8*2**30 or t.cuda.mem_get_info()[0]<8*2**30 or Path('drain_e26').exists() or time.monotonic()-begin>5400:sys.exit(0)
                mask=(i+j+dev)%2
                task(mask,seed,'sgd','cos',design[j*2+mask],aug,clip)
                stream.synchronize();__import__('gc').collect();t.cuda.empty_cache()
