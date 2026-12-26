"""Read-only with respect to all training records. No gradient or update."""
import numpy as np,torch as t,os,multiprocessing as mp,hashlib,json,math,tempfile
from pathlib import Path
import operators,order,credit,negative,last
modules=dict(e14=operators,e15=order,e16=credit,e17=negative,e18=last)
root=Path('e19')
masks=np.array([[(i>>j)&1 for j in range(8)] for i in range(256)])
order_index=masks.sum(1)
W=t.from_numpy((1-2*((masks@masks.T)%2)).astype('float32')/256.)
choose=t.as_tensor(masks.astype(bool))[None,:,:,None]
cache={}
def records(im):
    if im not in cache:
        with np.load('data/cifar8.npz' if im else 'data/letters_wt.npz') as d:
            a,u=[t.from_numpy(d['arr_'+str(i)]).float() for i in (0,4)]
            if im:a,u=[v.transpose(1,2).reshape(-1,8,24) for v in (a,u)]
            cache[im]=(a,u,t.from_numpy(d['arr_5']).long())
    return cache[im]
def energy(model,x):
    f=t.cat([model(y) for y in x.split(512)]).reshape(-1,256,model.head.out_features)
    f=f-f.mean(-1,keepdim=True)
    norm=(W@f).double().square().sum((0,2)).numpy()
    return np.bincount(order_index,weights=norm,minlength=9).tolist()
@t.no_grad()
def run(fp):
    group=fp.parent.name
    dst=root/(group+'_'+fp.stem+'.json')
    if dst.is_file():return
    impl=modules[group]
    with np.load(fp) as f:
        m=json.loads(str(f['meta']));assert m['code']==impl.code
        seed=m['seed'];n=m['n'];h=m['h'];kind=m['kind'];im=m['ds']=='cifar8'
        data,u,q=records(im)
        ids=np.random.default_rng(43117+seed).permutation(len(data))[:n]
        assert hashlib.sha256(ids.tobytes()).hexdigest()==m['subset_hash']
        ix=np.random.default_rng(85003+seed).permutation(n)[:64]
        v=data[ids[ix]]
        x=t.where(choose,v[32:,None],v[:32,None]).flatten(0,1)
        t.manual_seed(73133+seed)
        model=impl.Model(data.shape[-1],h,10 if im else 27,kind)
        if group=='e15':model.order=t.tensor(m['order']);model.back=model.order.argsort()
        if group in ('e16','e18'):model.chunk=m['chunk']
        if group=='e18':
            weights=model.head.weight[:,-h:].clone()*math.sqrt(8)
            model.head=t.nn.Linear(h,weights.shape[0],bias=False)
            model.head.weight.copy_(weights)
        assert hashlib.sha256(b''.join(p.numpy().tobytes() for p in model.parameters())).hexdigest()==m['init']
        base=energy(model,x)
        model.load_state_dict({k:t.from_numpy(f[k]) for k in model.state_dict()})
        trained=energy(model,x)
        y=t.cat([model(b) for b in u.split(512)])
        gap=float((t.nn.functional.cross_entropy(y,q,reduction='none')/math.log(2)-t.from_numpy(f['test_bits'])).abs().max())
        assert gap<1e-4,(fp,gap)
    with tempfile.NamedTemporaryFile('w',dir=root,delete=False) as a:
        json.dump(dict(group=group,job=m['job'],initial=base,final=trained,diff=gap),a,allow_nan=False)
        a.flush();os.fsync(a.fileno())
    os.replace(a.name,dst)
if __name__=='__main__':
    t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True)
    root.mkdir(exist_ok=True)
    for a in (True,False):records(a)
    files=[f for k in modules for f in sorted(Path(k).glob('*.npz'))]
    assert len(files)==4608,len(files)
    with mp.get_context('fork').Pool(25) as p:
        for i,_ in enumerate(p.imap_unordered(run,files)):
            if i%120==0:print(i,flush=True)
