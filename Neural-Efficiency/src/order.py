"""Frozen E15. Matched operator replacements; train from scratch."""
import os,hashlib,math,multiprocessing as mp,json,tempfile,shutil
from itertools import product
from pathlib import Path
import numpy as np,torch as t
from torch import nn
from torch.nn.functional import cross_entropy,layer_norm
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
code=sha(__file__);root=Path("e15")
kinds=['linear','conv','rnn','lstm','att1','att4']
class Model(nn.Module):
    def __init__(self,d,h,c,kind):
        super().__init__()
        self.h=h;self.kind=kind
        self.input=nn.Linear(d,h,bias=False)
        self.pos=nn.Parameter(t.randn(8,h)*.02)
        self.ff=nn.Sequential(nn.Linear(h,2*h,bias=False),nn.ReLU(),nn.Linear(2*h,h,bias=False))
        self.head=nn.Linear(8*h,c,bias=False)
        if kind=='linear':self.mix=nn.Linear(8,8,bias=False)
        if kind=='conv':self.mix=nn.Conv1d(h,h,3,padding=1,bias=False)
        if kind in ('rnn','lstm'):self.mix=(nn.RNN if kind=='rnn' else nn.LSTM)(h,h,batch_first=True,bias=False)
        if kind.startswith('att'):
            self.a=int(kind[-1]);self.mix=nn.Linear(h,3*h,bias=False);self.proj=nn.Linear(h,h,bias=False)
    def forward(self,x):
        h=self.h
        x=layer_norm(self.input(x)+self.pos,(h,))
        original=x
        x=x.index_select(1,self.order)
        if self.kind in ('linear','conv'):u=self.mix(x.transpose(1,2)).transpose(1,2)
        elif self.kind in ('rnn','lstm'):u=self.mix(x)[0]
        else:
            q,k,v=self.mix(x).reshape(-1,8,3,self.a,h//self.a).permute(2,0,3,1,4).unbind()
            a=t.softmax((q@k.transpose(-2,-1))*(self.a/h)**.5,dim=-1)
            u=self.proj((a@v).transpose(1,2).reshape(-1,8,h))
        x=layer_norm(original+u.index_select(1,self.back),(h,))
        return self.head(layer_norm(x+self.ff(x),(h,)).flatten(1))
def run(j):
    ds,seed,n,h,level,kind,change=j
    name='_'.join(map(str,j))
    fp=root/(name+'.npz')
    if fp.exists():return
    if shutil.disk_usage(root).free<3*2**30:raise OSError('reserve')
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
    m=Model(d,h,C,kind)
    m.order=t.tensor(list(range(7,-1,-1)) if change=='reverse' else np.random.default_rng(18101+seed).permutation(8).tolist())
    m.back=m.order.argsort()
    digest=lambda vals:hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in vals)).hexdigest()
    init=digest(m.parameters());shared=digest(p for k,p in m.named_parameters() if not k.startswith(('mix','proj')))
    P=sum(p.numel() for p in m.parameters())
    opt=t.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,foreach=False)
    mix={'linear':64*h,'conv':24*h*h,'rnn':16*h*h,'lstm':64*h*h}.get(kind,32*h*h+128*h)
    mm=B*(4*8*d*h+6*(mix+32*h*h+8*h*C))
    update=12*P
    elem=B*(8*h*(60+6+2+{'rnn':6,'lstm':40}.get(kind,0))+5*C+12*64*getattr(m,'a',0))
    ref=mm+update+elem
    meta=dict(change=change,order=m.order.tolist(),ds=ds,seed=seed,n=n,h=h,lr=lr,kind=kind,P=P,mm=mm,elem=elem,update=update,ref=ref,job=name,code=code,torch=str(t.__version__),init=init,shared=shared,source=check,idx_hash=hashlib.sha256(ix.tobytes()).hexdigest(),subset_hash=hashlib.sha256(ids.tobytes()).hexdigest(),steps=steps,B=B)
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
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        np.savez(f,meta=json.dumps(meta),rows=np.array(rows),trace=np.array(trace),**{k:w.numpy() for k,w in m.state_dict().items()},**saved)
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,fp)
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    t.set_num_threads(1);t.set_num_interop_threads(1);t.use_deterministic_algorithms(True)
    jobs=[(*j,change) for j in product(['cifar8','text'],range(8),[3072,12288,40960],[32,64],range(2),['rnn','lstm','conv']) for change in (['perm','reverse'] if j[-1]!='conv' else ['perm'])]
    np.random.default_rng(71639).shuffle(jobs)
    print(len(jobs),code,flush=True)
    with mp.get_context('fork').Pool(25) as pool:
        for i,_ in enumerate(pool.imap_unordered(run,jobs)):
            if i%24==0:print(i,flush=True)
