from pathlib import Path
import os,torch as t,json,csv,math,multiprocessing as mp,tempfile
from torch import nn
from bridge_net import Block
from frozen_zoo import _init_module
out=Path('e13');out.mkdir(exist_ok=True)
class TestNet(nn.Module):
    def __init__(self,D,W,skip):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,16,3,1,1,bias=False),nn.BatchNorm2d(16),nn.ReLU())
        a=16;layers=[];proj=[]
        for i,(b,n) in enumerate(zip(W,D)):
            for j in range(n):
                s=2 if i>0 and j==0 else 1
                block=Block(a,b,s,skip)
                block.down=(s!=1 or a!=b)
                layers.append(block)
                if skip and block.down:proj.append((block,a,b,s))
                a=b
        self.body=nn.Sequential(*layers);self.head=nn.Linear(a,10)
        self.apply(_init_module)
        for l,a,b,s in proj:
            l.shortcut=nn.Sequential(nn.Conv2d(a,b,1,s,bias=False),nn.BatchNorm2d(b))
            l.shortcut.apply(_init_module)
    def forward(self,x):
        f=self.body(self.stem(x)).mean((2,3))
        return self.head(f),f.detach()
def run(row):
    path=out/(row['job_p']+'.json')
    if path.exists():return
    D,W=[list(map(int,row[k].split(','))) for k in ('depths','widths')]
    reps=[]
    for seed in range(12):
        rng=t.Generator().manual_seed(71003+seed)
        x=t.randn((8,3,32,32),generator=rng)
        v=t.randn((8,10),generator=rng)
        for j,name in enumerate(['p','r']):
            t.manual_seed(seed+88137)
            m=TestNet(D,W,j)
            assert sum(p.numel() for p in m.parameters())==int(row['params_'+name])
            a=x.clone().requires_grad_()
            y,h=m(a)
            (y*v).sum().backward()
            u=nn.functional.normalize(h)
            grad=nn.functional.normalize(a.grad.flatten(1))
            stats=dict(seed=seed,res=j,direction=float(a.grad.norm()/v.norm()),stem=float(m.stem[0].weight.grad.norm()),head=float(m.head.weight.grad.norm()),out_rms=float(y.detach().square().mean().sqrt()),cos=float(((u@u.T).sum()-8)/56),grad_cos2=float(((grad@grad.T).square().sum()-8)/56),layer=[float(l.branch[0].weight.grad.norm()) for l in m.body])
            reps.append(stats)
    with tempfile.NamedTemporaryFile(dir=out,delete=False,mode='w') as f:
        json.dump(dict(job=row['job_p'],reps=reps),f,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)
if __name__=='__main__':
    t.set_num_threads(1);t.set_num_interop_threads(1)
    rows=list(csv.DictReader(open('data/geometry.csv')))
    assert len(rows)==2195
    with mp.get_context('fork').Pool(22) as pool:
        for i,_ in enumerate(pool.imap_unordered(run,rows)):
            if i%24==0:print(i,flush=True)
