from pathlib import Path
import numpy as np,torch as t
import sys,os,tempfile,math,shutil
from bridge_net import Net
from experiment import sha,raw,hashes
root=Path('e21');root.mkdir(exist_ok=True)
slot=int(sys.argv[1])
t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.13)
t.backends.cuda.matmul.allow_tf32=False
file=raw/'cifar10_v.npz'
assert sha(file)==hashes['cifar']
with np.load(file) as a:
    x=t.as_tensor(a['x_te'],device='cuda');q=t.as_tensor(a['y_te'],device='cuda').long()
pad=t.nn.functional.pad(x,(1,1,1,1),'reflect')
@t.no_grad()
def analyze(f):
    dst=root/(f.stem+'.npz')
    if dst.exists():return
    if shutil.disk_usage(root).free<3*2**30 or t.cuda.mem_get_info()[0]<4*2**30:raise SystemExit(2)
    b=t.load(f,map_location='cpu',weights_only=True);m=b['meta'];h=m['geometry']
    assert m['data']==hashes['cifar']
    net=Net(h['depths'],h['skip']).to('cuda',memory_format=t.channels_last).eval()
    res={}
    for k in (2048,8192,16875):
        net.load_state_dict(b['states'][k])
        for j,(r,c) in enumerate([(1,1),(0,1),(2,1),(1,0),(1,2)]):
            z=x if j==0 else pad[:,:,r:r+32,c:c+32].contiguous()
            y=t.cat([net(part) for part in z.split(256)]).float()
            bits=t.nn.functional.cross_entropy(y,q,reduction='none')/math.log(2)
            pred=y.argmax(1)
            if j==0:
                assert int((pred.byte().cpu()!=b['eval'][k]['test']['pred']).sum())<=2
                assert abs(float(bits.mean())-b['eval'][k]['test']['nll'])<1e-4
            res[f'b{k}_{j}']=bits.cpu().numpy()
            res[f'p{k}_{j}']=pred.byte().cpu().numpy()
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as tmp:
        np.savez_compressed(tmp,job=h['job'],seed=m['seed'],target=q.byte().cpu().numpy(),parent=sha(f),**res)
    os.replace(tmp.name,dst);print(f.name,flush=True)
files=sorted(Path('e07').glob('*.pt'))
assert len(files)==48
for f in files[slot::2]:analyze(f)
