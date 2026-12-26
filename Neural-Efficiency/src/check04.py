"""Evaluate existing E04 snapshots in ATG native eval precision. No gradient updates."""
import sys,os,json,time
from pathlib import Path
from experiment import sha,raw,hashes,t,np,math
from frozen_zoo import build_model
d=Path("e04")
audit=d/'precision.json'
a=json.loads(audit.read_text()) if audit.exists() else {}
jobs=[f for f in sorted(d.glob('*.pt')) if f.stem not in a]
if not jobs:sys.exit(0)
t.cuda.set_per_process_memory_fraction(.08)
t.set_num_threads(1)
f=raw/'cifar10_v.npz'
assert sha(f)==hashes['cifar']
with np.load(f) as archive:
    x=t.as_tensor(archive['x_te'],device='cuda')
    y=t.as_tensor(archive['y_te'],device='cuda',dtype=t.long)
for fp in jobs:
    b=t.load(fp,map_location='cpu',weights_only=True)
    model=build_model(b['meta']['mid'],'V').to('cuda').eval()
    out={}
    with t.no_grad():
        for k,state in b['states'].items():
            model.load_state_dict(state)
            with t.autocast(device_type='cuda',dtype=t.bfloat16):
                logits=t.cat([model(xb) for xb in x.split(256)]).float()
            err=float((logits.argmax(1)!=y).float().mean())
            bits=float((t.nn.functional.cross_entropy(logits,y,reduction='none')/math.log(2)).mean())
            out[k]=dict(error=err,bits=bits)
    a[fp.stem]=dict(sha256=sha(fp),scores=out)
    tmp=audit.with_suffix('.part')
    tmp.write_text(json.dumps(a,indent=2));tmp.replace(audit)
    print(fp.stem,out[0],out[16875],flush=True)
