import hashlib,re,numpy as np,json
from pathlib import Path
from experiment import raw,sha,hashes
f=raw/'wt103_bytes.npz'
md=json.loads((raw/'real_datasets_manifest.json').read_text())
assert sha(f)==md['wt103_bytes_sha256']
data=[];seen=set();stats=[]
with np.load(f) as z:
    for i,(key,n) in enumerate(zip(['train','val','test'],[49152,1024,2048])):
        a=np.frombuffer(re.sub(b'[^a-z]+',b' ',z[key].tobytes().lower()),np.uint8)
        v=np.where(a==32,0,a-96).astype(np.uint8)
        p=np.random.default_rng(371+i).choice(len(v)//9,n,replace=False)
        rows=v[p[:,None]*9+np.arange(9)]
        r=[b.tobytes() for b in rows]
        stats.append(dict(split=key,n=n,unique=len(set(r)),in_train=sum(k in seen for k in r)))
        if i==0:seen=set(r)
        data.extend([np.eye(27,dtype=np.float32)[rows[:,:8]],rows[:,8].astype(np.int64)])
out=Path('data/letters_wt.npz')
np.savez_compressed(out,*data)
Path('data/wtinfo.json').write_text(json.dumps(dict(source=sha(f),sha=sha(out),stats=stats),indent=2))
