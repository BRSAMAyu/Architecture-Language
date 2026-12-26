from pathlib import Path
import hashlib
s=Path('src/experiment.py').read_text()
s=s[:s.index('    fp=(root')] + '''    fp=root/'data/text.npz'
    assert sha(fp)==hashes[ds]
    with np.load(fp) as f:
        cache[ds,perm]=[t.from_numpy(f['arr_'+str(i)]).long() if i%2 else t.from_numpy(f['arr_'+str(i)]).float().reshape(-1,perm,216//perm) for i in range(6)]
    return cache[ds,perm]
def jobs(gpu):
    for seed,h,n,lr,P,powr,share in product(range(12),[16,64,256],[3072,768],[.03,.1,.3],[2,4,8],[0,.5,1],[0,1]):
        yield ('text',seed,h,n,lr,P,(1 if share else P),powr)
''' + s[s.index('def key(j)'):]
h=hashlib.sha256(Path('data/text.npz').read_bytes()).hexdigest()
for old,new in [
    ('cache={}',"hashes['text']='"+h+"'\ncache={}"),
    ("out=root/'results'","out=root/'e09'\nout.mkdir(exist_ok=True)"),
    ('lr,perm,g=j','lr,perm,g,power=j'),
    ('h,10,generator','h,27,generator'),
    ('6*10','6*27'),('10*2+10*5','27*2+27*5'),
    ('meta=dict(job=key(j)','meta=dict(power=power,job=key(j)'),
    ('w.add_(w.grad,alpha=-lr);','w.add_(w.grad,alpha=-lr*(P**(-power if g==1 else power)));'),
    ("gpu=sys.argv[1]=='gpu'","gpu=False")]:
    assert s.count(old)==1,old
    s=s.replace(old,new)
Path('src/letters.py').write_text(s)
