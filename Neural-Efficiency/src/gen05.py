from pathlib import Path
s=Path('src/residual.py').read_text()
for old,new in [
    ("out=Path('e02')","out=Path('e05')"),
    ('yield seed,ds,h,L,opt,level,res','for n in [384,1536]:yield seed,ds,h,L,opt,level,res,n'),
    ('level,res=j','level,res,n=j'),
    ('B=128;steps=512','ids=np.random.default_rng(43117+seed).permutation(len(x))[:n]\n    x,y=x[ids],y[ids]\n    B=128;steps=512'),
    ('meta=dict(job=name','meta=dict(n=n,subset_hash=hashlib.sha256(ids.tobytes()).hexdigest(),job=name')]:
    assert s.count(old)==1
    s=s.replace(old,new)
Path('src/subset.py').write_text(s)
