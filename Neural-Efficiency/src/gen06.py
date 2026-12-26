from pathlib import Path
s=Path('src/experiment.py').read_text()
for old,new in [
    ("out=root/'results'","out=root/'e06'\nout.mkdir(exist_ok=True)"),
    ('yield (ds,seed,width,n,lr,perm,groups)','if groups==P:\n                    for power in (1,.5):yield (ds,seed,width,n,lr,perm,groups,power)'),
    ('lr,perm,g=j','lr,perm,g,power=j'),
    ('meta=dict(job=key(j)','meta=dict(power=power,job=key(j)'),
    ('w.add_(w.grad,alpha=-lr);','w.add_(w.grad,alpha=-lr*(P**power));'),
    ("gpu=sys.argv[1]=='gpu'","gpu=False")]:
    assert s.count(old)==1
    s=s.replace(old,new)
Path('src/accelerated.py').write_text(s)
