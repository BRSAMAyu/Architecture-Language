from pathlib import Path
s=Path('src/cifar.py').read_text()
s=s[:s.index('        for j,(opt,policy)')]+'''        begin=time.monotonic()
        design=json.loads(Path('data/bridge_design.json').read_text())
        for i,seed in enumerate([1709,2713,3911]):
            for j in [1,5,6,0,2,7,3,4]:
                if shutil.disk_usage(root).free<3*2**30 or t.cuda.mem_get_info()[0]<6*2**30 or Path('drain_e07').exists() or time.monotonic()-begin>5100:sys.exit(0)
                mask=(i+j+dev)%2
                task(mask,seed,'sgd','cos',design[j*2+mask])
                stream.synchronize();t.cuda.empty_cache()
'''
for x,y in [
    ("from frozen_zoo import build_model","from bridge_net import Net\nimport json"),
    ("root=Path('e04')","root=Path('e07')"),
    ('def task(mid,seed,opt,policy):','def task(mid,seed,opt,policy,geometry):'),
    ("name=f'{mid}_{seed}_{opt}_{policy}'",'''name=f"{geometry['job']}_{seed}"'''),
    ("model=build_model(mid,'V')","model=Net(geometry['depths'],mid)"),
    ('meta=dict(name=name','assert m==geometry["mac"] and sum(p.numel() for p in pars)==geometry["params"] and mid==geometry["skip"]\n    meta=dict(geometry=geometry,geometry_code=sha(Path("src/bridge_net.py")),name=name'),
    ('keep=[0,32,256,1024,2048,4096,8192,12288,N]', 'keep=[0,32,256,512,1024,1536,2048,3072,4096,6144,8192,10240,12288,14336,16384,N]'),
    ('states[k]={key:', 'if k in [2048,8192,N]:states[k]={key:'),
    ("Path('drain_e04')","Path('drain_e07')")]:
    assert s.count(x)==1,x
    s=s.replace(x,y)
Path('src/bridge.py').write_text(s)
