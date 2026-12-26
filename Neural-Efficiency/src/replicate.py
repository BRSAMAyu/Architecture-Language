"""Verify compact no-training JSON probe archives supplied by tar stream before atomically installing locally."""
import tarfile,hashlib,json,sys,os,tempfile
from pathlib import Path
for name in sys.argv[1:]:
    assert name in ['e12','e13']
    d=Path('data')/name;d.mkdir(exist_ok=True)
    with tarfile.open('data/'+name+'.tgz','r:gz') as ar:
        for m in ar:
            if not m.isfile() or not m.name.endswith('.json'):raise ValueError(m.name)
            f=d/Path(m.name).name
            buf=ar.extractfile(m).read()
            obj=json.loads(buf)
            assert len(obj['rep' if name=='e12' else 'reps'])==(192 if name=='e12' else 24)
            if f.exists():assert f.read_bytes()==buf
            else:
                with tempfile.NamedTemporaryFile(dir=d,delete=False) as tmp:tmp.write(buf)
                os.replace(tmp.name,f)
    print(name,len(list(d.glob('*.json'))))
