"""Snapshot complete, immutable E22,E28 files. Inherit an already authenticated connection."""
import os,shlex,tempfile,json,sys,subprocess,hashlib,tarfile
from pathlib import Path
opts=shlex.split(os.environ['E_SSH'])
def remote(cmd,**k):return subprocess.run(opts+[cmd],check=True,**k)
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
src='/root/autodl-tmp/codex-eff02'
for label in sys.argv[1:]:
    assert label in ['e22','e28']
    folder=Path('data')/label;folder.mkdir(exist_ok=True)
    ext='pt' if label=='e22' else 'json'
    out=remote("cd "+src+'/'+label+" && find . -maxdepth 1 -type f -name '*."+ext+"' -print0 |sort -z|xargs -0 -r sha256sum",capture_output=True,text=True).stdout
    hashes={Path(k).name:h for h,k in (s.split() for s in out.splitlines())}
    missing=[k for k in hashes if not (folder/k).exists()]
    if missing:
        with tempfile.TemporaryFile() as f:
            remote("cd "+src+'/'+label+" && tar cf - -T -",input=('\n'.join(missing)+'\n').encode(),stdout=f)
            f.seek(0)
            with tarfile.open(fileobj=f,mode='r:') as tf:
                for rec in tf:
                    assert rec.isfile() and rec.name in hashes
                    dst=folder/rec.name
                    blob=tf.extractfile(rec).read()
                    assert hashlib.sha256(blob).hexdigest()==hashes[rec.name]
                    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as tmp:tmp.write(blob)
                    os.replace(tmp.name,dst)
    assert all(checksum(folder/k)==v for k,v in hashes.items())
    (folder/'checksums.json').write_text(json.dumps(hashes,indent=1))
    print(label,len(hashes),len(missing),flush=True)
with Path('data/resources26.jsonl').open('wb') as stream:remote("cat "+src+"/resources26.jsonl",stdout=stream)
