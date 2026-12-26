import os,subprocess,sys,shlex,json,time,hashlib,tarfile,tempfile
from pathlib import Path
root=Path('data/e30');root.mkdir(exist_ok=True,parents=True)
ssh=shlex.split(os.environ['E_SSH'])
def remote(q,**kw):return subprocess.run(ssh+['-oBatchMode=yes','cd /root/autodl-tmp/codex-eff02/e30 && '+q],check=True,**kw)
for k in range(70):
 lines=remote("find . -type f -name '*.npz' -print0 | sort -z | xargs -0 -r sha256sum",capture_output=True,text=True).stdout.splitlines()
 h={Path(i.split()[1]).name:i.split()[0] for i in lines}
 missing=[i for i in h if not (root/i).exists()]
 if (len(missing)>350 or len(h)==2688) and len(missing):
  with tempfile.TemporaryFile() as f:
   remote("tar cf - -T -",input=('\n'.join(missing)+'\n').encode(),stdout=f);f.seek(0)
   with tarfile.open(fileobj=f,mode='r:') as tar:
    for r in tar:
     assert r.isfile() and r.name in h
     b=tar.extractfile(r).read();assert hashlib.sha256(b).hexdigest()==h[r.name]
     with tempfile.NamedTemporaryFile(dir=root,delete=False) as tmp:tmp.write(b)
     os.replace(tmp.name,root/r.name)
  print(len(h),len(missing),flush=True)
 if len(h)==2688:
  assert all(hashlib.sha256((root/f).read_bytes()).hexdigest()==s for f,s in h.items())
  (root/'checksums.json').write_text(json.dumps(h,indent=1));break
 time.sleep(22)
else:raise RuntimeError('incomplete')
