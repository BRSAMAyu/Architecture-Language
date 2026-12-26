import sqlite3,tarfile,sys,io,hashlib,json,datetime
from pathlib import Path
import tempfile
root=Path('run_wave6');blobs={};meta={}
def add(name,raw):
 x=tarfile.TarInfo(str(name));x.size=len(raw);tar.addfile(x,io.BytesIO(raw))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=1) as tar:
 for f in sorted(root.glob('archive_w6*.sqlite')):
  db=sqlite3.connect('file:'+str(f)+'?mode=ro',uri=True)
  with tempfile.TemporaryDirectory() as d:
   f2=Path(d)/f.name;s=sqlite3.connect(str(f2))
   db.backup(s);db.close()
   s.execute('pragma journal_mode=delete');assert s.execute('pragma integrity_check').fetchone()==('ok',)
   meta[f.name]=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=s.execute('select status,count(*) from run group by status').fetchall())
   for h,p,n in s.execute('select sha256,path,nbytes from blob'):
    assert p==h[:2]+'/'+h and len(h)==64
    blobs[h]=(p,n)
   s.close();add(f.name,f2.read_bytes())
 for h,(p,n) in sorted(blobs.items()):
  b=(root/'blobs'/p).read_bytes();assert len(b)==n and hashlib.sha256(b).hexdigest()==h
  add('blobs/'+p,b)
 for f in sorted(Path('run_wave6_cpu').glob('*.json')):add(f.name,f.read_bytes())
 add('manifest.json',json.dumps(meta,indent=1).encode())
