import json,sys,hashlib,csv,io,tarfile,gzip,concurrent.futures as cf
from pathlib import Path
wanted={r['sha256']:r for r in csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=sys.stdin.buffer)))}
roots=list(Path('.').glob('run*/blobs'))
def verify(h):
 for root in roots:
  f=root/h[:2]/h
  if f.is_file():
   with f.open('rb') as z:ok=hashlib.file_digest(z,'sha256').hexdigest()==h
   if ok:return (h,str(f),f.stat().st_size)
 return h,None,None
def add(path,data):
 v=tarfile.TarInfo(path);v.size=len(data);t.addfile(v,io.BytesIO(data))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=1) as t,cf.ThreadPoolExecutor(3) as pool:
 vals=[]
 for h,p,n in pool.map(verify,sorted(wanted,key=lambda h:(int(wanted[h]['bytes'])>200000,h))):
  row=wanted[h]
  assert not p or n==int(row['bytes'])
  vals.append((h,p,n))
  if p and row['kind'] in ['graph_primitives','eval_metrics','probe','event_parquet','manifest']:add(h,Path(p).read_bytes())
 add('remote.json',json.dumps(vals).encode())
