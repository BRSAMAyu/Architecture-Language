import hashlib,csv,glob
from pathlib import Path
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
with open('data/manifest.csv','w') as out:
 w=csv.writer(out);w.writerow(['name','url','status','sha256'])
 for s in open('urls'):
  k,u=s.split();p=Path('raw')/k;w.writerow([k,u,'saved' if p.exists() else 'failed',sha(p) if p.exists() else ''])
 f=next(Path('raw').glob('lcdb*.tar.gz'));w.writerow([f.name,'https://pypi.org/project/lcdb/0.1.0/','saved',sha(f)])
with open('data/checksums.csv','w') as out:
 w=csv.writer(out);w.writerow(['name','sha256'])
 for f in sorted(Path('data').glob('*')):
  if f.name!='checksums.csv':w.writerow([f.name,sha(f)])
