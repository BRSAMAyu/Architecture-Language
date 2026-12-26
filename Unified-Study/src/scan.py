from pathlib import Path
import hashlib,os,json,sqlite3,pandas as pd,concurrent.futures as cf
from collections import Counter
root=Path('..')
def scan(p):
 s=p.stat();name=str(p.relative_to(root));scope=name.split('/')[0]
 if scope=='Unified-Study' and not name.startswith(('Unified-Study/data/papers','Unified-Study/data/raw','Unified-Study/data/e29','Unified-Study/data/e30','Unified-Study/data/e31','Unified-Study/data/e32','Unified-Study/data/e33')):return
 if '__pycache__' in name or p.name.startswith('.') or name.endswith(('-wal','-shm')):return
 try:
  with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  status='hashed' if p.stat().st_mtime_ns==s.st_mtime_ns else 'changed'
 except OSError:h=None;status='unreadable'
 return [scope,name,p.suffix.lower(),s.st_size,h,status]
paths=sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink())
with cf.ThreadPoolExecutor(5) as pool:
 rows=[r for r in pool.map(scan,paths) if r]
d=pd.DataFrame(rows,columns=['project','path','suffix','bytes','sha256','status'])
d['canonical']=d.groupby('sha256').path.transform('min')
d.to_csv('data/file_index.csv.gz',index=False)
s=d.groupby('project').agg(files=('path','size'),unique_hash=('sha256','nunique'),GB=('bytes',lambda x:x.sum()/1e9))
print(s.round(2),d.status.value_counts(),len(d),d.sha256.nunique())
s.to_csv('results/file_counts.csv')
