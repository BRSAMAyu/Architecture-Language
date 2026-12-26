"""Operate only on a temporary local copy, including the original write-ahead logs."""
import sqlite3,json,shutil,tempfile,hashlib,collections
from pathlib import Path
import pandas as pd
fix=Path('data/r14_fix');src=fix/'original';dst=fix/'recovered'
archive=Path('../Antigravity-Research/experiments/server_8h_v02/archives')
raw=archive/'primary_180_metadata'
export=archive/'primary_180_sample_outputs'
for line in (src/'remote.sha').read_text().splitlines():
 h,k=line.split();assert hashlib.sha256((src/k).read_bytes()).hexdigest()==h
with tempfile.TemporaryDirectory() as tmp:
 for f in src.glob('*.sqlite*'):shutil.copyfile(f,Path(tmp)/f.name)
 for p in sorted(Path(tmp).glob('*.sqlite')):
  db=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
  out=sqlite3.connect(':memory:');db.backup(out)
  assert out.execute("pragma integrity_check").fetchall()==[('ok',)]
  # Force a standalone database rather than a live WAL-mode copy.
  assert out.execute('pragma journal_mode=memory').fetchone()
  df=dst/p.name
  with tempfile.NamedTemporaryFile(dir=dst,delete=False) as f:name=f.name
  x=sqlite3.connect(name);out.backup(x);x.execute('pragma journal_mode=delete');x.close()
  Path(name).replace(df)
  old=sqlite3.connect('file:'+str(raw/p.name)+'?immutable=1',uri=True)
  sealed=lambda a:dict(a.execute("select run_id,manifest from run where status='sealed'"))
  print(p.name,len(sealed(old)),len(sealed(out)),set(sealed(out).items())-set(sealed(old).items()))
  db.close()
ct=collections.Counter();runs=set();refs={};samps=[]
for p in raw.glob('*.sqlite'):
 if (dst/p.name).exists():p=dst/p.name
 db=sqlite3.connect('file:'+str(p)+'?immutable=1',uri=True)
 for run,manifest in db.execute("select run_id,manifest from run where status='sealed'"):
  runs.add(run);refs[manifest]='manifest'
 for rid,step,cost,me,so,ev in db.execute("""select e.run_id,e.step,s.actual_f,e.metrics,e.sample_outputs,e.evaluator from evaluation e join run r using(run_id) join snapshot s on s.run_id=e.run_id and s.step=e.step where r.status='sealed' and e.split='test' and e.target_world='self'"""):
  ct[step,cost]+=1;refs[me]='metric'
  if so:samps.append(so)
 db.close()
s=pd.read_csv(raw/'live_curves.csv')
assert len(runs)==432 and ct==collections.Counter(zip(s.step,s.actual_f))
print('runs, evaluations, samples',len(runs),sum(ct.values()),len(set(samps)))
missing=[h[:2]+'/'+h for h in sorted(set(samps)) if not (export/'blobs'/h[:2]/h).is_file()]
print('missing sample files',len(missing))
(fix/'missing_samples.txt').write_text(''.join(f+'\n' for f in missing))
(fix/'small.txt').write_text(''.join(h[:2]+'/'+h+'\n' for h in sorted(refs) if not (export/'blobs'/h[:2]/h).is_file()))
(fix/'samples.txt').write_text(''.join(h[:2]+'/'+h+'\n' for h in sorted(set(samps))))
