import hashlib,pandas as pd,numpy as np,json
from pathlib import Path
x=pd.read_csv('../Shared-Data/manifests/antigravity/manifest.csv')
def sha(p):
 if not p.is_file():return 'missing'
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
x['now']=[sha(Path('..')/f) for f in x.file_path];x['matches']=x.now==x.sha256
print('manifest',len(x),x.matches.sum(),x.size_bytes.sum(),(x.now=='missing').sum())
print(x[~x.matches].file_path.tolist()[:5])
x[['file_path','size_bytes','sha256','now','matches']].to_csv('results/r14_manifest.csv',index=False)
a=pd.read_json('data/resources22.jsonl',lines=True);a['e22']=a.counts.str['e22'];a['e23']=a.counts.str['e23'];a['gpu0']=a.gpu.str[0].str[0];a['gpu1']=a.gpu.str[1].str[0];a['time']=pd.to_datetime(a.ts,unit='s',utc=True).dt.tz_convert('Asia/Shanghai')
a.drop(columns=['gpu','counts']).to_csv('results/resources22.csv',index=False)
print(a.groupby(a.e23<2195)[['cpu','gpu0','gpu1']].mean())
import sqlite3,collections
D=Path('../Antigravity-Research/experiments/server_8h_v02')
summ=[]
for name,q in json.load(open(D/'results/unified_isoflop_report.json'))['loaded_sources'].items():
 path=D/q['path'];dr=path.parent
 state=json.load(open(dr/'queue_state.json'))
 s=pd.read_csv(path)
 ctr=collections.Counter();tests=0;errors=0;single=0;bags=[]
 for p in sorted(dr.glob('*.sqlite')):
  f=p.with_suffix('.sqlite-wal');assert not f.exists() or f.stat().st_size==0
  db=sqlite3.connect('file:'+str(p)+'?immutable=1',uri=True)
  ok=db.execute('pragma quick_check').fetchall()==[('ok',)]
  errors+=int(not ok)
  ctr.update(dict(db.execute('select status,count(*) from run group by status')))
  vals=db.execute("""select e.run_id,e.step,s.actual_f from evaluation e join run r using(run_id) join snapshot s on s.run_id=e.run_id and s.step=e.step where r.status='sealed' and e.split='test' and e.target_world='self'""").fetchall()
  tests+=len(vals);bags.extend([(v[1],v[2]) for v in vals])
  db.close()
 stream=collections.Counter(bags);export=collections.Counter(zip(s.step,s.actual_f))
 summ.append(dict(wave=name,jobs=s.job.nunique(),sealed=ctr['sealed'],statuses=str(ctr),unmatched_queued_jobs=len(set(state['completed'])^set(s.job)),checks=tests,exported=len(s),missing=sum((export-stream).values()),more=sum((stream-export).values()),corrupt=errors))
z=pd.DataFrame(summ);z.to_csv('results/r14_database.csv',index=False);print(z.to_string(index=False))
