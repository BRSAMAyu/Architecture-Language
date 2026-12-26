from pathlib import Path
from collections import Counter
import json,sqlite3,pandas as pd,hashlib,sys
fix=Path('data/r14_fix');src=fix/'original';dst=fix/'recovered'
D=Path('../Antigravity-Research/experiments/server_8h_v02')
archive=D/'archives'
export=archive/'primary_180_sample_outputs'
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def loc(h):
 for root in (fix/'blobs',export/'blobs'):
  p=root/h[:2]/h
  if p.is_file():return p
 return None
def data(h):
 p=loc(h);assert p and digest(p)==h,h
 return json.loads(p.read_bytes())
hashes=set()
def freeze(k,v):return tuple((int(s),int(c),round(float(e),6),round(float(n),5)) for s,c,e,n in sorted(v,key=lambda r:r[0]))
audit=[];jobs=[]
for name,q in json.load(open(D/'results/unified_isoflop_report.json'))['loaded_sources'].items():
 path=D/q['path'];dr=path.parent;need=set();s=pd.read_csv(path)
 dbrows=[];cnt=0;tst=0
 for p in sorted(dr.glob('*.sqlite')):
  if (dst/p.name).exists() and name=='primary180':p=dst/p.name
  db=sqlite3.connect('file:'+str(p)+'?immutable=1',uri=True)
  assert db.execute('pragma quick_check').fetchall()==[('ok',)]
  m=dict(db.execute("select run_id,manifest from run where status='sealed'"))
  cnt+=len(m);need.update(m.values())
  for rid,step,cost,me,so in db.execute("""select e.run_id,e.step,s.actual_f,e.metrics,e.sample_outputs from evaluation e join run r using(run_id) join snapshot s on s.run_id=e.run_id and s.step=e.step where r.status='sealed' and e.split='test' and e.target_world='self'"""):
   dbrows.append((rid,step,cost,me,m[rid]));need.add(me)
   if name=='primary180' and so:hashes.add(so)
  db.close()
 missing=sorted([h for h in need if loc(h) is None])
 if 'prepare' in sys.argv:
  (fix/(name+'.txt')).write_text(''.join(h[:2]+'/'+h+'\n' for h in missing));print(name,len(missing));continue
 assert not missing
 tr={}
 for rid,step,cost,me,mh in dbrows:
  met=data(me)
  tr.setdefault(mh,[]).append((step,cost,met.get('error_rate',float('nan')),met.get('nll_bits',float('nan'))))
 key=lambda row:tuple((a,b,str(e),str(n)) for a,b,e,n in freeze(None,row))
 # Match complete numerical traces without trusting a possibly changed display name.
 traces={};tasks=s.groupby('job').task.first().to_dict()
 for job,g in s.groupby('job'):
  sig=key(g[['step','actual_f','error_rate','nll_bits']].values)
  traces.setdefault(sig,[]).append(job)
 for mh,v in tr.items():
  m=data(mh);k=key(v);candidates=traces.get(k,[])
  if candidates:
   job=next((j for j in candidates if tasks[j]==m.get('task')),candidates[0])
   candidates.remove(job)
  else:job=''
  jobs.append(dict(job=job,wave=name,manifest=mh,task=m.get('task'),seed=m.get('seed'),model=m.get('model_id'),n=len(v),lr=m.get('lr'),scale=m.get('scale')))
 audit.append(dict(wave=name,jobs=len(tr),sealed=cnt,checks=len(dbrows),exported=len(s),unmatched=sum(map(len,traces.values()))))
if 'prepare' not in sys.argv:
 z=pd.DataFrame(audit);z.to_csv('results/r14_repaired.csv',index=False);print(z.to_string(index=False))
 pd.DataFrame(jobs).to_csv('results/r14_identification.csv',index=False)
 assert all(digest(loc(h))==h for h in hashes)
 print('primary sample sha verified',len(hashes))
