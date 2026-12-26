import hashlib,tarfile,duckdb,pandas as pd,json
from pathlib import Path
d=duckdb.connect('study.duckdb')
d.execute("set threads=4;set memory_limit='4GB'")
loc=d.execute("select sha256,kind,local_path from registry.blobs where kind in ('manifest','graph_primitives','eval_metrics','probe','event_parquet','evaluator')").fetchall()
lookup={s:k for s,k,_ in loc}
d.execute('create or replace table archive.content (sha256 varchar,kind varchar,content blob)')
buf=[];remote=None
def commit():
 if not buf:return
 z=pd.DataFrame(buf,columns=['sha256','kind','content'])
 d.register('chunk',z);d.execute('insert into archive.content by name select * from chunk');d.unregister('chunk')
 buf.clear()
def add(s,b):
 assert hashlib.sha256(b).hexdigest()==s
 buf.append((s,lookup[s],b))
 if len(buf)>=3000:commit()
for h,k,p in loc:
 if p:add(h,(Path('..')/p).read_bytes())
with tarfile.open('data/recovery.tar.gz','r|gz') as ar:
 for f in ar:
  assert f.isfile()
  b=ar.extractfile(f).read()
  if f.name=='remote.json':remote=json.loads(b)
  else:add(f.name,b)
commit()
r=pd.DataFrame(remote,columns=['sha256','remote_path','remote_bytes'])
assert r.sha256.is_unique and set(r.sha256)==set(d.execute('select sha256 from registry.blobs where local_path is null').df().sha256)
d.register('recovered',r)
d.execute('create or replace table registry.remote_snapshot as select * from recovered')
d.unregister('recovered')
d.execute("""create or replace view registry.availability as select b.*,r.remote_path,c.sha256 is not null as packed,
 case when c.sha256 is not null then 'packed' when local_path is not null then 'local' when remote_path is not null then 'remote_hash_verified' else 'missing' end as state from registry.blobs b left join registry.remote_snapshot r using(sha256) left join archive.content c using(sha256)""")
df=d.execute('select kind,state,count(*) as n,sum(bytes) as nbytes from registry.availability group by all order by 1,2').df()
df.to_csv('results/availability.csv',index=False);print(df.to_string(index=False))
print(d.execute('select state,count(*),sum(bytes) from registry.availability group by all').fetchall())
d.execute("create or replace view archive.scores as select e.*,decode(c.content) as score,r.status,r.manifest from archive.evaluation e join archive.run r using(source_sha,run_id) left join archive.content c on c.sha256=e.metrics")
print(d.execute("select count(*),count(score),count(distinct metrics) from archive.scores").fetchall())
d.execute("copy (select * from registry.availability where state='missing') to 'results/unresolved_blobs.csv.gz' (format csv,header,compression gzip)")
d.close()
