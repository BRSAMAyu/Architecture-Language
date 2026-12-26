from pathlib import Path
import duckdb,pandas as pd,sqlite3,hashlib,json
p=Path('data/raw/w6');d=duckdb.connect('study.duckdb')
def read(h):
 f=p/'blobs'/h[:2]/h
 return json.loads(f.read_bytes())
d.execute('create schema if not exists wave6')
seen={}
for i,f in enumerate(sorted(p.glob('*.sqlite'))):
 s=sqlite3.connect('file:'+str(f)+'?mode=ro',uri=True)
 assert s.execute('pragma integrity_check').fetchall()==[('ok',)]
 for h,n in s.execute('select sha256,nbytes from blob'):
  if h in seen:assert n==seen[h];continue
  b=(p/'blobs'/h[:2]/h).read_bytes();assert len(b)==n and hashlib.sha256(b).hexdigest()==h;seen[h]=n
 for key, in s.execute("select name from sqlite_master where type='table'"):
  df=pd.read_sql_query('select * from "'+key+'"',s)
  if key=='run':df['spec']=df.manifest.map(lambda k:json.dumps(read(k)))
  if key=='evaluation':df['score']=df.metrics.map(lambda k:json.dumps(read(k)))
  df['shard']=f.stem
  d.register('batch',df)
  name='wave6."'+key+'"'
  d.execute(('insert into '+name+' by name' if i else 'create or replace table '+name+' as')+' select * from batch')
  d.unregister('batch')
 s.close()
print('blobs',len(seen))
df=pd.DataFrame(json.load(open(p/'w6_cpu_universal_results.json'))['rows'])
d.register('batch',df);d.execute('create or replace table wave6.cpu as select * from batch');d.unregister('batch')
d.execute("""create or replace view wave6.sealed as select r.shard,r.run_id,s.job,r.spec,e.step,e.split,e.target_world,e.evaluator,e.score, sn.actual_f from wave6.run r join wave6.slot s using(shard,run_id) join wave6.evaluation e using(shard,run_id) left join wave6.snapshot sn using(shard,run_id,step) where r.status='sealed'""")
print(d.sql('select count(*),count(distinct run_id),count(distinct job),count(actual_f) from wave6.sealed').fetchall())
for name,q in [('historical_coverage','select track,count(*) as n,min(year) as earliest,max(year) as latest,countif(c_train_flops>0) as positive_f,count(distinct benchmark) as tasks,countif(metric_name=\'milestone_indicator\') as flags from atg.unified_1950_2026_obs group by all order by n desc'),('pdf_pending',"select * from atg.pdf_corpus_catalog where extraction_status='catalog_only' order by pub_year desc"),('wave6_status','select shard,status,count(*) as n from wave6.run group by all order by 1,2')]:
 d.execute('create or replace table analysis.'+name+' as '+q)
 d.table('analysis.'+name).df().to_csv('results/'+name+'.csv',index=False)
d.close()
