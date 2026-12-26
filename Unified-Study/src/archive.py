import duckdb,pandas as pd,sqlite3,hashlib
from pathlib import Path
db=duckdb.connect('study.duckdb');db.execute("set threads=4;set memory_limit='4GB';create schema if not exists archive")
x=db.execute("select path,sha256 from registry.files where suffix='.sqlite' order by path").df()
out=[];seen=set()
for f,h in x.itertuples(index=False):
 p=Path('..')/f
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 w=Path(str(p)+'-wal');wal=hashlib.sha256(w.read_bytes()).hexdigest() if w.exists() and w.stat().st_size else ''
 base=h;h=hashlib.sha256((h+wal).encode()).hexdigest() if wal else h
 s=sqlite3.connect("file:"+str(p)+("?mode=ro" if wal else "?mode=ro&immutable=1"),uri=True)
 assert s.execute('pragma integrity_check').fetchall()==[('ok',)]
 tables=[k[0] for k in s.execute("select name from sqlite_master where type='table'")]
 for t in tables:
  key='archive' if 'blob' in tables else 'transfer' if 'bibliography' in tables else 'atg'
  n=s.execute('select count(*) from "'+t+'"').fetchall()[0][0]
  if key=='archive':
   z=pd.read_sql_query('select * from "'+t+'"',s)
   z['source_sha']=h
   db.register('frame',z)
   if t not in seen:
    cols=[f'"{name}" '+('BIGINT' if typ.upper()=='INTEGER' else 'DOUBLE' if typ.upper()=='REAL' else 'VARCHAR') for _,name,typ,*_ in s.execute('pragma table_info("'+t+'")')]
    db.execute('create or replace table archive."'+t+'" ('+','.join(cols)+',source_sha varchar)');seen.add(t)
   db.execute('insert into archive."'+t+'" by name select * from frame')
   db.unregister('frame')
  else:assert n==db.execute(f'select count(*) from {key}."{t}"').fetchall()[0][0]
  out.append(dict(path=f,base_sha=base,wal_sha=wal,sha256=h,relation=key+'.'+t,n=n))
 s.close()
df=pd.DataFrame(out);df.to_csv('results/sqlite_coverage.csv',index=False)
db.register('frame',df);db.execute('create or replace table registry.sqlite_coverage as select * from frame');db.unregister('frame')
for k in seen:
 assert db.execute('select count(*) from archive."'+k+'"').fetchall()[0][0]==df.loc[df.relation=='archive.'+k,'n'].sum()
db.execute("""create or replace table registry.blobs as select b.kind,b.sha256,max(b.nbytes) as bytes,count(*) as mentions,max(f.canonical) as local_path from archive.blob b left join (select distinct sha256,canonical from registry.files) f using(sha256) group by 1,2""")
print(db.execute("select kind,count(*) as n,count(local_path) local_files,round(sum(bytes) filter(local_path is null)/1e9,3) as missingGB from registry.blobs group by all").fetchall())
db.execute("copy (select * from registry.blobs where local_path is null order by kind,sha256) to 'results/missing_blobs.csv.gz' (format csv,header,compression gzip)")
db.execute("create or replace view registry.pdf_candidates as select p.sha256,p.path,p.page,c.title,c.extraction_status,p.has_compute,p.has_table,p.content from frontier.pages p left join atg.pdf_corpus_catalog c using(sha256) where p.has_table or p.has_compute")
print(db.execute("select count(distinct sha256),count(*) from registry.pdf_candidates where extraction_status='catalog_only'").fetchall())
print(db.execute("select count(distinct run_id),count(*) from archive.run where status='sealed'").fetchall())
db.close()
