import pandas as pd, duckdb,os
from pathlib import Path
R=Path('results');db='cache/new.duckdb'
Path(db).unlink(missing_ok=True);c=duckdb.connect(db)
for p in sorted(R.glob('*')):
 if p.suffix=='.parquet':c.execute(f'create table "{p.stem}" as from read_parquet(?)',[str(p)])
 elif p.suffix=='.csv':
  df=pd.read_csv(p,dtype={k:str for k in ['paper','id','arxiv_id','sha256','key']},low_memory=False)
  c.execute(f'create table "{p.stem}" as select * from df')
if Path('cache/pages.parquet').exists():c.execute("create table pages as from read_parquet('cache/pages.parquet')")
else:c.execute('create table pages(sha256 varchar,page int,content varchar)')
df=pd.read_csv('inputs/claims.tsv',sep='|',dtype=str)
c.execute('create table claims as select * from df')
c.execute("""create view evidence as select c.*,l.paper,l.url,l.sha256,l.path from claims c left join library l on regexp_replace(l.paper,'(v[0-9]+|-proceedings)$','')=c.source""")
c.execute("""create view measured as select * from observations union all by name select * from additional""")
c.execute("""create view comparison as select p.*,r.kmin,r.kmax,g.paper,g.ledger,g.unit from pairs p join
 (select panel,arm,min(kappa) kmin,max(kappa) kmax from robust group by all) r using(panel,arm)
 join groups g using(panel,arm)""")
c.execute("""create view pending as select l.path,l.paper,l.label_or_first_line,l.source_status,case when count(content)>0 then countif(regexp_matches(lower(content),'flops|isoflop|training compute') and regexp_matches(lower(content),'table|figure|scaling')) end candidate_pages from library l left join pages p using(sha256) anti join evidence e using(sha256) where l.path not like '%sealed_pdfs%' group by all""")
c.execute('''create view candidate_sources as select r.store,r.namespace,r.relation,r.rows,s.path,r.cost_keys,r.loss_keys,
 case when r.namespace='supplemental' then 'check source path'
 when r.store!='study' or r.namespace in ('transfer_raw','shared') then 'check overlap'
 when r.namespace in ('aligned','archive') then 'review protocol'
 else 'inspect granularity' end as action
 from relations r left join tabular_sources s on r.store='study' and r.namespace||'.'||r.relation=s.table_name where r.possible_curve''')
c.execute('checkpoint');c.close();os.replace(db,'scaling.duckdb')
