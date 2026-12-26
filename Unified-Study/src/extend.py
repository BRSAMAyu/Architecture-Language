from pathlib import Path
import duckdb,pandas as pd,numpy as np,hashlib,json,os
db=duckdb.connect('study.duckdb');db.execute("set threads=4;set memory_limit='5GB'")
d=pd.read_csv('data/file_index.csv.gz')
tables=pd.read_csv('results/db_tables.csv')
def rel(s):
 p=s.split('#')[0]
 if p.startswith('../'):return p[3:]
 return 'Unified-Study/'+p
paths={rel(t.source):f'{t.layer}.{t.relation}' for t in tables.itertuples()}
db.execute('create schema if not exists supplemental')
record=[]
done={}
for row in d.itertuples():
 name=row.path;f=Path('..')/name
 if name in paths:done[row.sha256]=paths[name]
for row in d.itertuples():
 name=row.path;f=Path('..')/name
 ext=name.endswith(('.csv','.csv.gz','.tsv','.parquet'))
 if not ext:continue
 tag=done.get(row.sha256);note=''
 if not tag:
  table='t_'+row.sha256[:18]
  try:
   fn=str(f).replace("'","''")
   delim='\t' if name.endswith('.tsv') else ','
   expr=f"read_parquet('{fn}')" if name.endswith('.parquet') else f"read_csv('{fn}',header=true,delim='{delim}',all_varchar=true,sample_size=-1,strict_mode=true)"
   db.execute(f"create or replace table supplemental.{table} as select * from {expr}")
   tag='supplemental.'+table;done[row.sha256]=tag
  except Exception as e:note=str(e)[:200]
 record.append(dict(path=name,sha256=row.sha256,table_name=tag,status='source' if name in paths else 'copy' if tag and not tag.startswith('supplemental') else 'raw_text' if tag else 'needs_review',note=note))
s=pd.DataFrame(record);s.to_csv('results/tabular_coverage.csv',index=False)
print(s.status.value_counts(),s[s.table_name.isna()].path.head(10).to_list())
db.register('coverage',s);db.execute('create or replace table registry.tabular_coverage as select * from coverage')
db.execute("create or replace table registry.files as select * from read_csv('data/file_index.csv.gz',sample_size=-1)")
for p in Path('results').glob('*.csv'):
 if p.name in ('db_tables.csv','tabular_coverage.csv'):continue
 db.execute(f'''create or replace table analysis."{p.stem}" as select * from read_csv('{p}',header=true,sample_size=-1)''')
for f in Path('data').glob('e*_grid.parquet'):
 db.execute(f"create or replace table experiments.{f.stem} as select * from read_parquet('{f}')")
for f in sorted(Path('../Neural-Efficiency/results').glob('e28*.csv')):
 db.execute(f"""create or replace table experiments.{f.stem} as select * from read_csv('{f}',sample_size=-1)""")
for k in [29,30,31,32,33]:
 f=Path(f'data/e{k}/checksums.json')
 if f.exists():
  v=pd.DataFrame(list(json.load(open(f)).items()),columns=['file','sha256'])
  db.register('manifest',v);db.execute(f'create or replace table receipts.e{k} as select * from manifest');db.unregister('manifest')
db.execute("checkpoint");print(db.execute('select count(*) from duckdb_tables() where not internal').fetchall());db.close()
