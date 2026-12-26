from pathlib import Path
import duckdb,pandas as pd,numpy as np,json,hashlib,zipfile
d=duckdb.connect('study.duckdb')
def query(s):return d.execute(s).fetchall()
def scalar(s):return query(s)[0][0]
for f in ['e35_scores','e35_probes','e35_predictions','targets','e34_predictions','e34_probes','e34_scores','confirmation','seed_audit','position_test','availability','sqlite_coverage','three_gates','e32_transfer','e32_forecasts','head_blocks']:
 d.execute(f"""create or replace table analysis."{f}" as select * from read_csv('results/{f}.csv',sample_size=-1)""")
for f in ['signal29','signal30','signal32','confirmed']:
 d.execute(f"create or replace table experiments.{f} as select * from read_parquet('data/{f}.parquet')")
m=json.load(open('results/coefficients.json'));q=pd.DataFrame([m]);d.register('batch',q);d.execute("create or replace table analysis.e29_coefficients as select * from batch");d.unregister('batch')
s=[]
for tbl, in query("select table_name from duckdb_tables() where schema_name='receipts' order by 1"):
 p='Unified-Study' if int(tbl[1:])>28 else 'Neural-Efficiency'
 n,ok=query(f"""select count(*),countif(f.sha256=r.sha256) from receipts.{tbl} r left join registry.files f on f.path='{p}/data/{tbl}/'||r.file""")[0]
 s.append(dict(name=tbl,records=n,verified=ok))
s=pd.DataFrame(s);print('receipt counts',s.sum(numeric_only=True),s[s.records!=s.verified])
s.to_csv('results/receipts.csv',index=False);d.register('counts_df',s);d.execute("create or replace table registry.receipts as select * from counts_df");d.unregister('counts_df')
assert (s.records==s.verified).all()
for table,n in {'analysis.e29_runs':2688,'analysis.e30_runs':1344,'analysis.e32_runs':2912,'public.nb_endpoints':5083488,'public.nds100':187985,'public.atg_observations':29169,'frontier.evaluation':8028,'analysis.gpqa_panel':44,'wave6.cpu':628,'wave6.sealed':8038,'registry.files':107112,'atg.unified_1950_2026_obs':72016,'frontier.pages':2821}.items():
 assert scalar(f'select count(*) from {table}')==n
assert scalar('select count(*) from registry.tabular_coverage where table_name is null')==0
assert scalar("select count(*) from registry.availability")==scalar('select count(*) from registry.blobs')
assert scalar("select count(*) from registry.sqlite_coverage where relation='archive.run'")==45
assert scalar("select count(*) from frontier.evaluation where screen='matched'")==627
assert scalar("select count(distinct path) from registry.sqlite_coverage")==47
assert scalar('select count(*) from analysis.three_gates where closed and hits>0')==0
print(query("select count(*),count(distinct sha256),sum(bytes) from registry.files"))
print(query("select count(*) from archive.scores where status='sealed' and score is null"))
print(query('select count(*),count(distinct model),count(distinct version) from analysis.joint_panel'))
print(query('select count(*) from registry.blobs where kind=\'event_parquet\''))
d.execute('checkpoint');d.close()
d=duckdb.connect('study.duckdb',read_only=True)
out=[]
for k in ['tables','views']:
 for schema,name in query(f"select schema_name,{k[:-1]}_name from duckdb_{k}() where not internal order by 1,2"):
  n=scalar(f'select count(*) from "{schema}"."{name}"')
  out.append(dict(layer=schema,relation=name,kind=k,rows=n))
pd.DataFrame(out).to_csv('results/inventory.csv',index=False)
print('relations',len(out));d.close()
