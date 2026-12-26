from pathlib import Path
import duckdb,pandas as pd,numpy as np,sqlite3,hashlib,json,time,os,re,zipfile
U=Path('.');N=Path('../Neural-Efficiency');A=Path('../Antigravity-Research');H=Path('../Transfer-Scale');S=Path('../Structure-Test')
path=Path('data/study.next.duckdb')
if path.exists():raise ValueError('staging already exists')
db=duckdb.connect(str(path));db.execute("set threads=4;set memory_limit='5GB'")
manifest=[]
def name(p):return re.sub('[^a-z0-9_]+','_',p.name.lower().split('.')[0])
def add(schema,key,src,role,frame=None,sql=None):
 t=f'"{schema}"."{key}"'
 db.execute(f'create schema if not exists "{schema}"')
 if frame is not None:
  db.register('batch',frame);sql='select * from batch'
 elif sql is None:
  fn=str(src).replace("'","''")
  sql=f"select * from read_parquet('{fn}')" if fn.endswith('parquet') else f"select * from read_csv('{fn}',header=true,sample_size=-1,strict_mode=true,auto_detect=true)"
 db.execute('create table '+t+' as '+sql)
 n=db.execute('select count(*) from '+t).fetchall()[0][0]
 manifest.append(dict(layer=schema,relation=key,source=str(src),rows=n,role=role))
 if frame is not None:db.unregister('batch')
def check():
 print(len(manifest),manifest[-1],flush=True)
for schema,p in [('transfer',H/'index.sqlite'),('atg',A/'data/universal_ice.sqlite')]:
 con=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
 assert con.execute('pragma integrity_check').fetchall()==[('ok',)]
 for k, in con.execute("select name from sqlite_master where type='table'"):
  df=pd.read_sql_query(f'select * from "{k}"',con)
  for c in df.select_dtypes('object'):
   if len(df[c].dropna().map(type).unique())>1:df[c]=df[c].astype('string')
  add(schema,k,str(p)+'#'+k,'source_snapshot_overlap',df)
 con.close();check()
for schema,f in [('shared',Path('../Shared-Data/normalized/antigravity')),('history',Path('../Training-History/data')),('structure',S/'data'),('atlas',Path('../Empirical-Atlas/data')),('transfer_raw',H/'data'),('experiments',N/'results')]:
 for p in sorted(f.glob('*')):
  if not p.name.endswith(('.parquet','.csv','.csv.gz')):continue
  key=name(p)
  if any(m['layer']==schema and m['relation']==key for m in manifest):key+='_extra'
  try:add(schema,key,p,'observation_or_analysis_overlap')
  except Exception as e:
   print('text fallback',str(p),str(e)[:90],flush=True)
   add(schema,key,p,'string_only',pd.read_csv(p,dtype=str))
 check()
for p in (A/'data').glob('*.parquet'):add('shared',name(p),p,'modeling_panel')
for p in sorted((N/'data').glob('e*/checksums.json')):
 c=json.load(open(p))
 add('receipts',p.parent.name,p,'record_hash',pd.DataFrame(list(c.items()),columns=['file','sha256']))
a=N/'data/nb101'
x=np.load(a/'full.npz')
add('public','nb_graphs',a/'counts.csv.gz','one_graph_per_key')
g=db.execute('select key from public.nb_graphs').fetchnumpy()['key']
assert np.array_equal(g,x['keys'].astype(str))
add('public','nb_spec',a/'full.npz','original_graph',pd.DataFrame({'idx':np.arange(len(g)),'graph':x['graphs'].astype(str),'operators':x['ops'].astype(str),'key':g}))
s=x['score'];assert np.isfinite(s).all()
frame=pd.DataFrame(dict(idx=np.repeat(np.arange(len(g),dtype='int32'),12),epochs=np.tile(np.repeat(x['epochs'].astype('int16'),3),len(g)),rep=np.tile(np.arange(3,dtype='int8'),len(g)*4)))
for i,m in enumerate(['init','mid','end']):
 for j,r in enumerate(['train','val','test']):frame[m+'_'+r]=s[:,:,:,i,j].ravel()
add('public','nb_runs',a/'full.npz','independent_schedules',frame);del frame
db.execute('create view public.nb_endpoints as select r.*,g.key,g.p,cast(g.mat as bigint)*(r.epochs::bigint*40000//256)*256 as F_matrix,1-end_test as test_error from public.nb_runs r join public.nb_spec s using(idx) join public.nb_graphs g using(key)')
x=np.load(N/'data/nds100.npz')
db.register('ndsraw',pd.DataFrame({'job':x['job'],'test_err_pct':list(x['error_pct'])}))
add('public','nds100',N/'data/nds100.npz','100_epoch_test_curves',sql='select * from ndsraw')
db.unregister('ndsraw')
add('public','nds_index',N/'data/nds_index.csv.gz','keyed_metadata')
B=A/'experiments/server_8h_v02'
tr=[]
for k,h in json.load(open(B/'results/unified_isoflop_report.json'))['loaded_sources'].items():
 f=B/h['path'];arr=pd.read_csv(f);arr['wave']=k;tr.append(arr)
tr=pd.concat(tr,ignore_index=True)
assert len(tr)==29169 and tr.job.nunique()==1069 and not tr.duplicated(['job','step']).any()
add('public','atg_observations',B/'archives','observed',tr)
db.execute("""create view public.atg_neural as select c.*,j.dup,j.scale,j.cap_F,j.lr as lr_exact,case when starts_with(c.task,'W') or starts_with(c.task,'S_') then 'nll_bits' else 'error_rate' end as metric from public.atg_observations c join experiments.r14_jobs j using(job) where not j.dup""")
assert db.execute('select count(distinct job) from public.atg_neural').fetchall()[0][0]==810
check()
add('registry','files','data/file_index.csv.gz','input_snapshot')
for f in Path('data').glob('*.parquet'):
 if f.stem not in ['pages','eci','eci_input','evaluation'] and not f.stem.endswith('_grid'):continue
 add('experiments' if '_grid' in f.name else 'frontier',name(f),f,'source_linked')
add('frontier','models','data/raw/models.csv','raw_models')
z=zipfile.ZipFile('data/raw/bench.zip')
for k in ['model_metadata','benchmark_metadata']:add('frontier',k,'data/raw/bench.zip#'+k,pd.DataFrame.__name__,pd.read_csv(z.open(k+'.csv')))
for f in Path('results').glob('*.csv'):
 if f.name not in ['db_tables.csv','file_counts.csv']:add('analysis',name(f),f,'derived')
r=pd.DataFrame(manifest);r.to_csv('results/db_tables.csv',index=False)
add('registry','tables','results/db_tables.csv','dictionary',r)
db.execute('checkpoint');db.close()
q=duckdb.connect(str(path),read_only=True)
for k in ['public.atg_neural','public.nb_endpoints','public.nds100','frontier.evaluation']:print(k,q.execute('select count(*) from '+k).fetchall()[0])
q.close();os.replace(path,'study.duckdb')
