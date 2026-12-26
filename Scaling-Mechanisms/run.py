"""Content-addressed offline pipeline. Use --refresh-sources to rescan local raw archives."""
from pathlib import Path
import hashlib,json,sys,subprocess,os,argparse,platform,importlib.metadata as md
os.chdir(Path(__file__).resolve().parent)
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--refresh-sources',action='store_true')
p.add_argument('--force',action='store_true')
p.add_argument('--verify',action='store_true')
args=p.parse_args()
R=Path('results');R.mkdir(exist_ok=True);Path('cache').mkdir(exist_ok=True)
M=Path('pipeline.json');state=json.loads(M.read_text()) if M.exists() else {}
env=dict(python=platform.python_version(),**{k:md.version(k) for k in ['numpy','scipy','pandas','pyarrow','duckdb']})
def sha(f):return hashlib.file_digest(Path(f).open('rb'),'sha256').hexdigest()
def save():
 t=M.with_suffix('.tmp');t.write_text(json.dumps(state,ensure_ascii=False,indent=2,sort_keys=True)+'\n');os.replace(t,M)
def stage(k,deps,names,source=False):
 script='src/'+k+'.py'
 paths=[script,*map(str,deps)]
 out=['results/'+x+('' if '.' in x else '.csv') if '/' not in x and not x.endswith(('.duckdb','.md')) else x for x in names.split()]
 old=state.get(k,{})
 outputs={f:sha(f) for f in out if Path(f).exists()}
 if source and not args.refresh_sources and old:
  if old['products']!=outputs:raise SystemExit('frozen source product missing or changed: '+k+'; restore or --refresh-sources')
  if old['inputs'].get(script)!=sha(script):raise SystemExit('source adapter changed: use --refresh-sources')
  print('FROZEN',k,flush=True);return
 inputs={f:sha(f) for f in paths}
 if not args.force and old and (old['inputs'],old['products'],old['environment'])==(inputs,outputs,env):
  print('CACHED',k,flush=True);return
 print('RUN',k,flush=True)
 log=Path('cache')/(k+'.log')
 with log.open('w') as s:r=subprocess.run([sys.executable,script],stdout=s,stderr=subprocess.STDOUT)
 if r.returncode:raise SystemExit(log.read_text()[-1800:])
 state[k]=dict(inputs=inputs,products={f:sha(f) for f in out},environment=env)
 save()
dbs=['../Unified-Study/study.duckdb','../Design-Evidence/design.duckdb','../Transfer-Scale/index.sqlite','../Antigravity-Research/data/universal_ice.sqlite']
de='../Design-Evidence/results/'
if args.refresh_sources and 'library' in state:
 missing=[p for p in state['library']['inputs'] if p.endswith('.pdf') and not Path(p).is_file()]
 if missing:raise SystemExit(f'{len(missing)} previously indexed PDFs missing. Keep frozen inventory or restore originals, including {missing[0]}')
stage('catalog',dbs,'databases relations historical frontier runs w6 experiments paper_groups slim w512 chinchilla iso_papers tabular_sources sqlite_sources milestones',True)
# Reuse the page cache when no original source is needed.
if not Path('cache/pages.parquet').exists() and Path('scaling.duckdb').exists() and not args.refresh_sources and 'cache/pages.parquet' in state.get('package',{}).get('inputs',{}):
 import duckdb
 with duckdb.connect('scaling.duckdb',read_only=True) as c:c.execute("copy pages to 'cache/pages.parquet' (format parquet)")
 if 'library' in state:
  if sha('scaling.duckdb')!=state.get('package',{}).get('products',{}).get('scaling.duckdb'):raise SystemExit('cache DB has changed')
  state['library']['products']['cache/pages.parquet']=sha('cache/pages.parquet');save()
text_ready=Path('cache/pages.parquet').exists() or args.refresh_sources or 'library' not in state
if not text_ready:
 print('INDEX ONLY: cached page bodies not present; metadata and analyses remain available.')
 for f,h in state['library']['products'].items():
  if f!='cache/pages.parquet' and sha(f)!=h:raise SystemExit(f+' differs from frozen library')
if text_ready:stage('library',['src/ocr.py',dbs[0],de+'studies.csv',*(sorted(Path('..').rglob('*.pdf')) if args.refresh_sources or 'library' not in state else [])],'library pdf_files cache/pages.parquet',True)
arch=Path('../Antigravity-Research/experiments/server_8h_v02')
archive=arch/'archives/wave6_complete_snapshot'
stage('wave',[arch/'models_v02.py',arch/'runner_v02.py',*sorted(archive.glob('*'))],'wave_receipts wave_ends wave_matches wave_signs',True)
stage('panels',[de+k for k in ['C4.parquet','ladders.csv','downstream.csv','archspace_grid.csv']]+['../Transfer-Scale/data/seq.csv','../Transfer-Scale/results/ladder_end.csv','results/slim.csv','results/w512.csv','results/chinchilla.csv'],'observations.parquet')
stage('measure',['results/observations.parquet',*sorted(Path('inputs').glob('*.csv'))],'additional frontiers groups pairs sensitivity gain issues')
stage('decompose',['results/frontiers.csv','results/pairs.csv','../Transfer-Scale/data/ttt_curves.csv','../Transfer-Scale/results/ladder_end.csv'],'matched_price price_change price_test robust allocation allocation_test')
stage('interpret',['../Design-Evidence/txt/2502.05172.txt','../Design-Evidence/txt/2609.01343.txt','results/matched_price.csv','results/frontiers.csv',de+'downstream.csv',de+'d26.csv',de+'C4.parquet'],'coefficients arithmetic attribution scale_holdout allocation_penalty')
stage('margin',['results/attribution.csv','results/matched_price.csv'],'margin tradeoff')
stage('controls',['../Neural-Efficiency/results/'+k for k in ['e06_effects.csv','e18_pairs.csv.gz','e20_pairs.csv.gz','e19_ranks.csv']],'sharing credit interaction_rank')
stage('utility',[de+'task_nll.csv',de+'downstream.csv','../Unified-Study/results/three_gates.csv'],'utility utility_summary transfer_tasks task_forecast readout')
stage('combine',['results/utility.csv','results/frontiers.csv'],'joint joint_tasks')
stage('package',[*sorted(R.glob('*.csv')),*sorted(R.glob('*.parquet')),*(['cache/pages.parquet'] if text_ready else []),'inputs/claims.tsv'],'scaling.duckdb')
stage('cards',['scaling.duckdb'],'对照索引.md 证据索引.md')
subprocess.run([sys.executable,'src/check.py'],check=True)
if args.verify:
 for k,v in state.items():
  for path,sig in v['products'].items():
   if path=='cache/pages.parquet' and not text_ready:continue
   assert sha(path)==sig,(k,path)
 print('all product hashes match')
