"""Review only. Run python -B audit.py from any directory. No models or training."""
import ast, csv, hashlib, itertools, json, math, re, sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import pymupdf
from scipy.stats import spearmanr

root = Path(__file__).resolve().parents[1]
atg = root / 'Antigravity-Research'
exp = atg / 'experiments/server_8h_v02'
res = atg / 'results'
smoke = exp / 'smoke_out/archive'
out = {}
def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def ro(file):
    return sqlite3.connect(file.as_uri()+'?mode=ro',uri=True)
def norm(s):
    s = s.replace('−','-').replace('–','-').replace('—','-').replace('ﬁ','fi').replace('ﬂ','fl')
    return ' '.join(re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]','',s).split())
db = ro(atg/'data/universal_ice.sqlite')
def rows(query):
    return db.execute(query).fetchall()
obs = 'unified_1950_2026_obs'
out['corpus'] = dict(source_counts=rows(f'select primitive_source,count(*),count(c_train_flops),count(distinct model_name),count(distinct benchmark),count(distinct arch_family) from {obs} group by 1'), grades=rows(f'select evidence_grade,count(*) from {obs} group by 1'),tracks=rows(f'select track,count(*) from {obs} group by 1 order by 2 desc'), graph_n=rows('select count(*) from graph_primitives_verified')[0][0])
pdf = rows('select canonical_rel_path,sha256 from pdf_corpus_catalog')
match = sum(digest(root/f)==h for f,h in pdf)
tab = 'frontier_2017_2026_pdf_tables'
n = hits = mult = paper = hashok = 0
for f,h in rows(f'select distinct pdf_rel,pdf_sha256 from {tab}'):
    paper += 1
    hashok += digest(root/f)==h
    with pymupdf.open(root/f) as doc:
        pages={}
        for page,s in rows(f"select page_num,metric_verbatim from {tab} where pdf_sha256='{h}'"):
            if page not in pages:
                pages[page] = norm(doc[page-1].get_text('text'))
            k = pages[page].count(norm(s))
            n+=1
            hits+= k>0
            mult+= k>1
out['PDF'] = dict(catalog=len(pdf),matched=match,extracted=rows("select count(*) from pdf_corpus_catalog where extraction_status like 'extracted_%'")[0][0],sources=paper,hash_match=hashok,rows=n,found=hits,nonunique_substrings=mult,grade=rows(f'select evidence_grade,count(*) from {tab} group by 1'))
fc = read(res/'v02_leakfree_temporal_forecast.csv')
a,p = np.array([[float(x['actual_log10_eta']),float(x['pred_log10_from_leakfree_pre2016'])] for x in fc]).T
rho,pval=spearmanr(a,p)
pairs=[(a[i]-a[j])*(p[i]-p[j])>0 for i,j in itertools.combinations(range(len(fc)),2) if abs(a[i]-a[j])>=1e-9]
out['forecast']=dict(n=len(a),rho=rho,p=pval,direction=np.mean(pairs),n_pairs=len(pairs),rmse_dec=np.sqrt(np.mean((a-p)**2)),median_multiplicative_error=np.median(10**np.abs(a-p)),within_one_pct_unshifted=int(sum(abs(10**(p-a)-1)<=0.01)),median_factor_remove_median_shift=np.median(10**abs(a-p-np.median(a-p))))
it = read(res/'v02_cross_domain_interactions.csv')
x = np.array([float(r['delta_t_log10']) for r in it])
y = np.array([float(r['delta_u_log10']) for r in it])
z=10**abs(x-y)
# Pairwise ratios remove arbitrary, unequal training and evaluation anchors.
diff=np.array([(p[i]-p[j])-(a[i]-a[j]) for i,j in itertools.combinations(range(len(a)),2)])
out['forecast'].update(rmse_centered=np.std(p-a),pair_factor_median=np.median(10**abs(diff)),pair_factor_within_101=int(sum(10**abs(diff)<=1.01)),pair_factor_within_2=int(sum(10**abs(diff)<=2)))
out['interactions']=dict(n=len(it),family_pairs=len(set((r['family_a'],r['family_b']) for r in it)),median=np.median(z),p90=np.quantile(z,.9),p90_log_then_exp=10**np.quantile(abs(x-y),.9),within_2x=int(sum(z<=2)),opposite_sign=int(sum(x*y<0)),opposite_beyond_005=int(sum((x*y<0)&(np.minimum(abs(x),abs(y))>.05))),one_or_more_single_edge=sum(min(int(r['n_edges_t']),int(r['n_edges_u']))==1 for r in it))
db.close()
s=ro(smoke/'archive_v02.sqlite')
blobs=s.execute('select path,sha256,nbytes from blob').fetchall()
out['archive']=dict(runs=s.execute('select status,count(*) from run group by status').fetchall(),evals=s.execute('select split,count(*) from evaluation group by split').fetchall(),blobs=len(blobs),matched=sum(digest(smoke/'blobs'/f)==h for f,h,b in blobs),nbytes=sum(b for f,h,b in blobs),unreferenced_resume=s.execute("select count(*),sum(nbytes) from blob where kind='resume_bundle' and sha256 not in(select resume_bundle from snapshot where resume_bundle is not null)").fetchone())
source=ast.parse((exp/'runner_v02.py').read_text())
thresholds=next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.AnnAssign) and n.target.id=='THRESHOLDS')
first={}
for m,e in s.execute("select mb.path,eb.path from evaluation e join run r using(run_id) join blob mb on mb.sha256=r.manifest join blob eb on eb.sha256=e.metrics where step=0 and target_world='self'"):
    task=json.loads((smoke/'blobs'/m).read_text())['task']
    if task in ('S_loc','S_het','S_mem','W128'):
        metrics=json.loads((smoke/'blobs'/e).read_text())
        values=thresholds[task]
        first.setdefault(task,[]).append(dict(error=metrics['error_rate'],nll=metrics['nll_bits'],thresholds=values,reach_as_error=sum(metrics['error_rate']<=v for v in values),reach_as_nll=sum(metrics['nll_bits']<=v for v in values)))
out['smoke_at_step0']=first
# Independent re-score of all W128 checkpoints from individual predictions.
w={}
for rid,m,step,fp in s.execute("select run_id,mb.path,step,sb.path from evaluation e join run r using(run_id) join blob mb on mb.sha256=r.manifest join blob sb on sb.sha256=e.sample_outputs where split='test' and target_world='self' order by step"):
    manifest=json.loads((smoke/'blobs'/m).read_text())
    if manifest['task']!='W128':
        continue
    with np.load(smoke/'blobs'/fp,allow_pickle=False) as data:
        e=float(np.mean(data['preds']!=data['targets']))
        bits=float(np.mean(data['nll_bits_per_sample']))
    w.setdefault(rid,[]).append(dict(step=step,error=e,bits=bits))
out['W128_all']=w
assert len(w)==2
assert all(min(pt['bits'] for pt in seq)>max(thresholds['W128']) for seq in w.values())
s.close()
matrix=read(exp/'matrix_v02.csv')
g=[r for r in matrix if r['device']=='GPU']
primary=[r for r in g if r['phase'].startswith(('A','B'))]
cpu=read(exp/'cpu_extra_v02.csv')
pre=json.loads((exp/'preflight_report.json').read_text())['flop_reconciliation']
pm={(r['task'],r['model_id']) for r in pre}
def map_task(t):
    return {'W512':'W128','WN':'W128','VP':'V','S_loc':'O','S_het':'O'}.get(t,t)
# AST of build_model top-level if/elif dispatch, ignoring nested branches.
fn=next(v for v in ast.parse((exp/'models_v02.py').read_text()).body if isinstance(v,ast.FunctionDef) and v.name=='build_model')
branch=next(v for v in fn.body if isinstance(v,ast.If))
ids=set()
while isinstance(branch,ast.If):
    assert ast.unparse(branch.test.left)=='model_id'
    group=ast.literal_eval(branch.test.comparators[0])
    ids.update([group] if isinstance(group,int) else group)
    branch=branch.orelse[0]
out['matrix']=dict(primary=len(primary),gpu=len(g),cpu=len(matrix)-len(g),models=len(set(r['model_id'] for r in matrix)),gpu_unsupported=Counter(r['model'] for r in g if int(r['model_id']) not in ids),extra_cpu=len(cpu),extra_phase='phase' in cpu[0],pre_pass=sum(r['passed'] for r in pre),pre_n=len(pre),storage_default_n=sum((map_task(r['task']),int(r['model_id'])) not in pm for r in primary),primary_models=len(set(r['model_id'] for r in primary)),primary_both_scales=sorted({r['model'] for r in primary if r['scale']=='med'}&{r['model'] for r in primary if r['scale']=='base'}))
with np.load(root/'Training-History/data/optdigits.npz') as data:
    xx=data['arr_0']
    out['opt_range']=[float(xx.min()),float(xx.max())]
r=next(r for r in primary if r['task']=='O' and r['model_id']=='5')
# Isolate the optimizer accounting error under the original estimator, no claim of exact FLOPs.
B,P=128,650
old=3*2*64*10*B+12*P*B//2
fixed=3*2*64*10*B+12*P
out['softmax']=dict(old=old,batch_fix_only=fixed,ratio=old/fixed,planned_steps=int(r['exposure_cap'])//B,implemented_steps=min(100000,math.ceil(int(r['cap_F'])/old)))
out['sha256']={str(f.relative_to(root)):digest(f) for f in [*sorted(exp.glob('*.py')),exp/'matrix_v02.csv',exp/'cpu_extra_v02.csv',exp/'preflight_report.json',atg/'scripts/run_v02_alignment_and_audits.py',atg/'data/universal_ice.sqlite',res/'v02_leakfree_temporal_forecast.csv',res/'v02_cross_domain_interactions.csv']}
print(json.dumps(out,indent=2,ensure_ascii=False))
