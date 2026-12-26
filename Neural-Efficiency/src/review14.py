"""Independently recalculate using ATG five source CSVs and the reported graph features."""
from pathlib import Path
import numpy as np,pandas as pd,json,ast,hashlib
from scipy.stats import spearmanr
D=Path('../Antigravity-Research/experiments/server_8h_v02')
R=Path('results')
files=[]
def file(p):
 f=D/p
 files.append((str(f),hashlib.sha256(f.read_bytes()).hexdigest()))
 return f
u=json.load(open(file('results/unified_isoflop_report.json')))
law=json.load(open(file('results/unified_efficiency_law_audit.json')))
fam=next(ast.literal_eval(n.value) for n in ast.parse(file('fit_unified_efficiency_law.py').read_text()).body if isinstance(n,ast.Assign) and any(getattr(k,'id',None)=='ARCH_FAMILY' for k in n.targets))
met=pd.concat([pd.read_csv(file('matrix_'+k+'.csv')) for k in ['v02','wave2','wave3','wave4','wave5']]).set_index('job')
for rec in json.load(open(file('results/chinchilla_lr_manifest_audit.json')))['records']:
 met.loc[rec['job'],['lr','cap_F','exposure_cap','scale']]=[rec['lr_exact'],rec['cap_f'],rec['exposure_cap'],rec['scale']]
cur=pd.concat([pd.read_csv(file(j['path'])).assign(src=k) for k,j in u['loaded_sources'].items()],ignore_index=True)
cpu=cur[cur.is_gpu_parametric==0];print('cpu rows/jobs',len(cpu),cpu.job.nunique())
cur=cur[cur.is_gpu_parametric==1].copy()
assert not cur.duplicated(['job','step']).any()
cur=cur.sort_values(['step'],kind='stable')
jobs=cur[cur.step==0].set_index('job')[['src','task','model_id','seed','world','model']].join(met[['scale','lr','cap_F','exposure_cap']])
assert jobs.cap_F.notna().all() and jobs.index.is_unique
jobs['tc']=jobs.task.replace({'W_Med':'W512'})
jobs['scale']=jobs.scale.fillna('base')
jobs['dup']=jobs.duplicated(['tc','scale','model_id','seed','world','lr','cap_F'])
jobs=jobs.join(cur.groupby('job')[['step','actual_f','exposure']].max())
print('raw/dup',len(jobs),sum(jobs.dup))
assert len(jobs)==817 and jobs.dup.sum()==7
jobs.to_csv(R/'r14_jobs.csv')
jobs=jobs[~jobs.dup]
groups=dict(list(cur.groupby('job')))
def calc(g,b,k='actual_f',method='log'):
 x=g[k].to_numpy();y=g.nll_bits.to_numpy()
 if b>x[-1] or b<x[1]:return np.nan
 return np.interp(np.log(b),np.log(x[1:]),y[1:]) if method=='log' else y[np.where(x<=b)[0][-1]]
def hit(g,b,mode):
 y=g.nll_bits.to_numpy()<=b;x=g.actual_f.to_numpy()
 good={'last':np.logical_and.accumulate(y[::-1])[::-1],'two':np.r_[y[1:]&y[:-1],False],'first':y}[mode]
 return x[good][0] if good.any() else np.nan
w=jobs.query('task=="W2048" and lr==0.003').copy()
w['end']=w.actual_f/1e14
w['bits']=[groups[i].nll_bits.iloc[-1] for i in w.index]
for m in ['log','step']:
 for s,cap in [('cost',w.actual_f.min()),('bytes',w.exposure.min()),('early',13400000)]:
  w[s+'_'+m]=[calc(groups[i],cap,'actual_f' if s=='cost' else 'exposure',m) for i in w.index]
print('min',w.actual_f.min(),w.exposure.min())
print(w.groupby('model_id')[['end','bits','cost_log','cost_step','bytes_log','early_log']].mean().round(4))
w.to_csv(R/'r14_w2048.csv')
d=jobs.query('task=="W512" and scale=="base" and lr==0.001')
z=[]
for mid,q in d.groupby('model_id'):
 v=dict(mid=mid,model=q.model.iloc[0],fam=fam[mid],n=len(q),**law['topology_features'][f'W512|base|{mid}'])
 for name,b in [('common',d.actual_f.min()),('114',1.14e14),('19795',1.9795e14),('198',1.98e14)]:
  for m in ['log','step']:
   f=pd.Series([calc(groups[i],b,method=m) for i in q.index]);v[name+m]=round(f.mean(),4);v['n'+name]=f.count()
 for mode in ['last','two','first']:
  costs=pd.Series([hit(groups[i],2.2,mode) for i in q.index]).dropna().sort_values()
  v[mode]=np.log2(costs.iloc[len(costs)//2]) if len(costs) else np.nan
  v[mode+'N']=len(costs)
 z.append(v)
z=pd.DataFrame(z).set_index('mid')
official=pd.DataFrame(u['w512_base_lr1e3']).set_index('model_id').loc[z.index]
assert np.allclose(z['198log'],official['at_1.98e+14_F'],equal_nan=True,atol=.000051,rtol=0)
assert np.allclose(np.exp2(z['last']),official['C_2.20_median_F'],equal_nan=True)
L0=['phi_share','phi_depth','phi_route','f_mix','dag_r_res']
L2=['log10_c_unit','log10_params_active']
def predict(q,target,cols,merge=False):
 G=q.fam.str.split('_').str[0] if merge else q.fam
 x=q[cols].to_numpy();y=q[target].to_numpy();p=np.zeros_like(y)
 for k in G.unique():
  train=(G!=k).to_numpy();a=x[train];s=a.std(0);s[s<1.e-12]=1
  b=(x-a.mean(0))/s;Z=b[train];v=y[train];beta=np.linalg.solve(Z.T@Z+2*np.eye(len(cols)),Z.T@(v-v.mean()))
  p[~train]=v.mean()+b[~train]@beta
 return (np.exp2(y),np.exp2(p)) if target in ['last','two','first','interp'] else (y,p)
stats=[]
for lab,mask in [('all',z.n>0),('same17',z['198log'].notna()),('three',z.n>=3),('tfmerge',z.n>0)]:
 for target in ['commonlog','commonstep','114log','19795log','198log','198step','first','two','last']:
  q=z[mask].dropna(subset=[target]);cols=L0 if target.endswith(('log','step')) else L2
  for name,x in [('primary',cols),('graph',L0),('cost',L2),('depth',['phi_depth']),('depth_cost',L2+['phi_depth']),('mean',[])]:
   y,p=predict(q,target,x,lab=='tfmerge')
   if name=='primary':z.loc[q.index,'pred_'+target+'_'+lab]=p
   err=100*abs(p/y-1)
   stats.append(dict(group=lab,metric=target,model=name,n=len(y),med=np.median(err),p90=np.percentile(err,90),mae=err.mean(),in1=(err<=1).mean(),rho=spearmanr(y,p).statistic,depth=spearmanr(y,q.phi_depth).statistic))
Z=pd.DataFrame(stats);Z.to_csv(R/'r14_holdouts.csv',index=False);z.to_csv(R/'r14_w512.csv')
print(Z.query('model=="primary" and (group=="all" or (group=="same17" and metric=="114log") or (group=="tfmerge" and metric=="198log"))').round(4).to_string(index=False))
kv=pd.DataFrame(json.load(open(file('results/w5a_bijective_counterfactual_audit.json')))['checkpoints'])
def gate(t):return (kv.abs_gain_vs_L0>=t)&(kv.delta_qswap_bits>=t)&(kv.delta_kshuf_bits>=t)&(kv.q_flip_rate>=.5)
assert (gate(.3)==kv.genuine_kv_binding).all()
kv['weak']=gate(.2);kv['strict']=gate(.4)
s=kv.groupby(['model_id','task','lr']).agg(passed=('genuine_kv_binding','sum'),worlds=('world','nunique'),weak=('weak','sum'),strict=('strict','sum'),runs=('job','size'),cost=('final_actual_f','mean'))
s.to_csv(R/'r14_binding.csv')
print(kv.groupby('model_id').genuine_kv_binding.agg(['sum','size']).query('sum > 0',engine='python'))
print('total',len(kv),kv.job.nunique(),kv.world.nunique(),kv[['weak','genuine_kv_binding','strict']].sum().to_dict())
pd.DataFrame(files,columns=['source','sha256']).to_csv(R/'r14_files.csv',index=False)
delta=[]
for orig,sd in [(16,47),(27,48),(29,49)]:
 for lr in [.003,.001]:
  s=jobs.query('task=="W512" and scale=="base" and lr==@lr and cap_F==4e14 and model_id in [@orig,@sd]').copy()
  s['score']=[groups[i].nll_bits.iloc[-1] for i in s.index]
  b=s.pivot(index='seed',columns='model_id',values='score')
  assert s.actual_f.nunique()==1
  delta.append(dict(id=orig,sd=sd,lr=lr,trained=s.actual_f.min(),mean=b[sd].mean()-b[orig].mean(),matched=(b[sd]-b[orig]).mean(),n=(b[sd]-b[orig]).count()))
p=pd.DataFrame(delta);p.to_csv(R/'r14_init.csv',index=False);print(p.round(5).to_string(index=False))
# W512 same 17, budgets only. Re-estimate graph-only model at every common held budget.
grid=[]
for t in np.geomspace(1.14e14,1.98e14,25):
 for mode in ['log','step']:
  a=z[z['198log'].notna()].copy()
  a['fixed']=[np.mean([calc(groups[i],t,method=mode) for i in d.index[d.model_id==mid]]) for mid in a.index]
  for broad in [False,True]:
   y,p=predict(a,'fixed',L0,broad)
   grid.append(dict(budget=t,method=mode,merge=broad,n=len(y),median=np.median(abs(p/y-1))*100,rho=spearmanr(y,p).statistic))
pd.DataFrame(grid).to_csv(R/'r14_grid.csv',index=False)
print(pd.DataFrame(grid).groupby(['method','merge'])[['median','rho']].agg(['min','median','max']).round(3))
# Test how much of C(A,2.20) comes from the spacing of checkpoints.
hit_rows=[]
for i,r in d.iterrows():
 g=groups[i];v=g.nll_bits.to_numpy();c=g.actual_f.to_numpy()
 b=hit(g,2.2,'last')
 if not np.isfinite(b):continue
 ix=list(c).index(b);a=c[ix-1];assert a>0
 weight=(v[ix-1]-2.2)/(v[ix-1]-v[ix])
 assert 0<=weight<=1
 hit_rows.append(dict(job=i,mid=r.model_id,last=ix==len(c)-1,prev=a,cur=b,span=b/a,cross=a*(b/a)**weight))
hr=pd.DataFrame(hit_rows);hr.to_csv(R/'r14_cross.csv',index=False)
print('terminal only/total,span',hr['last'].sum(),len(hr),hr.span.quantile([.1,.5,.9]).to_list())
q=z.dropna(subset=['last']).copy()
q['interp']=np.log2(hr.groupby('mid').cross.median())
y,p=predict(q,'interp',L2);q['estimate']=p
q['interpolation_change']=abs(np.exp2(q.interp-q['last'])-1)
q[['model','last','interp','estimate','interpolation_change']].to_csv(R/'r14_cost_sensitivity.csv')
print('interp cost APE',np.median(abs(p/y-1)), 'median label change',q.interpolation_change.median())
print('LSTM tie',z.loc[11,['19795log','pred_19795log_all']])
print('w2048 shared')
print(w[w.seed==1709].set_index('model_id').loc[[27,48],['bits','cost_log','cost_step','early_log']])
# Signed interaction for losses. A negative value would support superadditivity on this scale.
syn=[]
for seed,q in d[d.model_id.isin([13,23,24,45])].groupby('seed'):
 for method in ['log','step','end']:
  v={int(r.model_id):calc(groups[i],4e14,method=method) if method!='end' else groups[i].nll_bits.iloc[-1] for i,r in q.iterrows()}
  syn.append(dict(seed=seed,mode=method,base=v[13],rope=v[24],swiglu=v[23],joint=v[45],interaction=v[45]-v[24]-v[23]+v[13]))
s=pd.DataFrame(syn);s.to_csv(R/'r14_interactions.csv',index=False)
print(s.round(5).to_string(index=False))
print(z.loc[[13,23,24,45],['params_total','c_unit']])
# Cross-scale sensitivity. Use the same model-set as Report 14, separately remove outcome-driven LR choice.
ft=law['topology_features']
patched={'W512|tiny|'+str(r['model']):r['features'] for r in json.load(open(R/'r14_tiny.json'))}
out=[]
for selection in ['best_test','max_seeds_low_lr']:
 c=pd.DataFrame(u['chinchilla_512mib_dedup']).dropna(subset=['at_4.00e14_F'])
 c['lr']=c.lr.astype(float)
 if selection=='best_test':c=c.sort_values('at_4.00e14_F')
 else:c=c.sort_values(['n_unique_seeds','lr'],ascending=[False,True])
 c=c.drop_duplicates(['model_id','scale'])
 for mode in ['original','repaired']:
  F=ft if mode=='original' else {**ft,**patched}
  A=pd.DataFrame([dict(mid=r['model_id'],scale=r['scale'],family=fam[r['model_id']],loss=r['at_4.00e14_F'],**F[f"W512|{r['scale']}|{r['model_id']}"]) for r in c.to_dict('records')])
  for field in ['family','scale']:
   A['fam']=A[field]
   for tag,cols in [('graph',L0),('unit_params',L2),('params',['log10_params_active']),('unit',['log10_c_unit'])]:
    y,p=predict(A,'loss',cols)
    out.append(dict(selection=selection,weights=mode,group=field,features=tag,n=len(p),med=np.median(abs(p/y-1))*100,mae=np.mean(abs(p/y-1))*100,rho=spearmanr(p,y).statistic))
out=pd.DataFrame(out);out.to_csv(R/'r14_multiscale.csv',index=False)
print(out.query('features=="unit_params"').round(4).to_string(index=False))
