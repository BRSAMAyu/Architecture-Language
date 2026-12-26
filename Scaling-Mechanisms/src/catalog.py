from pathlib import Path
import duckdb,sqlite3,pandas as pd,hashlib,json,re,subprocess
R=Path('results')
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
rows=[];dbs=[]
for n,path in [('study','Unified-Study/study.duckdb'),('design','Design-Evidence/design.duckdb'),('atg','Antigravity-Research/data/universal_ice.sqlite'),('transfer','Transfer-Scale/index.sqlite')]:
 p=Path('..')/path
 dbs.append([n,path,p.stat().st_size,digest(p)])
 if path.endswith('sqlite'):
  d=sqlite3.connect(f'file:{p}?mode=ro',uri=True)
  tables=[('main',v[0],v[1]) for v in d.execute("select name,type from sqlite_master where type in ('table','view') and name not like 'sqlite_%'")]
 else:
  d=duckdb.connect(str(p),read_only=True)
  tables=d.execute("select table_schema,table_name,table_type from information_schema.tables order by 1,2").fetchall()
 for schema,t,kind in tables:
  fid=f'"{schema}"."{t}"'
  cols=[x[0] for x in d.execute('select * from '+fid+' limit 0').description]
  size=d.execute('select count(*) from '+fid).fetchone()[0]
  def hits(pat):return ','.join(k for k in cols if re.search(pat,k,re.I))
  rows.append([n,schema,t,kind,size,','.join(cols),hits('flop|compute|^F$|^C$|^cost$|actual_f|^budget$'),hits('nll|loss|ppl|perplex|^quality$|metric_value'),hits('token|samples_seen|^D$|exposure'),hits('width|depth|param|^N$|architecture|^arm$|family|model')])
 d.close()
pd.DataFrame(dbs,columns='store path bytes sha256'.split()).to_csv(R/'databases.csv',index=False)
a=pd.DataFrame(rows,columns='store namespace relation kind rows columns cost_keys loss_keys exposure_keys structure_keys'.split());a['possible_curve']=(a.cost_keys!='')&(a.loss_keys!='')
a.to_csv(R/'relations.csv',index=False);print(a.groupby('store').possible_curve.agg(['size','sum']))
d=duckdb.connect('../Unified-Study/study.duckdb',read_only=True)
for name,q in {
 'tabular_sources':"select * from registry.tabular_coverage order by path",
 'sqlite_sources':"select * from registry.sqlite_coverage order by path,relation",
 'milestones':"select model_name,year,domain,notes,metric_name,metric_value,c_train_flops,c_train_method from aligned.history where track='T1_Epoch_Pre2012' order by year,model_name",
 'historical':"select track,domain,metric_name,c_train_method,count(*) as n,countif(c_train_flops>0) positive,min(year) first_year,max(year) last_year from aligned.history group by all order by 1,2,3,4",
 'frontier':"select * from aligned.llm order by model,version",
 'runs':"""select wave,task,model,scale,count(distinct job) jobs,count(*) evals,count(distinct seed) seeds,count(distinct lr) lrs,max(actual_f) max_f,min(nll_bits) min_observed from public.atg_neural group by all order by 1,2,3,4""",
 'w6':"""select json_extract_string(spec,'$.task') task,json_extract_string(spec,'$.model_name') model,json_extract_string(spec,'$.scale') as sz,target_world,count(distinct job) jobs,count(*) evals,max(actual_f) max_f from wave6.sealed group by all order by 1,2,3,4""",
 'experiments':"""select layer,relation,source,rows,role from registry.tables where layer in ('experiments','receipts','analysis','wave6','public','archive') order by 1,2""",
 'paper_groups':"""select arxiv_id,benchmark,metric_name,c_train_method,count(*) n,count(distinct c_train_flops) budgets,count(distinct train_tokens) exposures,count(distinct model_name) models from atg.frontier_2017_2026_pdf_tables group by all order by 1,2,3,4""",
 'slim':"select pdf_sha256,page_num,model_name,params_total,train_tokens,metric_value,c_train_flops from atg.frontier_2017_2026_pdf_tables where benchmark='SlimPajama_300B_xLSTM_PPL' order by params_total",
 'w512':"select job,step,actual_f,model,seed,lr,scale,exposure,nll_bits from public.atg_neural where task='W512' and wave='wave3' and seed=1709 order by job,step",
 'chinchilla':"select params_total,compute_train_flops,loss,train_tokens_est from atg.chinchilla_obs order by compute_train_flops,params_total",
 'iso_papers':"select distinct sha256,path from frontier.pages order by path"
 }.items(): d.execute(q).df().to_csv(R/(name+'.csv'),index=False)
d.close()
