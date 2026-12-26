from pathlib import Path
import hashlib,zipfile,pandas as pd,numpy as np,json
D=Path('data');R=Path('results')
old=zipfile.ZipFile('../Transfer-Scale/raw/bench.zip');z=zipfile.ZipFile(D/'raw/bench.zip')
def raw(k):return pd.read_csv(z.open(k),low_memory=False)
meta=raw('benchmark_metadata.csv');v=raw('model_metadata.csv');m=pd.read_csv(D/'raw/models.csv',low_memory=False)
m['model_row']=np.arange(len(m))+2;v['version_row']=np.arange(len(v))+2
def keep(d,k):return d[d[k].notna()&~d[k].duplicated(False)]
s=[]
for k in z.namelist():
 if '/' in k or 'metadata' in k or not k.endswith('.csv'):continue
 d=raw(k)
 r=meta[meta.source_file==k]
 field=r.score_column.iloc[0] if len(r)==1 else ''
 h=d.reindex(columns=['Model version','Organization','Release date','Training compute (FLOP)','Source','Source link','Shots','id','mean_score','stderr','Logs','Started at']).copy()
 h.columns=['version','provider','release','F_eval','reported_by','report_url','shots','run_id','mean_score','se','logs','evaluated_at']
 h['source_file']=k;h['record']=np.arange(len(h))+2;h['official_field']=field
 h['official_value']=pd.to_numeric(d[field],errors='coerce') if field in d else np.nan
 h['external']=k.endswith('external.csv')
 h['row_json']=[json.dumps(x,ensure_ascii=False) for x in d.astype(object).where(pd.notna(d),None).to_dict('records')]
 s.append(h)
e=pd.concat(s,ignore_index=True)
a=e.merge(keep(v,'model_version'),how='left',left_on='version',right_on='model_version',validate='m:1')
cols={'Model':'model','Domain':'domain','Publication date':'published','Organization':'org','Training compute (FLOP)':'F','Active parameters':'active','Parameters':'P','Training compute estimation method':'method','Training dataset size (total)':'tokens_text','Confidence':'confidence','Base model':'base','Finetune compute (FLOP)':'ft','Post-training compute (FLOP)':'post','Link':'paper','Training compute lower bound':'low','Training compute upper bound':'high','model_row':'model_row'}
b=keep(m,'Model')[list(cols)].rename(columns=cols)
a=a.merge(b,how='left',left_on='model_group',right_on='model',validate='m:1')
assert len(a)==len(e) and not a.duplicated(['source_file','record']).any()
a['conflict']=False
for c in ['F_eval','training_compute_flop']:
 a['conflict']|=(a[c]>0)&(a.F>0)&(abs(a[c]/a.F-1)>.01)
a['valid_cost']=(a.F>0)&~a.conflict
a['op_only']=a.method.isin(['Operation counting','Reported,Operation counting','Operation counting,Reported'])&a.confidence.isin(['Confident','Likely'])&a.valid_cost
a['screen']=np.select([a.model_version.isna(),a.model.isna(),a.P.isna(),a.P.lt(3e10),a.date.isna(),a.date.lt('2024-01-01'),a.date.gt('2026-12-25'),a.conflict,~a.valid_cost,a.official_value.isna()],['version_unresolved','model_unresolved','size_unknown','below30B','date_unknown','pre2024','after_cut','cost_conflict','unknown_cost','no_official_field'],'matched')
a['scale']=pd.cut(a.P,[3e10,1e11,1e12,np.inf],labels=['30–99B','100–999B','1T+'],right=False).astype('str')
a['y']=a.date.str.slice(0,4)
a["shots"]=a.shots.astype("string")
a.to_parquet(D/'evaluation.parquet',index=False)
def funnel(g,tag):
 return dict(stage=tag,rows=len(g),tables=g.source_file.nunique(),versions=g.version.nunique(),models=g.model.nunique())
u=a[a.date.between('2024-01-01','2026-12-25')&(a.P>=30e9)]
u.to_csv(D/'all30.csv.gz',index=False)
g=u[(u.source_file=='gpqa_diamond.csv')&u.mean_score.between(0,1)].copy()
g['point_score']=g.mean_score
g['mode']=g.version.str.extract('_(none|low|medium|high|xhigh|max)$',expand=False).fillna('unspecified')
g['score_low']=(g.mean_score-1.96*g.se).clip(0,1)
g['score_high']=(g.mean_score+1.96*g.se).clip(0,1)
g['source_published']=g.published
g.to_csv(R/'gpqa_all.csv',index=False)
g=g[g.valid_cost].copy()
rows=[]
for (k),q in g.groupby('model'):
 r=q.sort_values(['mean_score','version']).iloc[(len(q)-1)//2].copy()
 r['modes']=len(q);r['min_perf']=q.mean_score.min();r['max_perf']=q.mean_score.max()
 r['F6']=6*r.active*pd.to_numeric(r.tokens_text,errors='coerce')
 rows.append(r)
p=pd.DataFrame(rows);p.to_csv(R/'gpqa_panel.csv',index=False)
out=[funnel(x,l) for x,l in [(a,'all'),(a[a.model.notna()],'unique_identity'),(u,'30B_2024'),(u[u.valid_cost],'matched_cost'),(u[u.screen=='matched'],'and_metadata_score'),(u[(~u.external)&u.valid_cost&u.mean_score.notna()],'first_party_mean'),(u[(u.source_file=='gpqa_diamond.csv')&u.mean_score.notna()],'GPQA'),(g,'GPQA_F'),(g[g.op_only],'GPQA_ops'),(g[g.op_only&g.post.notna()&g.ft.notna()],'GPQA_ops_both_stages_disclosed')]]
print(pd.DataFrame(out).to_string(index=False))
pd.DataFrame(out).to_csv(R/'flow.csv',index=False);a.groupby('screen').size().to_csv(R/'rejections.csv')
print(p.groupby('scale').size());print('year groups',p.groupby('y').size().to_dict())
print(p[['model','F','active','P','confidence','op_only','mean_score']].sort_values('F').head(9).to_string(index=False))
for col in ['scale','y']:
 print(p.groupby(col).op_only.sum())
for k,t in [('eci','eci_scores.csv'),('eci_input','processed_data_for_eci.csv')]:
 raw('epoch_capabilities_index/'+t).to_parquet(D/(k+'.parquet'),index=False)
c=raw('epoch_capabilities_index/eci_scores.csv')
ec=c.merge(b,left_on='Model',right_on='model',validate='m:1')
ec=ec[(ec.P>=3e10)&ec.published.between('2024-01-01','2026-12-25')]
ec.to_csv(R/'eci30.csv',index=False)
print('eci',len(ec),sum(ec.F>0),ec.model.nunique())
