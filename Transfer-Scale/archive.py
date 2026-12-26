import pandas as pd,numpy as np,zipfile,glob,hashlib
from pathlib import Path
def save(d,name):
 print(name,d.shape);d.to_csv('data/'+name+'.csv.gz',index=False,float_format='%.13g')
def zread(fn,s):
 z=zipfile.ZipFile('raw/'+fn+'.zip')
 return pd.read_csv(z.open(next(k for k in z.namelist() if k.endswith(s))))
m=zread('models','all_ai_models.csv')
c='Training compute (FLOP)'
m['decade']=m['Publication date'].str[:4].fillna("0").astype(int)//10*10
m['op']=m['Training compute estimation method'].isin(['Operation counting','Reported','Reported,Operation counting','Operation counting,Reported'])&m[c].gt(0)
m['strict']=m.op&m.Confidence.eq('Confident')
m['two_bounds']=m['Training compute lower bound'].gt(0)&m['Training compute upper bound'].gt(0)
m['tight']=m.two_bounds&(m['Training compute upper bound']/m['Training compute lower bound']<=1.01**2)
m['training']=m[c].gt(0)
print(m.groupby('decade').agg(rows=('Model','size'),params=('Parameters','count'),cost=('training','sum'),op=('op','sum'),strict=('strict','sum'),bounds=('two_bounds','sum'),tight=('tight','sum')).to_csv())
m.groupby('decade').agg(rows=('Model','size'),params=('Parameters','count'),cost=('training','sum'),op=('op','sum'),strict=('strict','sum'),bounds=('two_bounds','sum'),tight=('tight','sum')).to_csv('results/decades.csv')
save(m,'models')
z=zipfile.ZipFile('raw/bench.zip')
meta=pd.read_csv(z.open('benchmark_metadata.csv'));save(meta,'bench_meta')
save(pd.read_csv(z.open('model_metadata.csv')),'versions')
arr=[]
for k in z.namelist():
 if '/' in k or not k.endswith('.csv') or 'metadata' in k:continue
 d=pd.read_csv(z.open(k))
 label=meta[meta.source_file==k]
 target=label.score_column.iloc[0] if len(label)==1 else ''
 h=d.reindex(columns=['Model version','Organization','Release date',c,'Source','Source link','Shots','id','mean_score','stderr','Logs']).copy()
 h['file']=k;h['source_row']=np.arange(len(h))+2;h['official_field']=target
 h['official_value']=pd.to_numeric(d[target],errors='coerce') if target in d else np.nan
 h['external']=k.endswith('external.csv')
 arr.append(h)
b=pd.concat(arr,ignore_index=True)
print(b.groupby('external').agg(files=('file','nunique'),obs=('file','size'),models=('Model version','nunique'),score=('official_value','count'),cost=(c,'count')))
print('both',(b.official_value.notna()&b[c].notna()).sum())
save(b,'evaluations')
a=[]
for k in glob.glob('raw/results*.csv'):
 d=pd.read_csv(k,thousands=',');d['suite']=Path(k).stem;a.append(d)
p=pd.read_csv(glob.glob('raw/benchmark-infer*.csv')[0])[['model','infer_img_size','infer_gmacs','param_count']].rename(columns={'model':'base','param_count':'profile_params'})
t=pd.concat(a,ignore_index=True)
t['base']=t.model.str.split('.').str[0]
p=p.drop_duplicates().drop_duplicates(['base','infer_img_size'],keep=False)
t=t.merge(p,how='left',left_on=['base','img_size'],right_on=['base','infer_img_size'],validate='m:1')
for col in ['param_count','profile_params','infer_gmacs','top1']:t[col]=pd.to_numeric(t[col],errors='coerce')
print(t[t.param_count.isna()][['model','suite']].head())
t['match']=t.img_size.eq(t.infer_img_size)&(t.param_count/t.profile_params-1).abs().le(.01)&t.infer_gmacs.gt(0)
print('timm',t.model.nunique(),t.suite.nunique(),t.match.sum());save(t,'timm')
save(pd.read_csv('raw/historic.csv'),'history')
save(zread('analyzing-chinchilla','svg_extracted_data.csv'),'chinchilla')
save(zread('robotic-manipulation-compute','Robotics Models.csv'),'robotics')
z=zipfile.ZipFile('raw/olmo.zip')
r=[]
for k in z.namelist():
 if 'ladder-runs/' not in k or not k.endswith('.csv'):continue
 d=pd.read_csv(z.open(k))
 d['run']=Path(k).stem
 r.append(d)
save(pd.concat(r,ignore_index=True),'ladder')
