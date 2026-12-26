import pandas as pd,numpy as np
b=pd.read_csv('data/evaluations.csv.gz')
v=pd.read_csv('data/versions.csv.gz').dropna(subset=['model_version'])
v=v.drop_duplicates('model_version',keep=False)
m=pd.read_csv('data/bench_meta.csv.gz').dropna(subset=['source_file']).set_index('source_file')
b['official_value']=b.official_value*b.file.map(m.scale)
c='Training compute (FLOP)'
b=b.merge(v[['model_version','model_group','training_compute_flop']],left_on='Model version',right_on='model_version',how='left',validate='m:1')
print(b.model_group.count(),b['Model version'].nunique())
b['disagree']=np.maximum(b[c]/b.training_compute_flop,b.training_compute_flop/b[c])>1.01
print('inconsistent',b.disagree.sum())
x=b[b.external&b['Model version'].notna()&b.official_value.between(0,1)&b.Source.notna()&b.Shots.notna()]
y=x.groupby(['file','Model version','Shots','Source']).official_value.median().reset_index()
h=y.groupby(['file','Model version','Shots']).official_value.agg(['min','max','size']).reset_index()
h=h[h['size']>1].copy();h['range']=h['max']-h['min']
print('reporter',len(h),h['file'].nunique(),h['range'].median(),(h.range>.01000001).sum())
print(h.groupby('file').range.agg(['size','median']).head(12))
h.to_csv('results/reporters.csv',index=False)
x=b[~b.external&b.model_group.notna()&b[c].gt(0)&b.mean_score.between(0,1)]
w=x.groupby(['file','model_group',c,'Model version']).mean_score.median().reset_index()
z=w.groupby(['file','model_group',c]).mean_score.agg(['min','max','size']).reset_index()
z=z[z['size']>1].copy();z['range']=z['max']-z['min']
print('version',len(z),z.file.nunique(),z.range.median(),(z.range>.01000001).sum())
z.to_csv('results/versions.csv',index=False)
a=b[b.external&b[c].gt(0)&b.official_value.between(0,1)&b.Shots.notna()&b.Source.notna()]
print('comparable',len(a),a.Source.nunique(),a.file.nunique())
print(a.groupby(['file','Source','Shots']).size().describe())
a.to_csv('results/external_cost.csv',index=False)
