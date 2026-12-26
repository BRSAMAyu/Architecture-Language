"""Cross-study and cross-time diagnostics for the observational ImageNet compilation."""
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
d=pd.read_csv('data/history.csv.gz')
# Broad, auditable name-based groupings are not precise architecture annotations.
d['mixer']='attention'
d.loc[list(range(34))+[35,39,59,60,76,99,100,101,107,108,112],'mixer']='conv'
d.loc[[69,70,72],'mixer']='mlp'
d.loc[[37,40,41,44,45,56,57,61,62,67,71,75,83,84,85,86,102,103,104,105,106],'mixer']='mixed'
d.loc[[111],'mixer']='other'
d['source']=d.url.str.replace(r'^https?://arxiv.org/(abs|pdf)/','',regex=True).str.replace(r'(v\d+)?(\.pdf)?$','',regex=True)
d.loc[d.model_name.str.startswith('VGG'),'source']='1409.1556'
d['flag']=np.where(d.model_name.str.contains('ensemble'),'ensemble',np.where(d.final_compute_estimate.isna(),'missing work',np.where(d.parameter_count.isna(),'missing size',np.where(d.extra_data.eq(1),'external','ok'))))
d.to_csv('results/history.csv',index=False)
rows=[]
for subset,keep in [('all',['external','ok']),('standard',['ok'])]:
 h=d[d.flag.isin(keep)].copy()
 h['lnC']=np.log(h.final_compute_estimate);h['lnN']=np.log(h.parameter_count);h['lnD']=np.log(h.nr_training_images)
 x=pd.concat([h[['lnC','lnN','lnD','year']],pd.get_dummies(h.mixer,prefix='group',dtype=float)],axis=1)
 y=h.top_1_error
 print(subset,len(h),h.source.nunique())
 for split in ['paper','mixer','future']:
  labs=h.source if split=='paper' else h.mixer if split=='mixer' else h.year
  for v in labs.unique():
   te=h.index[labs==v];tr=h.index[labs<v] if split=='future' else h.index[labs!=v]
   if split=='future' and (len(tr)<10 or v<2017):continue
   if split=='future':tr=tr[~h.loc[tr].source.isin(h.loc[te].source)]
   if len(tr)<5:continue
   for tag,cols in [('compute',['lnC']),('structure_budget',[k for k in x if k not in ['lnD','year']]),('with_data',[k for k in x if k!='year']),('with_year',list(x))]:
    scaler=StandardScaler().fit(x.loc[tr,cols])
    w=1/h.loc[tr].groupby('source').source.transform('size')
    m=Ridge(alpha=1).fit(scaler.transform(x.loc[tr,cols]),y.loc[tr],sample_weight=w)
    xte=x.loc[te,cols].copy()
    if 'lnD' in cols:xte['lnD']=xte.lnD.clip(x.loc[tr,'lnD'].min(),x.loc[tr,'lnD'].max())
    z=m.predict(scaler.transform(xte))
    for j,guess in zip(te,z):rows.append([subset,split,tag,j,h.source[j],h.year[j],h.mixer[j],y[j],guess,abs(guess-y[j])])
r=pd.DataFrame(rows,columns='sample split method row paper year group error predicted abs_pp'.split())
r.to_csv('results/history_hold.csv',index=False)
q=r.groupby(['sample','split','method','paper']).abs_pp.mean().groupby(level=[0,1,2]).mean().unstack()
print(q.round(3).to_string())
print(r.query('sample=="all" and split=="future" and method=="structure_budget"').groupby('year').abs_pp.agg(['mean','size']))
