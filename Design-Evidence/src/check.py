from predict import *
from pathlib import Path
R=Path('results');f=pd.read_csv(R/'chen_fineweb_ladders.csv')
d,b,g,y='deep_vanilla','untied_2','deep_vanilla_grow','untied_grow'
out=[]
for tag,targets in [('observed',f[f.arm==y].val_loss),('grid',np.arange(28,34)/10)]:
 for metric in ['log','linear']:
  for j in [None,*f.index[f.arm.isin([d,b,g])]]:
   for t in targets:
    phat=prediction(f,d,b,g,t,metric,j);actual=np.exp(at(f,y,t,metric))
    out.append(dict(sample=tag,metric=metric,omit_row=0 if j==None else j+2,loss=t,pred=phat,truth=actual,ape=100*abs(phat/actual-1)))
u=pd.DataFrame(out);u.to_csv(R/'stress.csv',index=False)
print(u.query('omit_row==0').groupby(['sample','metric']).ape.agg(['count','mean','max']))
print(u.query('omit_row>0 and metric=="log" and sample=="observed"').groupby('omit_row').ape.agg(['count','mean','max']).groupby('count')['mean'].agg(['size','min','max']))
x=pd.read_csv(R/'targets.csv').query('variant=="main" and account=="F" and order==1').dropna()
u=x.merge(x[x.arm=='modern'],on='target',suffixes=('','_new')).query('arm!="modern"').copy()
u['exposure_gain']=u.exposure/u.exposure_new;u['gain']=u.cost/u.cost_new;u['price_gain']=u.gain/u.exposure_gain
u.to_csv(R/'decomposition.csv',index=False);print(u.query('arm=="lstm" and target in [4.8,5.3]')[['target','exposure_gain','price_gain','exposure','exposure_new']])
# Restrict to exactly shared recorded exposure ticks in C4, compare best loss under same cap.
c=pd.read_parquet(R/'C4.parquet').dropna(subset=['F','loss','tokens']);out=[]
for lim in [1e15,3e15,1e16,3e16,1e17]:
 q=c[(c.F<=lim)&(c.tokens>0)&c.arm.isin(['lstm','modern','retro'])].sort_values(['loss','F']).drop_duplicates(['tokens','arm'])
 z=q.pivot(index='tokens',columns='arm',values='loss').dropna().reset_index();z['cap']=lim;out.append(z)
p=pd.concat(out);p.to_csv(R/'same_tokens.csv',index=False)
print(p.groupby('cap').agg({'tokens':['size','min','max']}));print(p[p.cap==1e16].tail(2))
print(pd.read_csv(R/'transport.csv').groupby('arm').nfit.max())
# crosswalk not union
import duckdb
c=duckdb.connect('../Unified-Study/study.duckdb',read_only=True)
a=c.sql("select * from aligned.history where track='T6_Language_Ho2024'").df()
q=pd.read_csv(R/'ho_endpoints.csv');q['benchmark']=q.task.str.extract(r'\((.*)\)')
q=q.rename(columns=dict(System='model_name',Year='year',ppl='metric_value'))
key=['model_name','year','benchmark','metric_value']
for t in [a,q]:t['occurrence']=t.groupby(key).cumcount()
x=q.merge(a,on=key+['occurrence'],how='outer',indicator=True);print(x._merge.value_counts(),x.occurrence.max());x.to_csv(R/'crosswalk.csv',index=False)
print(x.loc[x._merge!='both',key].head())
