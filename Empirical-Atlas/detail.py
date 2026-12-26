import pandas as pd,numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
def save(df,name):df.to_csv('analysis/'+name+'.csv',index=False,float_format='%.9g')
d=pd.read_csv('data/nds.csv.gz',low_memory=False)
d=d[d.space.isin(['Vanilla','ResNet'])].copy()
d['bin']=np.floor(8*np.log2(d.MACs/1e6))
r=[]
for k in [0,.1,.25,.5]:
 for target in [7,8,9,10]:
  z=[k,target]
  for f in ['Vanilla','ResNet']:
   t=d[d.space==f]
   if not k:
    h=t[t.error<=target].MACs
    z.append(h.min()/1e6)
   else:
    h=t[t.bin.isin(pd.read_csv('analysis/nds_budget.csv').bin)].groupby('bin').error.quantile(k)
    z.append(2**((h[h<=target].index.min()+1)/8))
  r.append(z+[z[2]/z[3]])
a=pd.DataFrame(r,columns='quantile error_target plain_MMAC res_MMAC plain_over_res'.split());save(a,'nds_crossing'); print(a.round(2))
d=pd.read_csv('data/catalog.csv')
r=[]
for i in range(4):
 g=d[(d.comparison=='Slim300B-'+str(i))&(d.task=='SlimPajama')].set_index('model')
 for m in g.index:
  r.append([i,m,g.loc[m,'nominal_M'],g.loc[m,'value'],g.loc['Llama','value'],np.log2(g.loc['Llama','value']/g.loc[m,'value'])])
sl=pd.DataFrame(r,columns='scale model M ppl Llama_ppl saved_bits_vs_Llama'.split());save(sl,'slim');print(sl.query('model=="xLSTM[1:0]"'))
d=pd.read_csv('data/nb201.csv.gz')
x=d.query('zero==0 and n1+n3>0 and task!="cifar10-valid"').copy()
base=['MFLOPs','params_M','n1','n3','pool','skip']
sub={'bypass':['direct_skip','no_conv_paths'],'depth':['deepest','shortest','sumdepth'],'spatial':['paths3','spatial_depth']}
out=[]
for task,g in x.groupby('task'):
 g=g.copy().sort_values('id').reset_index(drop=True)
 for label,col in [('direct',['direct_skip']),*sub.items(),*[(f'without_{key}',sum([v for k,v in sub.items() if k!=key],[])) for key in sub]]:
  X=g[base+col]
  y=g.acc.to_numpy(); f=np.zeros(len(g))
  for tr,ts in GroupKFold(n_splits=5).split(X,y,g.bag):
   fit=ExtraTreesRegressor(n_estimators=120,random_state=829,min_samples_leaf=3,n_jobs=4).fit(X.iloc[tr],y[tr])
   f[ts]=fit.predict(X.iloc[ts])
  out.append([task,label,np.mean(abs(y-f))])
s=pd.DataFrame(out,columns='task extra MAE_pp'.split());save(s,'nb_ablation');print(s.pivot(index='extra',columns='task',values='MAE_pp'))
