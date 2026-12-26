from pathlib import Path
import zipfile,pandas as pd,numpy as np, json,hashlib
R=Path('results')
z=zipfile.ZipFile('raw/amortizing-scaling-law-fitting-costs.zip')
raw=[];grids=[]
for f in z.namelist():
 if '/preprocessed/' not in f or not f.endswith('.csv'):continue
 x=pd.read_csv(z.open(f));x['file']=Path(f).stem;x['line']=x.index+2
 if 'N.1' in x:
  assert (x.N==x['N.1']).all();x=x.drop(columns='N.1')
 raw.append(x)
a=pd.concat(raw,ignore_index=True)
a['F6']=6.*a.N*a.D
a.to_parquet(R/'tuning.parquet',index=False)
b=a[np.isfinite(a.loss)&(a.loss>0)].groupby(['file','N','D','lr','gbsz'],as_index=False).loss.median()
for (k,n,d),g in b.groupby(['file','N','D']):
 if len(g)<4:continue
 v=g.loss
 grids.append(dict(panel=k,N=n,D=d,configs=len(g),best=v.min(),median=v.median(),improve_pct=100*(1-v.min()/v.median()),q25=v.quantile(.25),q75=v.quantile(.75),spread_pct=100*(v.quantile(.75)/v.quantile(.25)-1)))
q=pd.DataFrame(grids);q.to_csv(R/'recipe_control.csv',index=False)
print('tuning',len(a),len(b),q.groupby('panel').agg(n=('N','size'),median_improvement=('improve_pct','median'),med_spread=('spread_pct','median')).round(3))
h=pd.read_csv('raw/ho_local.csv');h['sheet_row']=h.index+2
for c in ['Parameters','Dataset Size']:h[c]=pd.to_numeric(h[c],errors='coerce')
ppl=['Perplexity ('+k+')' for k in ['WT103','WT2','PTB']]
h['v1_filter']=(h.Parameters>0)&(h['Dataset Size']>0)&(h['Include?']!=0)&(h['Outlier?']!=1)&h[ppl].notna().any(axis=1)
h['F6']=6*h.Parameters*h['Dataset Size'];h.to_csv(R/'ho_filter.csv',index=False)
u=h[h.v1_filter].melt(id_vars=['sheet_row','System','Year','Architecture','Parameters','Dataset Size','Training Compute','F6','Uses Cache','Tokenizer','Zero-shot?'],value_vars=ppl,var_name='task',value_name='ppl').dropna(subset='ppl')
u['loss_nats']=np.log(u.ppl.astype(float));u.to_csv(R/'ho_endpoints.csv',index=False)
print('ho',len(h),h.v1_filter.sum(),len(u),u['Training Compute'].notna().sum(),u.groupby('task').size())
c=pd.read_csv(R/'targets.csv');x=c.query('variant=="main"').pivot(index=['account','order','target'],columns='arm',values='cost')
x['lstm_gain']=x.lstm/x.modern;x['retro_gain']=x.retro/x.modern;x.to_csv(R/'C4_gains.csv');print(x.reset_index().query('target in [4.8,5.3]')[['account','order','target','lstm_gain','retro_gain']].round(2))
u=pd.read_csv(R/'exponents.csv');print(u.query('E==1.9 and omit>0 and account=="F"').groupby('arm').beta.agg(['min','max']))
s=pd.read_csv(R/'narang.csv');s=s[(s.params_M==223)&(s.ops_T==11.1)]
print('narang',len(s),sum(s.final<1.838),sum(s.final<=1.838*.99))
print(s.sort_values('final').head(5)[['name','final']])
q=pd.read_csv(R/'archspace_best.csv')
print('best cost proxy at matched loss')
for e in [3.4,3.2,3.,2.9,2.8]:
 f=[np.interp(np.log(e),np.log(g.loss)[::-1],np.log(g.budget)[::-1]) for _,g in q.groupby('arm')];print(e,np.exp(f[0]-f[1]))
