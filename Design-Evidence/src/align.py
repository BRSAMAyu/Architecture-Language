from predict import *
from pathlib import Path
R=Path('results')
# harmonize comparisons without pooling loss scales
out=[]
def record(id,scope,ref,arm,budget,target,cost,method,ledger,control):
 out.append([id,scope,ref,arm,budget,target,cost,budget/cost,method,ledger,control])
for v in pd.read_csv(R/'decomposition.csv').itertuples():
 record('origin','C4',v.arm,'modern',v.cost,v.target,v.cost_new,'first_recorded','minibatch profiler scaled','corpus')
for v in pd.read_csv(R/'chen_gains.csv').itertuples():
 if v.ref!=v.arm:record('2609.19107','FineWeb',v.ref,v.arm,v.B,v.target,v.cost,'log_interp','author train','corpus')
for v in pd.read_csv(R/'smelt_fit.csv').itertuples():
 record('2609.01343','SMELT S'+str(v.sparsity),'standard','looped',v.budget*v.gain,np.nan,v.budget,('extrapolated' if v.budget>1e21 else 'paper_fit'),'author train','matched approximate')
a=pd.read_csv(R/'archspace_best.csv').rename(columns=dict(budget='compute_flops',loss='val_loss'))
for t in np.arange(28,35)/10:
 base,cand=[np.exp(at(a,k,t)) for k in ['OLMo3','Qwen3.5']]
 if np.isfinite([base,cand]).all():record('2611.17332','Dolma3','OLMo3','Qwen3.5',base,t,cand,'log_interp','nominal train','corpus')
pd.DataFrame(out,columns='study protocol reference candidate Fref target Fcand gain estimator ledger matched'.split()).to_csv(R/'effects.csv',index=False)
# Stronger check: targets fixed by baseline alone, both candidate interpolation knots strictly unseen.
s=[]
def test(d,ref,id):
 tr=d[d.compute_flops<=1e19];te=d[d.compute_flops>1e19]
 for arm in d.arm.unique():
  if arm==ref: continue
  z=tr[tr.arm==ref].sort_values('compute_flops').copy()
  z['p']=at(tr,arm,z.val_loss);z=z.dropna()
  if len(z)<2:continue
  x=np.log(z.compute_flops/1e18);y=np.log(z.compute_flops)-z.p
  for row in te[te.arm==ref].itertuples():
   trend=np.polyval(np.polyfit(x,y,1),np.log(row.compute_flops/1e18))
   f=at(te,arm,row.val_loss)
   for method,estimate in [('trend',trend),('last',y.iloc[-1]),('mean',y.mean()),('unit',0)]:
    p=row.compute_flops/np.exp(estimate)
    s.append([id,arm,ref,len(x),method,row.compute_flops,row.val_loss,p,np.exp(f),100*abs(p/np.exp(f)-1)])
test(a,'OLMo3','2611.17332')
test(pd.read_csv(R/'chen_fineweb_ladders.csv'),'vanilla','2609.19107')
s=pd.DataFrame(s,columns='study arm ref nfit method B loss pred truth ape'.split());s.to_csv(R/'external.csv',index=False)
print(s.groupby(['study','method']).ape.agg(['size','count','mean','max']))
print(s.query('method=="trend"').groupby('arm').ape.mean())
# Diagnose deviations from historical track in source sheet
z=pd.read_csv(R/'crosswalk.csv');h=pd.read_csv(R/'ho_filter.csv')
m=h.melt(id_vars=['System','Year','sheet_row','Include?','Outlier?','v1_filter','Parameters','Dataset Size','Inferred_compute (6ND)','Training Compute'],value_vars=['Perplexity ('+k+')' for k in ['WT103','WT2','PTB']],var_name='t',value_name='metric_value').dropna(subset=['metric_value'])
m['benchmark']=m.t.str.extract(r'\((.*)\)');m=m.rename(columns={'System':'model_name','Year':'year','sheet_row':'source_row','Training Compute':'reported'})
key=['model_name','year','benchmark','metric_value']
w=z.merge(m,on=key,how='left',validate='many_to_one')
print(w.groupby('_merge').agg(n=('source_row','size'),matched=('source_row','count'),include=('Include?','sum'),outlier=('Outlier?','sum'),reported=('reported','count')))
print(w[w._merge=='left_only']['Inferred_compute (6ND)'].value_counts().head())
w.to_csv(R/'sheet_audit.csv',index=False)
a=pd.read_csv(R/'effects.csv')
q=pd.read_csv(R/'mechanisms.csv').dropna()
q=q[~((q.ref=='van')&(q.arm=='dep_grow')&(q.protocol=='FineWeb')&(q.metric=='val_loss'))]
# keep only genuinely additional arms / tasks, not higher-precision redraws
q=q[~((q.protocol=='FineWeb')&(q.metric=='val_loss')&q.arm.isin(['dep','deep_van_grow','dep_grow','k1_glr']))]
z=q.rename(columns={'ref':'reference','arm':'candidate'})
z['protocol']=z.protocol+'_'+z.metric;z['study']='2609.19107';z['estimator']='log_interp';z['ledger']='author train';z['matched']='corpus'
z=z.replace({'reference':{'van':'vanilla','deep_van':'deep_vanilla'},'candidate':{'dep_grow':'untied_grow'}})
a=pd.concat([a,z[a.columns]],ignore_index=True)
assert np.allclose(a.Fref/a.Fcand,a.gain)
a['saving']=1-1/a.gain
a.to_csv(R/'effects.csv',index=False)
print(a.groupby(['protocol','estimator']).size())
