import numpy as np, pandas as pd, re
from scipy.stats import spearmanr
from scipy.interpolate import PchipInterpolator
def save(df,name):df.to_csv('analysis/'+name+'.csv',index=False,float_format='%.9g')
d=pd.read_csv('data/catalog.csv')
def comp(name):return d[d.comparison==name]
# Same task comparisons only. Overlapping tasks are never counted as independent trials.
c=[]
for label,a,b in [('Bai','TCN','LSTM'),('Bai','gatedTCN','TCN'),('Bai','LSTM','RNN'),('Atari100k','DreamerV3','PPO'),('Atari100k','DreamerV3','TWM'),('Atari100k','DreamerV3','IRIS'),('Nemotron','Nemotron-H','Nemotron-T'),('Qwen1','GDN hybrid','Full attention'),('Qwen5','mHC (dynamic)','mHC (static)'),('SSD-hybrid','SSD+Attn','SSD'),('GDN2','Gated DeltaNet','Mamba2'),('GDN3','Gated DeltaNet-H1','Gated DeltaNet'),('Griffin','Griffin3','MQA3'),('Griffin','Hawk3','MQA3'),('LRA','BigBird','Transformer'),('LRA','Linear Trans.','Transformer')]:
 g=comp(label);p=g.pivot(index=['task','metric','better'],columns='model',values='value').dropna(subset=[a,b]).reset_index()
 p=p[~p.task.str.startswith('avg')];gain=(p[a]-p[b])*np.where(p.better=='lower',-1,1)
 c.append([label,a,b,len(p),(gain>0).sum(),(gain==0).sum(),(gain<0).sum()])
c=pd.DataFrame(c,columns='group A B outcomes A_wins ties B_wins'.split());print(c.to_string(index=False));save(c,'contrasts')
# Empirical cost threshold; min cost OBSERVED reaching quality, not fitted lower bound.
e=[]
for t,g in comp('ViT-JFT').groupby('task'):
 for level in ([80,82,84,85,86,87] if t=='ImageNet' else np.unique(g.value)):
  for family,f in [('ResNet','ResNet'),('ViT','ViT'),('Hybrid','R50x')]:
   q=g[(g.value>=level)&g.model.str.startswith(f)].sort_values('work')
   if not q.empty:
    z=q.iloc[0];e.append([t,level,family,z.model,z.value,z.work])
v=pd.DataFrame(e,columns='task target family model observed pretrain_FLOPs'.split())
save(v,'vit_threshold');print(v[v.task=='ImageNet'].pivot(index='target',columns='family',values='pretrain_FLOPs')/1e18)
d=pd.read_csv('data/ttt_curves.csv')
rr=[]
for (task,k),g in d.groupby(['corpus','ctx_K']):
 for target in ([7,8,9] if task=='Pile' else [10,11,12]):
  for model,r in g.groupby('method'):
   p=r.ppl_est.to_numpy()[::-1];x=r.training_FLOPs_est.to_numpy()[::-1]
   if not (min(p)<=target<=max(p)): continue
   rr.append([task,k,target,model,min(x[p<=target]),max(x[p>target],default=np.nan),np.exp(PchipInterpolator(np.log(p),np.log(x))(np.log(target)))])
q=pd.DataFrame(rr,columns='corpus ctx_K target method lowest_observed_reaching highest_observed_miss pchip_cost'.split());save(q,'observed_costs')
print(q.query('ctx_K==32 and target==10'))
t=pd.read_csv('analysis/iso_quality.csv')
r=t.pivot(index=['corpus','ctx_K','target_ppl','interp'],columns='method',values='cost').reset_index()
r['best_TF']=r[['TF','TF-ft']].min(axis=1)
for model in ['TTT-Linear','TTT-MLP','Mamba']:
 r[model+'_gain']=r.best_TF/r[model]
save(r,'strong_baseline')
print(r.query('ctx_K==32')[['target_ppl','interp','TTT-Linear_gain','TTT-MLP_gain']])
# Compare depth and width jointly: split by median depth in each tight budget bin
d=pd.read_csv('data/nds.csv.gz',low_memory=False)
d=d[d.space.isin(['Vanilla','ResNet'])].copy()
d['bin']=np.floor(8*np.log2(d.MACs/1e6))
d['width_geo']=np.exp(d.widths.str.split(',',expand=True).astype(float).apply(np.log).mean(axis=1))
outs=[]
for (f,b),g in d.groupby(['space','bin']):
 if len(g)<50:continue
 z=g.blocks.median();l=g[g.blocks<z];h=g[g.blocks>z]
 if min(len(l),len(h))<10:continue
 outs.append([f,b,len(g),l.error.median(),h.error.median(),h.error.median()-l.error.median(),h.blocks.median()-l.blocks.median(),h.width_geo.median()/l.width_geo.median(),h.MACs.median()/l.MACs.median()])
a=pd.DataFrame(outs,columns='model bin n shallow_err deep_err penalty depth_diff width_ratio cost_ratio'.split());save(a,'width_depth')
print(a.groupby('model').median().T,a.groupby('model').penalty.agg(['size',lambda x:(x>0).sum()]))
u=pd.read_csv('analysis/nb_holdout.csv');rows=[]
for task,g in u.groupby('task'):
 for name,sl in [('all',g),('top50',g[g.acc>=g.acc.median()]),('top10',g[g.acc>=g.acc.quantile(.9)])]:
  for m in ['size','counts','paths','positions']:
   y=sl.acc;f=sl[m+'_prediction']
   rows.append([task,name,m,len(sl),abs(f-y).mean(),spearmanr(f,y).statistic])
p=pd.DataFrame(rows,columns='task subset model n MAE rho'.split());save(p,'nb_hard')
print(p[p.subset=='top10'].round(3))
# Recompute swap contrasts excluding pooling on all six edges.
pairs=pd.read_csv('analysis/nb_pairs.csv')
r=[]
for (task,j,op,other),g in pairs.groupby(['task','position','op_direct','op_else']):
 v=g[~g.bag.str.contains('p')]
 if len(v): r.append([task,j,op,other,len(v),v.gain_pp.median(),(v.gain_pp>0).mean()])
r=pd.DataFrame(r,columns='task position direct other n median_pp win'.split());save(r,'nb_nopool');print(r.query('other=="b" and position==0'))
# Pairwise order recovery inside a fixed multiset. Tied scores are excluded; tied predictions earn half.
from itertools import combinations
sl=[]
for (task,bag),g in u.groupby(['task','bag']):
 if len(g)<2:continue
 i,j=np.triu_indices(len(g),1)
 def diff(v):
  a=g[v].to_numpy()
  return a[i]-a[j]
 y=diff('acc')
 for m in ['counts','paths','positions']:
  delta=diff(m+'_prediction')
  for cut in (0,1.0):
   keep=abs(y)>cut
   if not keep.any(): continue
   x=delta[keep]*y[keep]
   sl.append([task,bag,m,cut,len(x),sum(x>0),sum(x==0),np.mean((1+np.sign(x))/2)])
s=pd.DataFrame(sl,columns='task bag model gap_gt_pp pairs correct pred_ties accuracy'.split());save(s,'nb_order_per_bag')
stats=s.groupby(['task','model','gap_gt_pp']).agg(bags=('bag','size'),macro=('accuracy','mean'),pairs=('pairs','sum'),correct=('correct','sum'),ties=('pred_ties','sum')).reset_index()
stats['micro']=(stats.correct+.5*stats.ties)/stats.pairs
save(stats,'nb_order');print(stats.round(4))
# Cross-task transfer, same architectures but no target task observations
g=u.pivot(index=['id','bag'],columns='task',values='acc')
ct=g-g.groupby(level='bag').transform('mean')
save(ct.corr(method='spearman').reset_index(),'nb_transfer')
print(ct.corr(method='spearman'))
