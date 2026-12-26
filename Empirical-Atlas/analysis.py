import numpy as np,pandas as pd,itertools
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
rng=np.random.default_rng(1213)
def save(df,f):
 df.to_csv('analysis/'+f+'.csv',index=False,float_format='%.9g')
def med_ci(x):
 x=np.asarray(x)
 return np.quantile(np.median(x[rng.integers(len(x),size=(1500,len(x)))],axis=1),[.025,.975])
d=pd.read_csv('data/nds.csv.gz',low_memory=False)
print('NDS',len(d),d.job.nunique(),d.arch_id.nunique(),(d.epochs!=d.recorded_epochs).sum())
assert d.drop_duplicates('job').shape==d.drop_duplicates(['job','error']).shape
save(d.groupby('space').agg(n=('job','size'),median_error=('error','median'),median_MACs=('MACs','median'),median_params=('params','median'),epochs=('epochs','median')).reset_index(),'nds_groups')
def ds(f):return d.loc[d.space==f].copy()
a,b=ds('Vanilla'),ds('ResNet')
q=a.merge(b,on=['depths','widths','blocks','lr','wd','momentum','schedule','seed','epochs'],suffixes=('_plain','_res'),validate='1:1')
q['gain']=q.error_plain-q.error_res
q['extra']=q.MACs_res/q.MACs_plain-1
q['diff_train']=q.train_error_plain-q.train_error_res
q['min_gain']=q.min_error_plain-q.min_error_res
q['err_red']=1-q.error_res/q.error_plain
q['stratum']=pd.cut(q.blocks,[0,10,20,30,999],labels=['3-10','11-20','21-30','31+'])
save(q.drop(columns=['network_res','network_plain']),'nds_pairs')
r=[]
for tag,h in [('all',q),('mac1%',q[q.extra<=.01]),('mac1%+params1%',q[(q.extra<=.01)&(abs(q.params_res/q.params_plain-1)<=.01)]),('both <20 error',q[q[['error_plain','error_res']].max(axis=1)<20]),*q.groupby('stratum',observed=True)]:
 r.append([tag,len(h),h.gain.median(),*med_ci(h.gain),h.gain.gt(0).mean(),h.extra.median(),h.diff_train.median(),h.min_gain.median(),h.err_red.median(),h.error_plain.median(),h.error_res.median()])
r=pd.DataFrame(r,columns='group n med_pp lo hi win mac_extra train_pp best_pp relative_reduction err_plain err_res'.split())
print(r.round(4).to_string(index=False));save(r,'nds_summary')
rep=[]
for f in ['Vanilla','ResNet']:
 m=pd.concat([ds(f+'_rng'+str(i)).set_index('arch_id').error.rename(i) for i in (1,2,3)],axis=1).dropna()
 lr=ds(f+'_lr-wd').set_index('arch_id')
 base=ds(f).set_index('arch_id')
 rep.append([f,len(m),m.std(axis=1).median(),(m[1]-m[2]).abs().median(),spearmanr(m[1],m[2]).statistic,len(base.index.intersection(lr.index)),(lr.error-base.error).abs().median(),(lr.error-base.error).median(),spearmanr(lr.error,base.error.reindex(lr.index)).statistic])
 for g in (1,2,3):
  assert (m[g].notna()).all()
 assert (m[1]==base.error.loc[m.index]).all()
rep=pd.DataFrame(rep,columns='model seeds_n med_std med_abs_diff rho12 hp_n hp_med_abs_diff hp_med_diff hp_rho'.split())
print(rep.to_string(index=False));save(rep,'nds_noise')
# Alternative adjustment for budget: exact MAC bin, widths free. No per-row reweighting.
u=pd.concat([a,b]);u['bin']=np.floor(8*np.log2(u.MACs/1e6))
t=u.groupby(['bin','space']).error.agg(['median','size']).unstack().dropna()
t=t[t['size'].min(axis=1)>=50];print('budget bins',len(t),(t['median'].Vanilla>t['median'].ResNet).sum(),(t['median'].Vanilla-t['median'].ResNet).median())
t.columns=['_'.join(x) for x in t.columns];save(t.reset_index(),'nds_budget')
# NB201, exclude zero edges & no learned convolution. All graphs now have four paths.
n=pd.read_csv('data/nb201.csv.gz')
x=n.query('zero==0 and n1+n3>0 and task!="cifar10-valid"').copy()
assert x.groupby(['task','bag']).MFLOPs.nunique().max()==1
assert x.groupby(['task','bag']).params_M.nunique().max()==1
r=[];pairs=[];pred=[]; cv=[]
for task,g in x.groupby('task'):
 g=g.copy().sort_values('id').reset_index(drop=True)
 # variance split and within-bag IQR
 sub=g.groupby('bag').filter(lambda l:len(l)>=20)
 w=sub.groupby('bag').acc
 iqr=w.quantile(.75)-w.quantile(.25)
 r.append([task,len(g),len(iqr),iqr.median(),np.average(iqr,weights=w.size()),1-(g.acc-g.groupby('bag').acc.transform('mean')).var()/g.acc.var(),g.acc.median()])
 # matched swaps, identical counts and all edges live. Compare direct edge 03 against inner edge 12, robustness against remaining positions
 ix=g.set_index('id')
 for s,i in ix.iterrows():
  for j in (2,0,1,4,5):
   if s[3] not in 'sp' or s[j] not in 'ab':continue
   a=list(s);a[3],a[j]=a[j],a[3];o=''.join(a);z=ix.loc[o]
   pairs.append([task,s,o,i.bag,j,s[3],s[j],i.MFLOPs,i.acc-z.acc,i.train_acc-z.train_acc,z.loss-i.loss])
 # out-of-group prediction: hold out entire multisets of operators, not random instances
 feats=['MFLOPs','params_M','n1','n3','pool','skip']
 u=g[feats].copy()
 for label,extra in [('size',[]),('counts',[]),('paths',['no_conv_paths','paths3','deepest','shortest','sumdepth','direct_skip','spatial_depth']),('positions',[])]:
  X=u.iloc[:,:2].copy() if label=='size' else g[feats+extra].copy()
  if label=='positions':
   for i in range(6):
    for op in 'absp':X[f'e{i}{op}']=(g.id.str[i]==op).astype(int)
  y=g.acc.to_numpy(); estimates=np.zeros(len(g))
  for tr,ts in GroupKFold(n_splits=5).split(X,y,g.bag):
   fit=ExtraTreesRegressor(n_estimators=120,random_state=829,min_samples_leaf=3,n_jobs=3).fit(X.iloc[tr],y[tr])
   estimates[ts]=fit.predict(X.iloc[ts])
  cv.append([task,label,len(g),np.mean(abs(estimates-y)),1-np.sum((estimates-y)**2)/np.sum((y-y.mean())**2),spearmanr(estimates,y).statistic])
  g[label+'_prediction']=estimates
 pred.append(g[['id','task','acc','bag']+[a+'_prediction' for a in ['size','counts','paths','positions']]])
r=pd.DataFrame(r,columns='task n bags20 median_IQR weighted_IQR R2_counts_descriptive med_acc'.split())
print(r);save(r,'nb_variation')
u=pd.DataFrame(pairs,columns='task direct alternative bag position op_direct op_else MFLOPs gain_pp train_pp loss_gain'.split())
save(u,'nb_pairs')
summary=[]
for (task,j,op,other),v in u.groupby(['task','position','op_direct','op_else']):
 summary.append([task,j,op,other,len(v),v.gain_pp.median(),v.gain_pp.gt(0).mean(),v.train_pp.median(),v.loss_gain.median(),v.groupby('bag').gain_pp.median().gt(0).mean()])
r=pd.DataFrame(summary,columns='task position op_direct op_else n median_pp win train_pp loss_gain positive_bag_frac'.split())
print(r[r.position==2].round(4).to_string(index=False));save(r,'nb_swap_summary')
print('aligned',u[(u.position==2)&(u.op_direct=='s')].pivot(index='direct',columns='task',values='gain_pp').corr(method='spearman'))
save(pd.concat(pred),'nb_holdout')
cv=pd.DataFrame(cv,columns='task model n MAE_pp R2 spearman'.split());print(cv.round(4));save(cv,'nb_holdout_scores')
