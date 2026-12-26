import numpy as np,pandas as pd
rng=np.random.default_rng(20261225)
def save(d,s):d.to_csv('results/'+s+'.csv',index=False,float_format='%.12g')
d=pd.read_csv('data/nds.csv.gz',low_memory=False)
x=d[~d.space.str.contains('_')].copy()
assert x.groupby(['space','arch_id']).size().eq(1).all()
for k,v in dict(lr=.1,wd=.0005,momentum=.9,schedule='cos',epochs=100,recorded_epochs=100).items():assert x[k].eq(v).all()
x['F']=6*50000*x.epochs*x.MACs;x['acc']=100-x.error
x[['job','space','arch_id','params','MACs','epochs','F','acc']].to_csv('results/nds.csv.gz',index=False)
print('primary',len(x))
rs=[]
for f in [1.05,1.1,1.2]:
 for shift in [0,.5]:
  for p in [False,True]:
   y=x.copy()
   y['cbin']=np.floor(np.log(y.MACs)/np.log(f)+shift)
   y['pbin']=np.floor(np.log(y.params)/np.log(f)+shift) if p else 0
   g=y.groupby(['cbin','pbin','space']).acc.agg(['size','median','mean',lambda a:a.quantile(.9)]).rename(columns={'<lambda_0>':'q90'}).reset_index()
   n=g.groupby(['cbin','pbin'])['size'].transform('min')
   g=g[(n>=5)&(g.groupby(['cbin','pbin']).space.transform('size')==x.space.nunique())].copy()
   if f==1.05 and shift==0:save(g,'bins'+str(int(p)))
   for k,h in g.groupby('space'):
    rs.append([f,shift,p,k,len(h),h['size'].sum(),x.loc[x.space.eq(k),'acc'].median(),h['median'].mean(),h['mean'].mean(),h.q90.mean()])
r=pd.DataFrame(rs,columns='width shift size_control space bins retained raw_med standard_med standard_mean standard_q90'.split())
save(r,'standard')
print(r.query('width==1.05 and shift==0').round(3).to_string(index=False))
u=x[x.space=='Vanilla'].merge(x[x.space=='ResNet'],on=['widths','depths'],suffixes=['_v','_r'],validate='1:1')
u=u.assign(gap=u.acc_r-u.acc_v,c=u.F_r/u.F_v,p=u.params_r/u.params_v)
u['depth_group']=pd.qcut(u.blocks_v,3,duplicates='drop')
save(u[['job_v','job_r','depths','widths','blocks_v','depth_group','F_v','F_r','params_v','params_r','gap','c','p']],'residual')
a=[]
for lim in [1.06,1.01,1.005]:
 h=u[(u.c<=lim)&(u.p<=lim)]
 for k,g in [('all',h),*h.groupby('depth_group',observed=True)]:
  z=g.gap.to_numpy()
  if len(z)==0:continue
  lo,hi=np.quantile(np.median(rng.choice(z,(3000,len(z))),axis=1),[.025,.975])
  a.append([lim,str(k),len(z),(z>0).mean(),np.median(z),lo,hi,z.mean(),g.c.median(),g.p.median()])
a=pd.DataFrame(a,columns='limit blocks n win median low high mean cost_ratio parameter_ratio'.split())
save(a,'residual_stats')
print(a.round(4).to_string(index=False))
# Historical ImageNet sensitivity. Equal-weight anchors within each source. Mutual contribution of papers via leave-one-out.
v=pd.read_csv('data/vision.csv').query('flag=="ok"').copy()
v['acc']=100-v.top_1_error
old=v[v.year<=2016];new=v[v.year>=2019]
t=old.merge(new,how='cross',suffixes=['_old','_new'])
for k,name in [('final_compute_estimate','cost'),('parameter_count','param')]:
 t[name]=np.exp(np.abs(np.log(t[k+'_new']/t[k+'_old'])))
t['gain']=t.acc_new-t.acc_old
t['same_resolution']=t.input_size_test_old==t.input_size_test_new
t=t[t.cost<=1.5]
save(t,'cv_pairs')
a=[]
for lim in [1.1,1.25,1.5]:
 for size in [False,True]:
  for same in [False,True]:
   b=t[(t.cost<=lim)&((not size)|(t.param<=1.25))&((not same)|t.same_resolution)]
   def effect(z):return z.groupby(['source_old','source_new']).gain.mean().groupby(level=0).mean().mean()
   vals=[effect(b[(b.source_old!=k)&(b.source_new!=k)]) for k in set(b.source_old)|set(b.source_new)]
   a.append([lim,size,same,len(b),b.source_old.nunique(),b.source_new.nunique(),effect(b),pd.Series(vals).min(),pd.Series(vals).max()])
r=pd.DataFrame(a,columns='cost_limit param_limit_1_25 same_resolution pairs papers_old papers_new gain omit_min omit_max'.split())
save(r,'cv_stats')
print(r.round(3).to_string(index=False))
