import numpy as np,pandas as pd
d=pd.read_csv('data/ttt_points.csv')
d['nominal_M']=np.where(d.method=='Mamba',np.array([130,370,790,1400])[d.scale_order-1],np.array([125,350,760,1300])[d.scale_order-1])
d['recipe_B_tokens']=np.where(d.method.isin(['Mamba','TF-ft']),np.nan,np.array([2.5,7,15,26])[d.scale_order-1])
d.to_csv('data/ttt_curves.csv',index=False)
def interp(x,a,b,how='log'):
 if x<min(a) or x>max(a):return np.nan
 return np.exp(np.interp(np.log(x),np.log(a),np.log(b))) if how=='log' else np.interp(x,a,b)
res=[];eq=[]
for (corpus,k),g in d.groupby(['corpus','ctx_K']):
 groups=dict(list(g.groupby('method')))
 for model,r in groups.items():
  c=r.training_FLOPs_est.to_numpy()
  p=r.ppl_est.to_numpy()
  assert (np.diff(c)>0).all() and (np.diff(p)<0).all()
  for target in ([7,8,9] if corpus=='Pile' else [10,11,12]):
   for how in ['log','linear']:
    cost=interp(target,p[::-1],c[::-1],how)
    v=groups['TF']
    ref=interp(target,v.ppl_est.to_numpy()[::-1],v.training_FLOPs_est.to_numpy()[::-1],how)
    res.append([corpus,k,model,target,how,cost,ref,ref/cost])
  for budget in (2e19,5e19,1e20):
   v=groups['TF']
   pred=interp(budget,c,p)
   ref=interp(budget,v.training_FLOPs_est,v.ppl_est)
   eq.append([corpus,k,model,budget,pred,ref,np.log2(ref/pred),interp(budget,c,p,'linear')])
t=pd.DataFrame(res,columns='corpus ctx_K method target_ppl interp cost TF_cost TF_over_cost'.split())
e=pd.DataFrame(eq,columns='corpus ctx_K method budget ppl TF_ppl saved_bits_vs_TF linear_ppl'.split())
t.to_csv('analysis/iso_quality.csv',index=False);e.to_csv('analysis/iso_compute.csv',index=False)
for h in ['log','linear']:
 print(t[(t.interp==h)&t.target_ppl.isin([10,7])].pivot(index=['corpus','ctx_K'],columns='method',values='TF_over_cost').round(3))
print(e[e.budget==1e20].pivot(index=['corpus','ctx_K'],columns='method',values='ppl').round(3))
print(t[(t.ctx_K==32)].pivot(index=['interp','target_ppl'],columns='method',values='cost')/1e19)
print(e[e.method.str.startswith('TTT-MLP')].head(12))
