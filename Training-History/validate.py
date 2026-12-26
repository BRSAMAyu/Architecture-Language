import pandas as pd, numpy as np,json
from pathlib import Path
def save(d,s):d.to_csv('results/'+s+'.csv',index=False,float_format='%.12g')
d=pd.read_csv('results/residual.csv');n=pd.read_csv('results/nds.csv.gz').set_index('job')
d['v']=d.job_v.map(n.acc);d['r']=d.job_r.map(n.acc)
assert np.allclose(d.r-d.v,d.gap)
print('paired',d.groupby('depth_group')[['v','r','gap']].quantile([.1,.5,.9]).round(2))
a=[]
for k,g in d.groupby('depth_group'):
 for f in ['v','r']:
  a.append([k,f,len(g),*g[f].quantile([.1,.5,.9]),(g[f]<80).mean(),(g[f]<50).mean(),g[f].mean()])
save(pd.DataFrame(a,columns='blocks variant n p10 median p90 under80 under50 mean'.split()),'tails')
# OLMo independent cost-equivalent diagnostics
l=pd.read_csv('results/ladder.csv')
rs=[]
for k,g in l.groupby('shape'):
 a,b=g[g.run.str.contains('1xC')].loss
 u=g[~g.run.str.endswith('rerun')].sort_values('C')
 assert np.all(np.diff(u.loss)<0)
 ratio=np.exp(np.interp(b,u.loss[::-1],np.log(u.C[::-1])))/u.C.iloc[1]
 pred=u.loss.iloc[0]+np.log(u.C.iloc[1]/u.C.iloc[0])/np.log(u.C.iloc[2]/u.C.iloc[0])*(u.loss.iloc[2]-u.loss.iloc[0])
 cl=np.exp(np.interp(a,u.loss.values[[2,0]],np.log(u.C.values[[2,0]])))
 rs.append([k,a,b,ratio,abs(ratio-1),pred,cl/u.C.iloc[1]-1])
r=pd.DataFrame(rs,columns='shape orig rerun ratio abs_error pred_loss heldout_cost_error'.split());save(r,'repeat')
print(r.round(5))
# Historical latest screening. Preserve original scores without assignment to the cost scale.
pd.DataFrame([['Qwen-SFT',50.61,78.01],['Lafa IAC',28.05,71.11],['Lafa self-spec',36.59,72.71],['FloMoT fixed',40.24,71.95],['FloMoT IAC self-spec',51.83,78.39],['FloMoT IAC adaptive',52.44,78.85]],columns=['model','HumanEval','GSM8K']).assign(source='https://arxiv.org/pdf/2612.40371',location='Tables 1/4',date='2026-12-24',initial='Qwen3-0.6B',updates=120000,SFT_tokens=4.866e9,excluded='ancestor cost + divergent forward graphs').to_csv('results/dec24.csv',index=False)
a=pd.read_csv('data/ttt_curves.csv')
r=[]
for (task,ctx),g in a.groupby(['corpus','ctx_K']):
 p=g[g.method.isin(['TF','Mamba','TTT-Linear','TTT-MLP'])].copy()
 lo=p.groupby('method').training_FLOPs_est.min().max();hi=p.groupby('method').training_FLOPs_est.max().min()
 for f in [.25,.5,.75]:
  c=lo**(1-f)*hi**f
  for method,z in p.groupby('method'):
   z=z.sort_values('training_FLOPs_est')
   assert len(z)==4 and lo<c<hi
   pred=np.interp(np.log(c),np.log(z.training_FLOPs_est),np.log2(z.ppl_est))
   r.append([task,ctx,f,c,method,pred])
r=pd.DataFrame(r,columns='task ctx fraction budget method bits'.split()).pivot(index=['task','ctx','fraction','budget'],columns='method',values='bits').reset_index()
for k in ['Mamba','TTT-Linear','TTT-MLP']:r[k+'_gain']=r.TF-r[k]
save(r,'ttt')
print(r.query('fraction==0.5').round(4).to_string(index=False)[:1000])
z=pd.read_csv('results/paired.csv');print(z.query("budget=='288' and A=='Att4' and B=='MLP'")[['rule','gain']])
print(z.query("budget=='288' and A=='Experts' and B=='Att4'")[['rule','gain']])
o=pd.read_csv('results/overall.csv');print(o.query("budget=='sameD' and rule=='regular' and model in ['Att4','MLP']")[['model','work']])
ops=json.load(open('data/ops.json'))
for k,v in ops.items():
 x=pd.concat([pd.read_csv(f) for f in sorted(Path('data').glob(k+'*.csv'))])
 assert x.model.map({j:d['flops'] for j,d in v.items()}).eq(x.work_per_step).all()
 assert (x.steps*x.work_per_step==x.work).all()
 assert x.groupby(['model','option','seed']).size().eq(5).all()
 for key,rec in v.items():assert sum(rec['ops'].values())==rec['flops']
print('OK')
# Interior calibration only, train curvature on four other sizes. No extrapolation.
from scipy.optimize import minimize_scalar
l=l[~l.run.str.endswith('rerun')]
def cross(z,p):
 z=z.sort_values('C');c=z.C.to_numpy()[:3];y=z.loss.to_numpy()[:3]
 t=(y[1]-y[0])/(y[2]-y[0]);q=c[2]/c[0]
 mult=q**t if p==0 else (1+t*(q**(-p)-1))**(-1/p)
 return mult*c[0]/c[1]-1
gs=dict(list(l.groupby('shape')))
v=[]
for k,g in gs.items():
 power=minimize_scalar(lambda p:np.mean([np.log1p(cross(z,p))**2 for j,z in gs.items() if j!=k]),bounds=(.001,2),method='bounded').x
 v.append([k,power,cross(g,0),cross(g,power)])
b=pd.DataFrame(v,columns=['shape','power','log_err','pool_err']);save(b,'inverse_test')
print(b.round(5),b.abs(numeric_only=True) if False else b[['log_err','pool_err']].abs().mean())
a=pd.read_csv('data/ttt_curves.csv')
r=[]
for (task,ctx),g in a.groupby(['corpus','ctx_K']):
 for C in [1.2e19,3e19,6e19,1.2e20]:
  def calc(m):
   v=g[g.method==m].sort_values('training_FLOPs_est')
   if v.empty:return np.nan
   assert v.training_FLOPs_est.min()<C<v.training_FLOPs_est.max()
   return np.interp(np.log(C),np.log(v.training_FLOPs_est),np.log2(v.ppl_est))
  tf,ft,lt,mt,mb=map(calc,['TF','TF-ft','TTT-Linear','TTT-MLP','Mamba'])
  r.append([task,ctx,C,tf,ft,lt,mt,mb,tf-lt,ft-lt,tf-mb,tf-mt])
q=pd.DataFrame(r,columns='task ctx C TF ft lin mlp mamba gain_linear gain_linear_over_ft gain_mamba gain_mlp'.split());save(q,'ttt_fixed')
print(q[q.C==3e19].iloc[:,[0,1,8,9,10,11]].round(4))
