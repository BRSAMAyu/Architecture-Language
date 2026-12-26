"""Measure protocol spread conditional on fixed graph. Avoid treating right censoring as a failure time."""
from pathlib import Path
import pandas as pd,numpy as np
from itertools import combinations
R=Path('results')
m=pd.read_csv('data/nds_index.csv.gz',low_memory=False)
a=np.load('data/nds100.npz')
assert np.array_equal(a['job'],m.job)
Y=a['error_pct'].astype(float)
def hit(x,t):
    ok=x<=t
    y=ok[:,:-1]&ok[:,1:]
    return np.where(y.any(1),y.argmax(1)+1,np.nan)
def ratio(x,y):
    return np.exp(np.abs(np.log(x/y)))
def limit(y):
    y=np.sort(y,axis=1)
    return np.stack([(y>=v[:,None])&(y<=v[:,None]*1.01**2) for v in y.T],axis=0).sum(2).max(0)/y.shape[1]
summ=[];rerun=[];protocol=[];rep=[];lrpanel=[]
for sp in ['Vanilla','ResNet','DARTS']:
    b=m[m.space==sp].set_index('arch_id')
    z=m[m.space==sp+'_lr-wd'].set_index('arch_id')
    h=b.loc[z.index]
    assert b.index.is_unique and z.index.is_unique;assert (h[['params','MACs','seed','schedule','epochs','momentum']]==z[['params','MACs','seed','schedule','epochs','momentum']]).all().all()
    assert (h.lr==.1).all() and (h.wd==.0005).all()
    u=z[['job','depths','widths','lr','wd','params','MACs']].copy()
    u['fixed_job']=h.job;u['family']=sp
    u['err_fixed']=h.error;u['err_random']=z.error
    u['distance_decades']=np.maximum(abs(np.log10(u.lr/.1)),abs(np.log10(u.wd/.0005)))
    for t in (10,15,20,30):
        u['fixed_'+str(t)]=hit(Y[h.row],t)
        u['random_'+str(t)]=hit(Y[z.row],t)
        for name,mask in [('all',np.ones(len(u),bool)),('factor2',u.distance_decades<=np.log10(2)),('factor1.25',u.distance_decades<=np.log10(1.25))]:
            d=u[mask]
            x=d['fixed_'+str(t)].values;y=d['random_'+str(t)].values
            s=ratio(x,y)
            protocol.append(dict(space=sp,range=name,target=t,n=len(d),base=np.isfinite(x).sum(),altered=np.isfinite(y).sum(),both=np.isfinite(s).sum(),lost=(np.isfinite(x)&~np.isfinite(y)).sum(),gain=(~np.isfinite(x)&np.isfinite(y)).sum(),median=np.nanmedian(s),p90=np.nanquantile(s,.9),median_signed=np.nanmedian(y/x),err_med_abs=np.median(abs(d.err_fixed-d.err_random))))
    lrpanel.append(u)
    if sp=='DARTS':continue
    z=m[m.space==sp+'_rng2'].set_index('arch_id')
    rows=[b.loc[z.index],z,m[m.space==sp+'_rng3'].set_index('arch_id').loc[z.index]]
    for i,w in enumerate(rows):
        assert w.index.is_unique;assert (w.seed==i+1).all()
        assert (w[['params','MACs','lr','wd','schedule','epochs','momentum']]==z[['params','MACs','lr','wd','schedule','epochs','momentum']]).all().all()
    g=z[['depths','widths','MACs','params']].copy()
    g['family']=sp
    for i,w in enumerate(rows):
        g['job'+str(i+1)]=w.job
        g['err'+str(i+1)]=w.error
    for t in [10,15,20,30]:
        v=np.stack([hit(Y[w.row],t) for w in rows],axis=1)
        for j in range(3):g[f't{t}_s{j+1}']=v[:,j]
        n=np.isfinite(v).sum(1);v=v[n==3];std=np.log(v).std(1,ddof=1)
        # Cross seed: predict a held-out observed cost by the geometric mean of other two.
        q=np.stack([ratio(np.sqrt(v[:,j]*v[:,k]),v[:,i]) for i,j,k in [(0,1,2),(1,0,2),(2,0,1)]],axis=1)
        summ.append(dict(space=sp,target=t,n=len(g),always=sum(n==3),mixed=sum((n>0)&(n<3)),never=sum(n==0),oracle_coverage=limit(v).mean(),median=np.median(q),p90=np.quantile(q,.9),coverage=(q<=1.01).mean(),log_sd=np.median(std),identical=(v.min(1)==v.max(1)).mean()))
    rep.append(g)
    for key,k in m[m.space==sp+'_reruns'].groupby('arch_id'):
        assert len(k)==k.seed.nunique()==100
        for t in [10,15,20,30]:
            v=hit(Y[k.row],t);ok=v[np.isfinite(v)]
            rerun.append(dict(space=sp,arch=key,blocks=k.blocks.iloc[0],target=t,n=len(v),reached=len(ok),lo=np.quantile(ok,.1),med=np.median(ok),hi=np.quantile(ok,.9),coverage=limit(ok[None,:])[0],err_sd=k.error.std()))
S=pd.DataFrame(summ);S.to_csv(R/'nds_seed_floor.csv',index=False)
T=pd.DataFrame(protocol);T.to_csv(R/'nds_recipe_floor.csv',index=False)
F=pd.DataFrame(rerun);F.to_csv(R/'nds_rerun100.csv',index=False)
d=pd.concat(rep);d.to_csv(R/'nds_seed_panel.csv.gz')
pd.concat(lrpanel).to_csv(R/'nds_recipe_panel.csv.gz')
print(S[S.target==20].round(4).to_string(index=False))
print(T[T.target==20].round(3).to_string(index=False))
print(F[F.target==20].round(4).to_string(index=False))
p=d[d.family=='Vanilla'].merge(d[d.family=='ResNet'],on=['depths','widths'],validate='1:1',suffixes=('_p','_r'))
assert len(p)==94
for t in [10,15,20,30]:
    for i in [1,2,3]:p[f'm{t}_{i}']=p[f't{t}_s{i}_p']*p.MACs_p/(p[f't{t}_s{i}_r']*p.MACs_r)
    v=p[[f'm{t}_{i}' for i in [1,2,3]]].dropna().to_numpy()
    q=np.stack([ratio(np.sqrt(v[:,j]*v[:,k]),v[:,i]) for i,j,k in [(0,1,2),(1,0,2),(2,0,1)]],axis=1)
    print(t,len(v),np.median(q),np.quantile(q,.9),np.mean(q<=1.01),limit(v).mean(),np.mean(v.min(1)>1))
p.to_csv(R/'nds_seed_ratios.csv',index=False)
