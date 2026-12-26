# Primary E01 sensitivity: compare on identical non-matrix-adjusted or adjusted compute budgets.
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
R=Path('results')
def read(name):
    return pd.read_csv(R/(name+'_curve.csv.gz')).merge(pd.read_csv(R/(name+'_meta.csv.gz')),on='job',validate='m:1')
def cost(name):
    e1=name=='e01'
    a=read(name);a=a[a.step>0].copy()
    if e1:
        a=a[(a.ds!='cifar')&((a.g==1)|(a.g==a.P))].copy()
        a['res']=(a.g==1).astype(int)
        axes=['ds','seed','h','n','perm']
    else:axes=['ds','seed','h','opt','L']
    # Same training FLOPs up to the minimum cost attained by all paired curves, incl. per-step SGD/Adam and nonmatrix proxies.
    a['budget_step']=a.groupby(axes).ref.transform('min')
    a['effective_step']=a.step*a.ref/a.budget_step
    grid=np.array([32,64,128,256,512,1024] if e1 else [32,64,128,256,512])
    rows=[]
    for job,g in a.groupby('job'):
        d=g.iloc[0]
        x=g.effective_step.to_numpy()
        assert min(x)<=grid.min() and max(x)>=grid.max() and all(np.diff(x)>0)
        vx=np.interp(np.log(grid),np.log(x),g.val)
        tx=np.interp(np.log(grid),np.log(x),g.test)
        for i,k in enumerate(grid):
            rows.append([job,k,k*d.budget_step,vx[i],tx[i],d.res,d.lr,*[d[b] for b in axes]])
    b=pd.DataFrame(rows,columns=['job','step','F','val','test','res','lr']+axes)
    keys=axes+['step','F']
    w=b.sort_values(['val','lr']).drop_duplicates(keys+['res'])
    p=w[w.res==0].merge(w[w.res==1],on=keys,validate='1:1')
    p['gain']=p.test_x-p.test_y
    p.to_csv(R/(name+'_equal_ref.csv.gz'),index=False)
    print(name,p.groupby(['ds','perm'] if e1 else ['ds','L']).gain.mean().to_dict() if e1 else p[p.step==512].groupby(['ds','L']).gain.mean().to_dict())
    # Compare risks at fixed validation-selected endpoint LR over each full grid. Distinct from oracle over checkpoints.
    a=a.merge(w[w.step==grid[-1]][['job']],on='job',validate='m:1')
    hits=[]
    for job,g in a.groupby('job'):
        r=g.iloc[0]
        for th in ([2,1.5,1,.5] if e1 else [1.5]):
            ok=(g.test.to_numpy()<=th)
            if not e1:ok=ok[:-1]&ok[1:]
            indices=np.flatnonzero(ok)
            i=indices[0] if indices.size else -1
            lo=(g.step.iloc[i-1] if i>0 else 0) if i>=0 else g.step.max()
            hi=g.step.iloc[i] if i>=0 else np.nan
            hits.append([job,*[r[k] for k in axes],r.res,th,i>=0,lo*r.ref,hi*r.ref])
    h=pd.DataFrame(hits,columns=['job',*axes,'res','threshold','reached','prev_grid_F','first_grid_F'])
    h.to_csv(R/(name+'_hit.csv.gz'),index=False)
    both=h[h.res==0].merge(h[h.res==1],on=axes+['threshold'],validate='1:1')
    both['ratio']=both.first_grid_F_x/both.first_grid_F_y
    group=['ds','threshold','perm'] if e1 else ['ds','L']
    out=both.groupby(group).agg(n=('job_x','size'),plain=('reached_x','sum'),treated=('reached_y','sum'),both=('ratio','count'),median_ratio=('ratio','median')).reset_index()
    out.to_csv(R/(name+'_reach.csv'),index=False)
if __name__=='__main__':
    for name in ['e01','e02']:cost(name)
