"""Integrated success across log compute and a uniform risk window. No best-of-test selection."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
R=Path('results')
def window(Y,C,lo,hi,d0=10,d1=30):
    # Exact integral of the observed staircase. Last sample needs observed support >= hi.
    C=np.broadcast_to(C,Y.shape)
    assert C.min()>0 and np.all(np.diff(C,axis=1)>0) and np.all(C[:,0]<=lo) and np.all(C[:,-1]>=hi)
    z=np.log(np.clip(C,lo,hi))
    weight=np.diff(z,axis=1)
    assert np.allclose(weight.sum(axis=1),np.log(hi/lo))
    return (np.clip((d1-Y[:,:-1])/(d1-d0),0,1)*weight).sum(axis=1)
def rows():
    m=pd.read_csv('data/nds_index.csv.gz',low_memory=False)
    a=np.load('data/nds100.npz')
    assert np.array_equal(a['job'],m.job)
    return a['error_pct'].astype(float),m.set_index('job').row
def assess(x):
    x=np.log(x[np.isfinite(x).all(1)])
    pred=(x.sum(1,keepdims=True)-x)/2
    f=np.exp(abs(pred-x))
    within=np.mean(x.var(axis=1,ddof=1))
    between=x.mean(axis=1).var(ddof=1)-within/3
    return dict(n=len(x),median=np.median(f),p90=np.quantile(f,.9),coverage=(f<=1.01).mean(),rho=np.mean([spearmanr(pred[:,i],x[:,i]).statistic for i in range(3)]),between_sd=np.sqrt(max(0,between)),within_sd=np.sqrt(within),icc=between/(between+within))
def main():
    Y,idx=rows()
    pairs=pd.read_csv(R/'nds_pairs.csv.gz');E=np.arange(1,101)
    s=pd.read_csv(R/'nds_seed_panel.csv.gz')
    v=pd.read_csv(R/'nds_seed_ratios.csv')
    out=[]
    for h in [42,96]:
        p=window(Y[idx.loc[pairs.job_p]],E,2,h)
        q=window(Y[idx.loc[pairs.job_r]],E[None,:]*pairs.cost_ratio.to_numpy()[:,None],2,h)
        pairs['area'+str(h)]=np.exp(q-p)
        for sp,g in s.groupby('family'):
            t=np.stack([g[f't20_s{i}'] for i in [1,2,3]],1)
            a=np.stack([window(Y[idx.loc[g['job'+str(i)]]],E,2,h) for i in [1,2,3]],1)
            for method,x in [('threshold',t),('window_full',np.exp(-a)),('window_same',np.exp(-a)[np.isfinite(t).all(1)])]:
                out.append(dict(group=sp,hi=h,method=method,**assess(x)))
        b=[]
        for i in [1,2,3]:
            c=E[None,:]*(v.MACs_r/v.MACs_p).to_numpy()[:,None]
            b.append(np.exp(window(Y[idx.loc[v[f'job{i}_r']]],c,2,h)-window(Y[idx.loc[v[f'job{i}_p']]],E,2,h)))
            v[f'window{h}_{i}']=b[-1]
        b=np.stack(b,1)
        t=v[['m20_1','m20_2','m20_3']].values
        for method,x in [('threshold',t),('window_full',b),('window_same',b[np.isfinite(t).all(1)])]:
            out.append(dict(group='paired',hi=h,method=method,**assess(x)))
    pairs.to_csv(R/'nds_window.csv.gz',index=False)
    v.to_csv(R/'window_repeats.csv',index=False)
    d=pd.DataFrame(out)
    d.to_csv(R/'window_reliability.csv',index=False)
    print(d[(d.hi==42)|(d.group=='paired')].round(4).to_string(index=False))
    print('rank vs 20',pairs.factor_20.corr(pairs.area42,method='spearman'))
    print(pairs.groupby(pd.cut(pairs.blocks_p,[0,9,19,80]))[['area42','area96','factor_20']].median())
if __name__=='__main__':main()
