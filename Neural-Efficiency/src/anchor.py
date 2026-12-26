"""NDS full release to paired CIFAR test error curves. Never fits across source offsets."""
import numpy as np, pandas as pd, zipfile,json,hashlib
from pathlib import Path
R=Path('results')
source=Path('../Empirical-Atlas/sources/nds.zip')
meta=pd.read_csv('../Empirical-Atlas/data/nds.csv.gz',low_memory=False)
with source.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
m=pd.read_csv('../Empirical-Atlas/data/sources.csv')
assert m[m.iloc[:,0]=='nds.zip'].iloc[0,2]==digest
z=zipfile.ZipFile(source)
data=meta[~meta.space.str.endswith('_in')].copy()
assert (data.epochs.eq(100)&data.recorded_epochs.eq(100)).all()
data=data.sort_values(['space','subgroup','index'])
out=Path('data/nds100.npz')
if not out.exists():
    ids=[];ys=[]
    for space,grp in data.groupby('space'):
        raw=json.load(z.open('nds_data/'+space+'.json'))
        if isinstance(raw,list):raw={'all':raw}
        for sub,L in sorted(raw.items()):
            for r in L:
                ids.append(int(r['job_id']))
                ys.append(r['test_ep_top1'])
        del raw
    a=np.array(ys,dtype='float32')
    assert (data.job.to_numpy()==ids).all() and np.allclose(data.error,a[:,-1])
    dup=data.job.duplicated().to_numpy()
    good=np.isfinite(a).all(1)&(a>=0).all(1)&(a<=100).all(1)
    assert good.all()
    ids=np.array(ids)
    ref=dict(zip(ids[~dup],a[~dup]))
    assert all(np.array_equal(ref[i],seq) for i,seq in zip(ids[dup],a[dup]))
    np.savez_compressed(out,job=ids[~dup],error_pct=a[~dup],sha=digest)
curves=np.load(out)
assert str(curves['sha'])==digest
u=data.drop_duplicates('job').copy()
assert np.array_equal(curves['job'],u.job)
a=curves['error_pct'].astype(float)
u['row']=np.arange(len(u))
u['F_epoch_proxy']=6*50000*u.MACs
u.drop(columns=['network']).to_csv('data/nds_index.csv.gz',index=False)
print('NDS input, retained, checkpoints',len(data),len(u),a.size)
base=u[u.space.isin(['Vanilla','ResNet'])].copy()
assert (base.lr.eq(.1)&base.schedule.eq('cos')&base.wd.eq(.0005)&base.momentum.eq(.9)).all()
w=base[base.space=='Vanilla'].merge(base[base.space=='ResNet'],on=['depths','widths','seed'],suffixes=('_p','_r'),validate='1:1')
p=a[w.row_p];r=a[w.row_r]
cr=(w.MACs_r/w.MACs_p).to_numpy()
pr=(w.params_r/w.params_p).to_numpy()
z=w[['job_p','job_r','depths','widths','blocks_p','params_p','params_r','F_epoch_proxy_p','F_epoch_proxy_r']].copy()
z['cost_ratio']=cr;z['param_ratio']=pr
# Contrast on an exact common compute frontier with no interpolation. Last completed epoch <= budget.
for k in (4,8,16,32,48,64,100):
    z[f'gap_epoch{k}']=p[:,k-1]-r[:,k-1]
    # evaluate at k residual epochs (plain can afford >=k if costs ordered)
    z[f'gap_cap{k}']=p[np.arange(len(w)),np.minimum(100,np.floor(k*cr+1e-9).astype(int))-1]-r[np.arange(len(w)),np.minimum(100,np.floor(k+1e-9)*np.ones(len(w),int)).astype(int)-1]
assert cr.min()>=1
def hit(L,threshold):
    ok=L<=threshold
    both=ok[:,:-1]&ok[:,1:]
    return np.where(both.any(1),1+both.argmax(1),np.nan)
for t in (40,30,25,20,15,10):
    f=hit(p,t);g=hit(r,t)
    z[f'p_epoch_{t}']=f;z[f'r_epoch_{t}']=g
    z[f'factor_{t}']=f/g/cr
z.to_csv(R/'nds_pairs.csv.gz',index=False)
rng=np.random.default_rng(17353)
def stats(h):
    out={}
    for c in ('gap_epoch4','gap_epoch16','gap_epoch48','gap_epoch100','gap_cap48'):
        v=h[c].to_numpy()
        med=np.median(v[rng.integers(len(v),size=(2000,len(v)))],1)
        out.update({c:np.median(v),c+'_win':(v>0).mean(),c+'_lo':np.quantile(med,.025),c+'_hi':np.quantile(med,.975)})
    for t in (30,20,10):
        x=h[f'factor_{t}']
        out.update({f'median_{t}':x.median(),f'both_{t}':x.count(),f'plain_{t}':h[f'p_epoch_{t}'].count(),f'res_{t}':h[f'r_epoch_{t}'].count()})
    return out
summ=[]
for maskname,mask in [('all',cr>0),('within1pct',(cr<=1.01)&(pr<=1.01))]:
    for name,sub in [('all',cr>0),('shallow',z.blocks_p<=9),('mid',z.blocks_p.between(10,19)),('deep',z.blocks_p>=20),('9blocks',z.blocks_p==9)]:
        h=z[mask&sub]
        if len(h):summ.append(dict(stratum=maskname,depth=name,n=len(h),**stats(h)))
s=pd.DataFrame(summ);s.to_csv(R/'nds_summary.csv',index=False)
print(s[['stratum','depth','n','gap_epoch4','gap_epoch48','gap_epoch100','gap_cap48','both_20','median_20']].round(3).to_string(index=False))
v=pd.concat([pd.read_csv(f) for f in Path('data/atg').glob('run*/*curves.csv')])
v=v[(v.task=='V')&(v.step>0)].copy()
assert not v.duplicated(['job','step']).any()
v['err']=100*v.error_rate
v.to_csv(R/'atg_cifar.csv',index=False)
k=v[v.model_id.isin([7,8])].pivot(index=['lr','seed','actual_f','exposure'],columns='model_id',values='err').dropna().reset_index()
k['gap']=k[7]-k[8]
k.to_csv(R/'atg_residual_pairs.csv',index=False)
print(k.groupby(['lr','seed']).tail(1).to_string(index=False))
