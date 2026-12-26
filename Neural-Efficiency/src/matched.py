"""Controlled comparisons with an equal budget cap and an unseen-context audit. No training."""
import numpy as np,pandas as pd,hashlib,json
from pathlib import Path
from cost import read
from followup import summarize
R=Path('results')
x=pd.concat([read(k).assign(study=k) for k in ('e10','e11')],ignore_index=True)
x=x[x.step>0].copy()
assert not x.duplicated(['ds','n','h','L','opt','res','lr','seed','step']).any()
keys=['ds','n','h','L','opt','seed']
out=[]
for budget in (1,2,4,6):
    for price in ('ref','mm'):
        a=x[x[price]*x.step<=budget*1e9].copy()
        assert a.job.nunique()==2688
        a['used']=a[price]*a.step/1e9
        for mode in ('latest','early'):
            z=a if mode=='early' else a[a.step==a.groupby('job').step.transform('max')]
            w=z.sort_values(['val','step','lr']).drop_duplicates(keys+['res'])
            p=w[w.res==0].merge(w[w.res==1],on=keys,suffixes=('_p','_r'),validate='1:1')
            p['gain']=p.test_p-p.test_r
            assert len(p)==672
            assert (p.idx_hash_p==p.idx_hash_r).all() and (p.subset_hash_p==p.subset_hash_r).all()
            p['budget']=budget;p['mode']=mode;p['price']=price
            out.append(p)
a=pd.concat(out)
a.to_csv(R/'matched_pairs.csv.gz',index=False)
def save(d,fields,name):
    h=d.pivot(index=fields+['h','seed','opt'],columns='L',values='gain').reset_index()
    h['gain']=h[10]-h[2]
    s=summarize(h,fields)
    s.to_csv(R/(name+'.csv'),index=False)
    return s
s=save(a,['ds','n','price','budget','mode'],'matched')
print(s.query('price=="ref"').pivot(index=['ds','n','mode'],columns='budget',values='mean').round(3))
print('max price sensitivity',abs(s[s.price=='ref']['mean'].values-s[s.price=='mm']['mean'].values).max())
with np.load('data/letters_wt.npz') as data:
    X,U=[data['arr_'+str(k)].argmax(-1).astype('uint8').copy() for k in [0,4]]
assert hashlib.sha256(Path('data/letters_wt.npz').read_bytes()).hexdigest()==json.loads(Path('data/wtinfo.json').read_text())['sha']
pair=[]
for study in ('e10','e11'):
    d=pd.read_csv(R/(study+'_stop_pairs.csv.gz'))
    for (seed,n),h in d[(d.ds=='text')&(d.method=='512')].groupby(['seed','n']):
        ids=np.random.default_rng(43117+seed).permutation(len(X))[:n]
        assert (h.subset_hash_0==hashlib.sha256(ids.tobytes()).hexdigest()).all()
        assert (h.subset_hash_0==h.subset_hash_1).all()
        seen=set(map(bytes,X[ids]))
        mask=np.array([bytes(u) not in seen for u in U])
        for row in h.itertuples():
            def bits(job):
                with np.load(Path('data')/study/(job+'.npz')) as f:return f['test_bits'].astype(float)
            diff=bits(row.job_0)-bits(row.job_1)
            assert abs(diff.mean()-row.gain)<1e-4
            for label,index in [('all',np.ones_like(mask)),('unseen',mask),('seen',~mask)]:
                pair.append(dict(seed=seed,n=n,h=row.h,opt=row.opt,L=row.L,subset=label,count=index.sum(),gain=diff[index].mean()))
p=pd.DataFrame(pair)
p.to_csv(R/'context_pairs.csv.gz',index=False)
s=save(p,['n','subset'],'context')
print(p.groupby(['n','subset'])['count'].mean())
print(s.round(4))
