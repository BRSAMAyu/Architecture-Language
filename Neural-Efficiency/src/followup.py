from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from evaluate import load
out=Path("results")
def gather(name,script):
    root=Path("data")/name
    H=hashlib.sha256(Path("src/"+script+".py").read_bytes()).hexdigest()
    meta=[];data=[]
    for f in sorted(root.glob('*.npz')):
        with np.load(f) as z:
            m=json.loads(str(z['meta']));a=z['rows']
            assert m['code']==H and m['job']==f.stem
            assert len(z['trace'])==a[-1,0]==m['steps'] and np.isfinite(a).all() and np.isfinite(z['trace']).all()
            for i,var in [(1,'val'),(3,'test')]:assert abs(a[-1,i]-z[var+'_bits'].mean())<1e-4
            meta.append(m)
            data.extend([[f.stem,*r] for r in a])
    d=pd.DataFrame(data,columns=['job','step','val','ve','test','te'])
    a=pd.DataFrame(meta)
    if not len(a):return None
    d.to_csv(out/(name+'_curve.csv.gz'),index=False)
    a.to_csv(out/(name+'_meta.csv.gz'),index=False)
    return d.merge(a,on='job',validate='m:1')
def summarize(d,keys):
    rng=np.random.default_rng(17353)
    rows=[]
    for i,g in d.groupby(keys):
        a=g.groupby('seed').gain.mean().to_numpy()
        b=rng.choice(a,size=(5000,len(a))).mean(1)
        rows.append(dict(zip(keys,i))|dict(seeds=len(a),mean=a.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
    return pd.DataFrame(rows)
def e03():
    x=gather('e03','projected')
    if x is None:return
    a=pd.read_csv(out/'e01_selected.csv.gz').query('ds!="cifar"')
    keys=['ds','n','perm','seed','h','step']
    x=x[x.step.isin([32,64,128,256,512,1024])]
    x=x[x.groupby(keys+['power']).job.transform('size')==3]
    b=x.sort_values(['val','lr']).drop_duplicates(keys+['power'])
    b=pd.concat([b,a[a.g==1].assign(power=0)])
    p=a[a.g==a.P].merge(b,on=keys,suffixes=('_0','_1'),validate='1:m')
    assert (p.idx_hash_0==p.idx_hash_1).all() and (p.mm_0==p.mm_1).all()
    p['gain']=p.test_0-p.test_1
    p=p[p.groupby(['ds','seed']).job_0.transform('size')==216]
    p.to_csv(out/'e03_pairs.csv.gz',index=False)
    if not len(p):return
    z=summarize(p,['ds','perm','power'])
    print(z[z.perm==0].round(5).to_string(index=False))
    z.to_csv(out/'e03_effects.csv',index=False)
def e05():
    a=gather('e05','subset')
    if a is None:return
    b=pd.read_csv(out/'e02_selected.csv.gz').assign(n=3072)
    k=['ds','h','seed','opt','L','n']
    a=a[a.step==512];a=a[a.groupby(k+['res']).job.transform('size')==2]
    w=pd.concat([a.sort_values(['val','lr']).drop_duplicates(k+['res']),b[b.step==512]])
    p=w[w.res==0].merge(w[w.res==1],on=k,suffixes=('_0','_1'),validate='1:1')
    assert (p.idx_hash_0==p.idx_hash_1).all()
    p=p[p.groupby(['ds','seed']).job_0.transform('size')==36]
    p['gain']=p.test_0-p.test_1
    p.to_csv(out/'e05_pairs.csv.gz',index=False)
    if not len(p):return
    w=p.pivot(index=['ds','n','seed','opt','h'],columns='L',values='gain').reset_index()
    w['gain']=w[10]-w[2]
    z=summarize(w,['ds','n'])
    print(z.round(4).to_string(index=False))
    z.to_csv(out/'e05_effects.csv',index=False)
if __name__=='__main__':
    e03();e05()
