"""Read-only analysis. Restrict contrasts to complete validation selection panels."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
def load(name):
    e1=name=='e01'
    P=Path('data')/name
    if not P.exists():return
    code=hashlib.sha256(Path('src/'+('experiment' if e1 else 'residual')+'.py').read_bytes()).hexdigest()
    meta=[];rows=[];bad=[]
    for f in sorted(P.glob('*.npz')):
        with np.load(f,allow_pickle=False) as d:
            m=json.loads(str(d['meta'])); a=d['rows']
            assert m['code']==code and f.stem==m['job']
            assert d['trace'].shape==(m['steps'],3) and a[-1,0]==m['steps'] and np.all(np.diff(a[:,0])>0)
            if not np.isfinite(a).all() or not np.isfinite(d['trace']).all():
                bad.append(f.stem);continue
            for key,i in [('test',3),('val',1)]:
                assert abs(d[key+'_bits'].mean()-a[-1,i])<1e-4
            meta.append(m);rows.extend([[m['job'],*x] for x in a])
    M=pd.DataFrame(meta)
    if M.empty:return
    Path('results/'+name+'_failures.json').write_text(json.dumps(bad))
    M.to_csv('results/'+name+'_meta.csv.gz',index=False)
    a=pd.DataFrame(rows,columns=['job','step','val','ve','test','te'])
    a.to_csv('results/'+name+'_curve.csv.gz',index=False)
    d=a.merge(M,on='job',validate='m:1')
    d['F']=d.ref*d.step;d['F_matrix']=d.mm*d.step
    axis=['ds','seed','h','n','perm','g'] if e1 else ['ds','seed','h','L','opt','res']
    keys=axis+['step']
    B=d[d.step.isin([32,64,128,256,512,1024] if e1 else [32,64,128,256,512])].copy()
    B=B[B.groupby(keys).job.transform('size')==(3 if e1 else 2)]
    win=B.sort_values(['val','lr']).drop_duplicates(keys).copy()
    if win.empty:return
    win.to_csv('results/'+name+'_selected.csv.gz',index=False)
    if e1:
        control=win[win.g==win.P];test=win[win.g==1]
    else:
        control=win[win.res==0];test=win[win.res==1]
    paired=control.merge(test,on=axis[:-1]+['step'],suffixes=('_0','_1'),validate='1:1')
    assert (paired.idx_hash_0==paired.idx_hash_1).all() and (paired.F_matrix_0==paired.F_matrix_1).all()
    paired['gain']=paired.test_0-paired.test_1
    paired['acc_gain']=100*(paired.te_0-paired.te_1)
    paired.to_csv('results/'+name+'_paired.csv.gz',index=False)
    if paired.empty:return
    # Average seeds last. Each draw resamples whole seeds with conditions matched.
    rng=np.random.default_rng(47398)
    out=[]
    def add(h,label,contrast,col='gain'):
        x=h.groupby('seed')[col].mean().to_numpy()
        if len(x)==0:return
        v=rng.choice(x,size=(5000,len(x))).mean(1)
        out.append(dict(ds=ds,group=label,contrast=contrast,n=len(x),mean=x.mean(),low=np.quantile(v,.025),high=np.quantile(v,.975),positive=sum(x>0)))
    for ds,b in paired.groupby('ds'):
        b=b[b.groupby('seed').job_0.transform('size')==(6*2*2*(2 if ds=='cifar' else 3) if e1 else 5*3*2*2)]
        if b.empty:continue
        if e1:
            for k,a in [('overall',b),*b.groupby('h'),*b.groupby('n')]:
                a=a.copy();a['perm_diff']=np.where(a.perm==0,2*a.gain,-2*a.gain)
                add(a[a.perm==0],k,'natural');add(a[a.perm==1],k,'permuted');add(a,k,'interaction','perm_diff')
        else:
            for k,a in [('overall',b),*b.groupby('opt')]:
                a=a[a.step==512].copy()
                for l,r in a.groupby('L'):add(r,k,'depth'+str(l))
                a['interaction']=np.where(a.L==2,-3*a.gain,np.where(a.L==10,3*a.gain,0))
                add(a,k,'interaction','interaction')
    s=pd.DataFrame(out)
    if len(s):
        s.to_csv('results/'+name+'_effects.csv',index=False)
        print(s.loc[s.group=='overall'].round(4).to_string(index=False))
    print(name,len(meta),len(bad),'failed')
if __name__=='__main__':
    for name in (sys.argv[1:] or ['e01','e02']):load(name)
