"""Reuse sealed W512 self/test curves. One pre-existing common LR, not per-model test selection."""
from pathlib import Path
import numpy as np,pandas as pd,torch as t,hashlib
from frozen_zoo import build_model
t.set_num_threads(1)
root=Path('data/atg');r=Path('results')
X=[]
for p in sorted(root.glob('run*/*curves.csv')):
    x=pd.read_csv(p)
    X.append(x.assign(source=p.parent.name,sha=hashlib.sha256(p.read_bytes()).hexdigest()))
d=pd.concat(X,ignore_index=True).query('task=="W512" and lr==0.001')
plan=pd.concat([pd.read_csv(f) for f in (root/'server_8h_v02').glob("matrix*.csv")],ignore_index=True)
d=d.merge(plan[['job','scale','model_id','seed','lr']],on=['job','model_id','seed','lr'],validate='m:1')
assert set(d.scale)=={'base'} and set(d.seq_len)=={512}
assert d.job.nunique()==60 and d.model.nunique()==20 and d.groupby('model').seed.nunique().min()==3
assert not d.duplicated(['model','seed','step']).any()
audit=[]
for mid,g in d.groupby('model_id'):
    t.manual_seed(891)
    m=build_model(int(mid),'W512','base').eval()
    with t.no_grad():
        x=t.randint(0,256,(2,512));x[:,0]=256
        y=m(x).float()
        for cutoff in (31,253,481):
            z=x.clone();z[:,cutoff:]=t.randint(0,256,z[:,cutoff:].shape)
            after=m(z).float()
            delta=(y[:,:cutoff]-after[:,:cutoff]).abs().max().item()
            audit.append(dict(model=g.model.iloc[0],model_id=mid,params=sum(p.numel() for p in m.parameters()),split=cutoff,delta=delta))
a=pd.DataFrame(audit);a.to_csv(r/'w512_causality.csv',index=False)
print('max prefix drift',a.delta.max())
assert a.delta.max()<1e-4
rows=[]
for job,g in d.sort_values('step').groupby('job'):
    u=g.iloc[0]
    assert u.step==0 and (g.exposure==g.step*16384).all() and (g.actual_f==g.step*g.actual_f.iloc[1]/g.step.iloc[1]).all()
    assert np.isfinite(g.nll_bits).all() and (g.distinct_seen<=g.exposure).all()
    h=g[g.step>0];c=h.actual_f.iloc[0]/h.exposure.iloc[0]
    row=dict(model=u.model,seed=u.seed,job=job,source=u.source,sha=u.sha,cost_per_byte=c,params=int(a[a.model==u.model].params.iloc[0]))
    for k in [1,2,5]:
        for axis,b in [('exposure',{1:2**20,2:2**23,5:2**24}[k]),('actual_f',k*1e13)]:
            x=h[axis].to_numpy()
            assert x.min()<=b<=x.max()
            label=('B' if axis=='exposure' else 'F')+str(k)
            i=np.searchsorted(x,b,side='right')-1
            row[label]=np.interp(np.log(b),np.log(x),h.nll_bits)
            row[label+'_previous']=h.nll_bits.iloc[i]
            row[label+'_coverage']=x[i]/b
            row[label+'_unique']=h.distinct_seen.iloc[i]/h.exposure.iloc[i]
    for k in (4,3.5,3,2.5,2):
        m=(h.nll_bits<=k).to_numpy();j=np.flatnonzero(m[1:]&m[:-1])
        for lab,i in [('first',0),('confirm',1)]:
            row[lab+str(k)]=h.actual_f.iloc[j[0]+i] if len(j) else np.nan
            row['bytes_'+lab+str(k)]=h.exposure.iloc[j[0]+i] if len(j) else np.nan
    rows.append(row)
x=pd.DataFrame(rows)
x.to_csv(r/'w512_panel.csv',index=False)
z=x.groupby('model').median(numeric_only=True)
for k in (4,3.5,3,2.5,2):
    z['n'+str(k)]=x.groupby('model')['first'+str(k)].count()
z=z.sort_values('F5')
z.to_csv(r/'w512_summary.csv')
print(z[['params','cost_per_byte','F5','F5_previous','B5','B5_previous','n3','n2.5','n2']].round(3).to_string())
print('min unique fractions',x.filter(regex='unique').min().min())
print('ranks',z.F5.corr(z.B5,method='spearman'))
print(z.loc[['LSTM','Transformer-4H','MoE-2of8','Transformer-1H','Modern-TF'],['first3','bytes_first3','confirm3','first2.5','confirm2.5']])
