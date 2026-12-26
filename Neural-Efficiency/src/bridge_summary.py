from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
p=Path('results')
a=pd.read_csv(p/'e07_curves.csv')
w=pd.read_csv(p/'e07_pairs.csv')
assert len(w)==24 and w.groupby('depths').seed.nunique().min()==3
assert a.groupby(['depths','seed']).idx.nunique().max()==1
assert a.groupby(['depths','seed','skip']).step.nunique().min()==16
h=w.groupby('depths').agg(gain=('gain','mean'),low=('gain','min'),high=('gain','max'),p48=('public_48','mean'),p100=('public_100','mean'),p43=('public_43','mean'),positive=('gain',lambda x:(x>0).sum())).reset_index()
h['blocks']=h.depths.map(lambda s:sum(map(int,s.split(','))))
h=h.sort_values('blocks')
h.to_csv(p/'e07_transfer.csv',index=False)
print(h.round(3).to_string(index=False))
for c in ['p48','p100','p43']:
    print(c,'mae',abs(h[c]-h.gain).mean(),'sign',(h[c]*h.gain>0).sum(),'rho',spearmanr(h[c],h.gain).statistic)
# Terminal accuracy at equal MAC budget; paired seeds, no extrapolation. 
hits=[]
for (D,s),g in a.groupby(['depths','seed']):
    c=g.groupby('skip').cost.max().min()
    j=dict(depths=D,seed=s,cap=c)
    for side,u in g.groupby('skip'):
        u=u.sort_values('step');y=u.err.to_numpy()
        ok=y<=20
        ix=np.flatnonzero(ok[1:]&ok[:-1])
        j['first_'+str(side)]=u.cost.iloc[ix[0]] if ix.size else np.nan
        j['confirm_'+str(side)]=u.cost.iloc[ix[0]+1] if ix.size else np.nan
        j['at_cap_'+str(side)]=np.interp(np.log(c),np.log(u.cost.to_numpy()[1:]),y[1:])
    hits.append(j)
d=pd.DataFrame(hits)
d['ratio']=d.first_0/d.first_1;d['confirmation_ratio']=d.confirm_0/d.confirm_1
d['gain']=d.at_cap_0-d.at_cap_1
d.to_csv(p/'e07_hits.csv',index=False)
print(d[['first_0','first_1','ratio','confirmation_ratio']].count().to_dict())
print(d.groupby('depths')[['gain','ratio','confirmation_ratio']].mean().round(3))
public=pd.read_csv(p/'nds_pairs.csv.gz').query('widths=="16,32,64"')
v=d.groupby('depths').median(numeric_only=True).reset_index().merge(public,on='depths',validate='1:1')
v['transfer_factor']=v.factor_20/v.ratio
v.to_csv(p/'e07_public_cost.csv',index=False)
# Preserve the full curves and also coarsen the public observations to the same fractional training checks.
archive=np.load('data/nds100.npz')
lookup=dict(zip(archive['job'].tolist(),range(len(archive['job']))))
M=archive['error_pct']
def hits(c,e):
    ok=e<=20
    i=np.flatnonzero(ok[:-1]&ok[1:])
    return np.nan if not len(i) else c[i[0]]
results=[]
for label,scale in [('same_fraction',100/16875),('same_examples',128/50000),('same_epochs',48/16875)]:
    for (depth,seed),u in a.groupby(['depths','seed']):
        entry=dict(scale=label,depths=depth,seed=seed)
        for skip,g in u.groupby('skip'):
            g=g.sort_values('step')
            epoch=np.rint(scale*g.step.to_numpy()).astype(int)
            keep=(epoch>0)&(np.abs(epoch-scale*g.step.to_numpy())<=.50)
            ix=np.flatnonzero(keep)
            # Keep one server checkpoint closest to each public integer epoch, no interpolation.
            ix=np.array([min(ix[epoch[ix]==k],key=lambda i:abs(k-scale*g.step.iloc[i])) for k in np.unique(epoch[ix])])
            j=g.job.iloc[0]
            y=M[lookup[j],epoch[ix]-1]
            pub_per_step=g.published_proxy.iloc[-1]/g.step.iloc[-1]/128
            entry['server'+str(skip)]=hits(g.cost.to_numpy()[ix],g.err.to_numpy()[ix])
            entry['paper'+str(skip)]=hits(epoch[ix]*50000*pub_per_step,y)
            entry['checks']=len(ix)
        results.append(entry)
x=pd.DataFrame(results)
x['server']=x.server0/x.server1;x['paper']=x.paper0/x.paper1
x.to_csv(p/'e07_grids.csv',index=False)
for label,w in x.groupby('scale'):
    q=w.dropna(subset=['server','paper'])
    print(label,len(q),q.depths.nunique(),q.checks.min(),q.server.median(),q.paper.median(),(q.paper/q.server).median())
