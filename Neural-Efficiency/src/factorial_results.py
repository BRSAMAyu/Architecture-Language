import hashlib,json,torch as t,numpy as np,pandas as pd
from pathlib import Path
from window24 import rows,window
sha=lambda name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
known={sha('src/'+name) for name in ['factorial.py','factorial_v1.py']}
d=pd.read_csv('results/nds_pairs.csv.gz').query('widths=="16,32,64"')
Y,idx=rows();root=Path('data/e22')
checks=json.loads((root/'checksums.json').read_text())
assert len(checks)==48
trace=[];pairs=[];ag=set()
def load(p):return t.load(p,weights_only=True,map_location='cpu')
def score(ys,costs):
 r={}
 for j,(y,c) in enumerate(zip(ys,costs)):
  hit=np.where((y[1:]<=20)&(y[:-1]<=20))[0]
  r['first'+str(j)]=c[hit[0]] if hit.size else np.nan
  r['confirm'+str(j)]=c[hit[0]+1] if hit.size else np.nan
 r['ratio']=r['first0']/r['first1'];r['confirm']=r['confirm0']/r['confirm1']
 p=window(np.stack(ys),np.stack(costs),2,42)
 r['area']=np.exp(p[1]-p[0]);r['gap']=ys[0][-1]-ys[1][-1]
 return r
for row in d.itertuples():
 ids=[row.job_p,row.job_r]
 old=[load(Path(f'data/e07/{i}_1709.pt')) for i in ids]
 assert old[0]['meta']['idx_hash']==old[1]['meta']['idx_hash']
 mac=np.array([o['meta']['mac'] for o in old],float);mac/=mac[0]
 C=np.array(list(old[0]['eval']))[1:]
 per=C*128/50000
 ix=np.array([np.argmin(abs(per-i)) for i in np.unique(per.round()) if i>0])
 epoch=per[ix].round().astype(int)
 assert epoch.min()<=2 and epoch.max()>=42
 pub=score(Y[idx.loc[ids]][:,epoch-1],np.array([1,row.cost_ratio])[:,None]*epoch)
 alt=score(Y[idx.loc[ids]][:,epoch-1],mac[:,None]*epoch)
 for aug,clip in [(0,1),(0,0),(1,1),(1,0)]:
  ys=[]
  for j,i in enumerate(ids):
   f=root/f'{i}_1709_a{aug}c{clip}.pt'
   legacy=(aug,clip)==(0,1)
   o=old[j] if legacy else load(f)
   m=o['meta'];v=o['eval']
   if not legacy:
    assert checks[f.name]==sha(f) and m['code'] in known
    assert m['clip']==clip and m['aug']==aug
    if aug:ag.add(m['aug_hash'])
   assert o['k']==16875 and t.isfinite(o['trace']).all() and int(o['weights']['bn0.num_batches_tracked'])==16875
   assert all(old[j]['meta'][k]==m[k] for k in ['geometry','geometry_code','init','idx_hash','data','lr','opt','schedule','params','B'])
   assert t.equal(v[0]['test']['pred'],old[j]['eval'][0]['test']['pred'])
   assert list(v)==list(old[j]['eval'])
   err=np.array([round(100*w['test']['error'],2) for w in v.values()])
   ys.append(err[1:])
   for k,y in zip(v,err):
    trace.append(dict(depths=row.depths,id=i,skip=j,aug=aug,clip=clip,step=k,mac=m['mac'],F=m['mac']*128*6*k,err=y,val=v[k]['val']['error']*100,nll=v[k]['test']['nll'],hash=m['code'],init=m['init'],order=m['idx_hash']))
  srv=score(ys,mac[:,None]*per)
  coarse=score(np.stack(ys)[:,ix],mac[:,None]*per[ix])
  pairs.append(dict(depths=row.depths,aug=aug,clip=clip,**srv,**{'matched_'+k:v for k,v in coarse.items()},**{'paper_'+k:v for k,v in pub.items()},alt_area=alt['area']))
assert len(ag)==1
a=pd.DataFrame(trace);s=pd.DataFrame(pairs)
a.to_csv('results/e22_trace.csv',index=False)
assert len(a)==64*16
print(a.groupby('hash').id.nunique())
res=[]
for (aug,clip),g in s.groupby(['aug','clip']):
 for m in ['ratio','confirm','area']:
  x=g['matched_'+m];y=g['paper_'+m]
  v=np.log(x/y).dropna()
  pred=np.array([v.drop(i).median() for i in v.index])
  s.loc[v.index,'loo_'+m]=np.exp(pred)*y.loc[v.index]
  res.append(dict(aug=aug,clip=clip,m=m,n0=g.first0.count(),n1=g.first1.count(),n=g[m].count(),median=g[m].median(),gap=g.gap.mean(),matched_n=len(v),server=x[v.index].median(),paper=y[v.index].median(),raw=np.exp(abs(v)).median(),loo=np.median(np.exp(abs(v-pred))),paper_alt=max(abs(g.alt_area-g.paper_area))))
s.to_csv('results/e22_pairs.csv',index=False)
b=pd.DataFrame(res);b.to_csv('results/e22_source.csv',index=False)
print(b[b.m!='confirm'].round(3).to_string(index=False))
eff=[]
for m in ['ratio','confirm','area','gap']:
 tab=s.pivot(index='depths',columns=['aug','clip'],values=m).dropna()
 if m!='gap':tab=np.log(tab)
 a,b,c,d=[tab[i] for i in [(0,1),(0,0),(1,1),(1,0)]]
 for k,r in [('aug',.5*(c+d-a-b)),('unclip',.5*(b+d-a-c)),('interaction',d-c-b+a)]:
  eff.append(dict(metric=m,effect=k,n=len(tab),pos=(r>0).sum(),mean=r.mean(),value=r.mean() if m=='gap' else np.exp(r.mean())))
out=pd.DataFrame(eff);out.to_csv('results/e22_effect.csv',index=False)
print(out[out.metric!='confirm'].round(4).to_string(index=False))
