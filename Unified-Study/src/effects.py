from analysis31 import *
pairs=list(itertools.combinations(range(8),2))
def prep(ver,pos):
 r=pd.read_csv(R/f'e{ver}_runs.csv')
 r['read']=((r.i==pos)|(r.j==pos)).astype(int)
 r['closed']=(((r.kind=='conv')&(((r.j-r.i)>2) if pos<0 else ((r.i<pos-1)|(r.j>pos+1))))|(r.kind.isin(['rnn','lstm'])&(r.j>pos)&(pos>=0))).astype(int)
 d=r.groupby(['kind','closed','read']).agg(n=('hit','size'),hits=('hit','sum'),rate=('hit','mean'),steps=('logsteps',lambda s:np.exp(s.mean())),err=('enderr','mean'),bits=('endbits','mean')).reset_index()
 d['ver']=ver;print(ver,d.round(3).to_string(index=False))
 bins=pd.read_parquet(f'data/e{ver}_grid.parquet')
 print('closed min bits',bins[bins.job.isin(r[r.closed==1].job)].bits.min())
 a=r.groupby(['kind','h','i','j','lr','P','mm','closed','read'],as_index=False)[['logsteps','logcost','hit','enderr','endbits']].mean()
 a['dist']=a.j-a.i;a['fold']=[pairs.index((i,j))%4 for i,j in zip(a.i,a.j)]
 a['family']=a.kind.replace({'att1':'attention','att4':'attention','att2':'attention'})
 a['lh']=np.log(a.h);a['ln']=np.log(a.P);a['ll']=np.log(a.lr)
 a['r']=2-a.read;a['inv']=1/a.kind.map({'att1':1,'att2':2,'att4':4,'linear':1}).fillna(a.h)
 a['load']=a['r']*a.inv;a['delay']=np.where(a.kind.isin(['rnn','lstm']),pos-a.i,0)
 return r,a,d
A,B,C=[prep(*k) for k in [(29,-1),(30,7),(32,3)]]
pd.concat([x[2] for x in (A,B,C)]).to_csv(R/'three_gates.csv',index=False)
a,b,c=[x[1] for x in (A,B,C)]
key=['kind','h','i','j']
def merge(d,v):
 x=pd.read_parquet('data/e31_grid.parquet') if v!=32 else pd.read_parquet('data/e33_grid.parquet')
 x=x[x.ver==v].copy();x['norm']=x.L1/(1+x.rms)
 g=x.groupby(key,as_index=False).norm.mean();g.norm=np.log(g.norm.clip(lower=1e-12))
 return d.merge(g,on=key,validate='m:1')
D=Path('data/e33');known=json.load(open(D/'checksums.json'));assert len(known)==112
raw=[]
for f,s in known.items():
 data=(D/f).read_bytes();assert hashlib.sha256(data).hexdigest()==s;raw.extend(json.loads(data))
assert len(raw)==3136
pd.DataFrame(raw).to_parquet('data/e33_grid.parquet',index=False)
a,b,c=[merge(x,v) for x,v in [(a,29),(b,30),(c,32)]]
specs=dict(price=[],basic=basic,transport=basic+['r','inv','load','delay'],lr=['ll'],simple=['ll','norm'],norm=['norm'])
pred=[];scores=[]
for tr,te,tag in [(a,b,'29to30'),(b,c,'30to32'),(a,c,'29to32')]:
 z,p=compare(tr,te,{k:v for k,v in specs.items() if k!='transport' or tag=='30to32'})
 print(tag,z.query('family in ["pooled","att2","macro"]').pivot(index=['block','family'],columns='spec',values='mae').round(4))
 pred.append(p.assign(test=tag));scores.append(z.assign(test=tag))
pd.concat(pred).to_csv(R/'e32_forecasts.csv',index=False);pd.concat(scores).to_csv(R/'e32_transfer.csv',index=False)
out=[]
for ver,(r,_,_) in zip([29,30,32],[A,B,C]):
 rr=r[r.kind.str.startswith('att')]
 for (read,h,lr,seed),t in rr.groupby(['read','h','lr','seed']):
  for j in sorted(set(t.kind)-{'att1'}):
   s=t[t.kind=='att1'];u=t[t.kind==j]
   out.append(dict(ver=ver,read=read,h=h,lr=lr,seed=seed,other=j,delta=u.hit.mean()-s.hit.mean(),loggain=s.logcost.mean()-u.logcost.mean()))
z=pd.DataFrame(out);z.to_csv(R/'head_blocks.csv',index=False)
print(z.groupby(['ver','read','other']).agg(hit_delta=('delta','mean'),g=('loggain',lambda s:np.exp(s.mean())),lo=('loggain',lambda s:np.exp(s.min())),hi=('loggain',lambda s:np.exp(s.max()))))
d=z[z.ver==32].pivot(index=['h','lr','seed','other'],columns='read',values=['delta','loggain']);t=d.xs(0,axis=1,level=1)-d.xs(1,axis=1,level=1)
print('interaction by seed',t.groupby(['other','seed']).mean().round(4))
