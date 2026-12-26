"""ArchSpace v2: exact tabulated model shapes/minima, approximate sweeps encoded by PDF marker color."""
import numpy as np, pandas as pd,pymupdf as fitz,re
def save(a,f):a.to_csv(f+'.csv',index=False,float_format='%.10g')
s=open('sources/2611.17332.txt').read().split('\n')
sh=[]
for i in range(1460,1476):
 v=s[i-1].replace(',','').split()
 if len(v)<7:continue
 name,*nums=v[-7:]
 sh.append([['Q','O'][len(sh)>=7],name.strip('†'),*map(int,nums)])
assert len(sh)==14,sh
sh=pd.DataFrame(sh,columns='family model depth width ff params_noembed params flops_per_token'.split())
save(sh,'data/shapes')
def sc(v):
 return float(v[:-1])*dict(K=1024,M=1024**2)[v[-1]]
def nt(v):return float(v[:-1])*dict(M=1e6,B=1e9)[v[-1]]
mins=[]
for line in s[1611:1638]:
 v=line.split()
 if not v:continue
 if len(v)==13:
  budget=int(v[0])*10**int(v[2][2:]);v=v[3:]
 assert len(v)==10,v
 for f,row in zip('QO',[v[:5],v[5:]]):
  name,t,lr,bs,loss=row
  mins.append([budget,f,name,nt(t),float(lr),int(sc(bs)/1024),float(loss)])
m=pd.DataFrame(mins,columns='budget family model tokens lr bs_K loss'.split()).merge(sh,on=['family','model'],validate='m:1')
assert len(m)==54 and abs(m.tokens*m.flops_per_token/m.budget-1).max()<.01
save(m,'data/arch_best')
doc=fitz.open('sources/2611.17332.pdf')
rates=np.array([[2,5,7,10],[1,2,5,7],[1,2,3,5],[.8,1,2,3],[.5,.7,1,2],[.5,.7,1,2]])*.001
rs=[]
for family,pg in zip('QO',[8,28]):
 p=doc[pg]
 pix=fitz.Pixmap(doc,p.get_images()[0][0])
 palette=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)[::-1,0,:].astype(float)
 b=[b for b in p.get_drawings() if len(b['items'])==8 and 2.5<b['rect'].width<4 and b['fill']]
 xx=sorted(set(round(r['rect'].x0,1) for r in b))
 yy=sorted(set(round(r['rect'].y0,1) for r in b))
 assert len(xx)==25 and len(yy)==24
 for r in b:
  rect=r['rect'];x=rect.x0;y=rect.y0
  c,bi=divmod(xx.index(round(x,1)),5);j,k=divmod(yy.index(round(y,1)),4)
  rgb=np.array(r['fill'])*255
  diff=np.linalg.norm(palette-rgb,axis=1)
  assert diff.min()<2
  code=np.flatnonzero(diff==diff.min()).mean()
  delta=.2*code/(len(palette)-1)
  rs.append([family,sorted(m.budget.unique())[c],8+4*j,rates[j,3-k],128*2**bi,x,y,*rgb,delta,code>=len(palette)-2])
r=pd.DataFrame(rs,columns='family budget depth lr bs_K x y red green blue delta clipped'.split())
key=['family','budget','depth']
r=r.merge(m[key+['loss','lr','bs_K']].rename(columns={'loss':'best','lr':'best_lr','bs_K':'best_bs_K'}),on=key,validate='m:1')
r['at_best']=np.isclose(r.lr,r.best_lr)&(r.bs_K==r.best_bs_K)
print('best match',r.at_best.sum(),r.loc[r.at_best,'delta'].max(),r.clipped.sum())
assert r.at_best.sum()==54 and r.loc[r.at_best,'delta'].max()<.001
r.loc[r.at_best,'delta']=0
r['loss_est']=r.best+r.delta
save(r,'data/arch_sweeps')
keys=['budget','depth','lr','bs_K']
p=r[r.family=='Q'].merge(r[r.family=='O'],on=keys,suffixes=('_Q','_O'),validate='1:1')
p['gap']=p.loss_est_O-p.loss_est_Q
p['usable']=~(p.clipped_O|p.clipped_Q)
save(p,'results/recipe_pairs')
v=p[p.usable].copy()
print(len(p),len(v),'matched', (v.gap>0).sum(),v.gap.median(),(v.gap>.004).sum(),(v.gap<-.004).sum())
from scipy.special import comb
def best(z,k):
 z=sorted(z);n=len(z)
 return np.dot(z,comb(n-1-np.arange(n),k-1))/comb(n,k)
rows=[]
for (c,d),g in v.groupby(keys[:2]):
 q=g.loss_est_Q.to_numpy();o=g.loss_est_O.to_numpy()
 for label,a,b in [('mean',q.mean(),o.mean()),('median',np.median(q),np.median(o)),('best',min(q),min(o)),('paper',g.best_Q.iloc[0],g.best_O.iloc[0])]+[(f'K{k}',best(q,k),best(o,k)) for k in [2,4,8] if k<=len(g)]:
  rows.append([c,d,label,len(g),a,b,b-a,(o>q).mean(),(o[None,:]>q[:,None]).mean(),np.std(o-q),np.std((o+q)/2)])
t=pd.DataFrame(rows,columns='budget depth rule n Q O gap win_same win_independent gap_sd recipe_sd'.split());save(t,'results/tuned')
print(t.groupby('rule').gap.agg(['size','min','median','max',lambda y:sum(y>0)]))
a=t[t.rule=='mean']
print(a[['win_same','win_independent','gap_sd','recipe_sd']].mean())
print('min count',a.n.min())
# Paired two-way ANOVA within each depth-budget cell. Balanced, no replicate per cell.
rows=[]
for (c,d),g in v.groupby(keys[:2]):
 y=g[['loss_est_Q','loss_est_O']].values
 sst=np.sum((y-y.mean())**2);sa=len(g)*np.sum((y.mean(0)-y.mean())**2);sb=2*np.sum((y.mean(1)-y.mean())**2)
 rows.append([c,d,len(g),sst,sa,sb,sst-sa-sb])
a=pd.DataFrame(rows,columns='budget depth n total architecture recipe interaction'.split())
save(a,'results/anova')
print('within',a.iloc[:,4:].sum()/a.total.sum(),a.iloc[:,4:].div(a.total,axis=0).mean())
for label in ['mean','median','K4','best','paper']:
 y=t[t.rule==label].groupby('budget')[['Q','O']].min()
 print(label,y.round(4).T.to_numpy())
