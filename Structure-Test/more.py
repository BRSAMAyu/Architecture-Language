import numpy as np,pandas as pd,pymupdf as f
from pathlib import Path
def save(x,name):x.to_csv(name+'.csv',index=False,float_format='%.10g')
base=Path('.')
def art(name,page):
 d=f.open(base/('sources/'+name+'.pdf'));return d[page].get_drawings()
a=art('2402.19427',1)
x=[a[j]['rect'].x0 for j in range(3,8)]
y=[a[j]['rect'].y0 for j in range(8,11)]
def cal(z,t,v):
 c=np.polyfit(t,np.log(v),1)
 assert max(abs(np.exp(np.polyval(c,t))/v-1))<.0001
 return np.exp(np.polyval(c,z))
def points(i):
 l=a[i]['items'];return [b[1] for b in l]+[l[-1][2]]
rows=[]
for j,name in zip([11,17,23],['MQA','Hawk','Griffin']):
 for k,(u,v) in enumerate(points(j)):
  r=a[j+1+k]['rect']
  assert abs((r.x0+r.x1)*.5-u)<.003 and abs((r.y0+r.y1)*.5-v)<.003
  rows.append([name,k+1,u,v,cal(u,x,10.**np.arange(18,23)),cal(v,y,[2,2.5,3])])
g=pd.DataFrame(rows,columns='method order pdf_x pdf_y cost loss'.split());save(g,'data/griffin')
print(g.round(4))
a=art('2403.17844',10)
x=[i[1].x for i in a[59]['items']]
y=[i[1].y for i in a[60]['items']]+[a[61]['rect'].y0]
z=[i[1].y for i in a[141]['items']]
rows=[]
for i,name in enumerate(['TF','Mamba','StripedMamba','Hyena','MultiHeadHyena','StripedHyena','StripedHyena-MoE','StripedHyena-MoE+Seq']):
 for u,v in points(71+i):
  cost=cal(u,x,[1e19,1e20,1e21])
  near=min([8e18,2e19,4e19,8e19,2e20,5e20,2e21],key=lambda x:abs(x-cost))
  assert abs(cost/near-1)<.001
  rows.append(['Pile',name,u,v,near,cal(v,y,[6,7,8,9,10])])
for i,name in enumerate(['TF','Mamba','Hyena','StripedHyena']):
 for j,(u,v) in enumerate(points(168+i)):
  assert abs(u-a[140]['items'][j][1].x)<.01
  rows.append(['DNA',name,u,v,[8e18,2e19,4e19,8e19][j],np.polyval(np.polyfit(z,[3.2,3.3,3.4],1),v)])
mad=pd.DataFrame(rows,columns='domain method pdf_x pdf_y cost ppl'.split());save(mad,'data/mad')
print(mad.pivot(index=['domain','method'],columns='cost',values='ppl').round(3).iloc[:,:4])
# MetaFormer table 3 and tables 1, 13 of 2210.13452
rows=[]
for i,(size,p,idc,rc,idq,rq,pq,extra) in enumerate(zip(['S12','S24','S36','M36','M48'],[11.9,21.3,30.8,56.1,73.3],[1.8,3.4,5,8.8,11.5],[1.9,3.5,5.2,9,11.9],[74.6,78.2,79.3,80,80.4],[76.6,78.8,79.5,81.2,81.4],[78,80.7,81.6,82.2,82.6],[.2,.5,.7,.7,.9])):
 for model,q,c in zip(['Identity','Random','Pooling'],[idq,rq,pq],[idc,rc,idc]):
  rows.append([size,model,p,extra if model=='Random' else 0,c,q,.3 if i==4 and model=='Random' else [.1,.1,.2,.3,.4][i]])
save(pd.DataFrame(rows,columns='size model trainable_M frozen_M GMAC top1 droppath'.split()),'data/metaformer')
# Independent repeatability of the same pair across recipes in NDS
n=pd.read_csv('data/nds.csv.gz',low_memory=False)
keys=['widths','depths'];u=[]
for suf in ['_rng1','_rng2','_rng3','_lr-wd']:
 t=n[n.space=='Vanilla'+suf].merge(n[n.space=='ResNet'+suf],on=keys,validate='1:1')
 if suf!='_lr-wd':assert (t.lr_x==t.lr_y).all() and (t.wd_x==t.wd_y).all()
 t['gain']=t.error_x-t.error_y
 u.append(t.set_index(keys).gain.rename(suf[1:]))
y=pd.concat(u,axis=1).dropna()
print(len(y),y.median(),(y>0).mean(),((y>0).iloc[:,:3].all(axis=1)).sum(),(np.sign(y.rng1)!=np.sign(y['lr-wd'])).sum())
save(y.reset_index(),'results/nds94')
