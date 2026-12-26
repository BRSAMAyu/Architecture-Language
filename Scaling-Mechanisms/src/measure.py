from pathlib import Path
import pandas as pd,numpy as np
from itertools import combinations
R=Path('results');df=pd.read_parquet(R/'observations.parquet');users=[]
for p in sorted(Path('inputs').glob('*.csv')):
 g=pd.read_csv(p,dtype={'paper':str})
 for k in ['panel','paper','unit','ledger','mode','ref','arm','F','loss','key']:
  if k not in g or g[k].isna().any():raise ValueError(f'{p} missing {k}')
 if g.arm.nunique()<2 or g.ref.nunique()!=1 or g.ref.iloc[0] not in set(g.arm):raise ValueError('missing reference or alternative')
 if g.panel.nunique()!=1 or g.panel.iloc[0] in set(df.panel)|set(users):raise ValueError('Use one new panel ID per file')
 if g.duplicated(['arm','key']).any():raise ValueError('duplicate measurement key')
 g['origin']=str(p);g['locator']=g.index+2;g['reported']=g.loss;g['transform']='identity'
 users.append(g.panel.iloc[0]);df=pd.concat([df,g],ignore_index=True)
if not (np.isfinite(df[['F','loss']])&(df[['F','loss']]>0)).all().all():raise ValueError('positive finite F and loss required')
df[df.panel.isin(users)].to_csv(R/'additional.csv',index=False)
def path(g):
 z=g.sort_values(['F','loss','locator']).drop_duplicates('F')
 return z[z.loss<z.loss.cummin().shift(fill_value=np.inf)]
def loss(v,f):return np.interp(np.log(f),np.log(v.F),v.loss,left=np.nan,right=np.nan)
def cost(v,y):return np.exp(np.interp(y,v.loss.values[::-1],np.log(v.F.values[::-1]),left=np.nan,right=np.nan))
def gamma(u,v,r,E):return np.log((u-E)/(v-E))/np.log(r)
def compare(tag,name,B,A,mode):
 fl=max(B.F.min(),A.F.min());fh=min(B.F.max(),A.F.max())
 if tag=='FineWeb':fl=max(fl,1e18);fh=min(fh,8e19)
 if tag.startswith('C4_'):fl=max(fl,1e16);fh=min(fh,9e16)
 if tag=='W512_W3C':fl=max(fl,2e14);fh=min(fh,2e15)
 base=dict(panel=tag,ref=B.arm.iloc[0],arm=name,mode=mode,lo=fl,hi=fh,ratio=fh/fl)
 if fh<=fl or min(len(A),len(B))<3:
  issues.append({**base,'reason':'<3 decreasing points or no shared cost span'});return
 b0,b1=loss(B,[fl,fh]);a0,a1=loss(A,[fl,fh])
 # Difference of contraction ratios has a positive denominator, linear numerator in E.
 def sgn(e):return (b1-e)*(a0-e)-(a1-e)*(b0-e)
 intercept=sgn(0);slope=sgn(1)-intercept;thr=-intercept/slope if abs(slope)>1e-14 else np.nan
 upper=min(g.loss.min(),b1,a1)
 d={**base,'b0':b0,'b1':b1,'a0':a0,'a1':a1,'delta_lo':b0-a0,'delta_hi':b1-a1,'E_upper':upper,'E_switch':thr if 0<thr<upper else np.nan,'sign':('depends' if 0<thr<upper else 'higher' if sgn(.5*upper)>0 else 'lower' if sgn(.5*upper)<0 else 'equal')}
 for key,e in floors.items():
  if e>=upper:raise ValueError('floor outside panel')
  u=gamma(b0,b1,fh/fl,e);v=gamma(a0,a1,fh/fl,e)
  sensitivity.append({**base,'scenario':key,'E':e,'gamma_B':u,'gamma_A':v,'difference':v-u,'base_advantage':1-(a0-e)/(b0-e),'end_advantage':1-(a1-e)/(b1-e),'ten_B':1-10**(-u),'ten_A':1-10**(-v)})
 # Positive slope means same-target efficiency ratio grows as the target tightens.
 yl=max(B.loss.min(),A.loss.min());yh=min(B.loss.max(),A.loss.max())
 if tag.startswith('C4_'):yh=min(yh,5.3);yl=max(yl,4.8)
 if tag=='W512_W3C':yh=min(yh,b0,a0);yl=max(yl,b1,a1)
 if yh>yl:
  y=np.linspace(yh,yl,11);cb=cost(B,y);ca=cost(A,y)
  for j in [0,1,2]:
   q=-1-j;growth=np.log((cb[q]/ca[q])/(cb[j]/ca[j]))/np.log(cb[q]/cb[j])
   h=dict(trim=j/10,loose=y[j],strict=y[q],gain0=cb[j]/ca[j],gain1=cb[q]/ca[q],C0=cb[j],C1=cb[q],kappa=growth)
   gain.append({**base,**h})
   if j==1:d.update(h)
 else:issues.append({**base,'reason':'no shared target range'})
 pairs.append(d)
pairs=[];sensitivity=[];gain=[];issues=[];front=[];groups=[]
for tag,g in df.groupby('panel'):
 for k in ['paper','mode','ref','ledger','unit','floor']:
  if g[k].nunique(dropna=False)>1:raise ValueError('mixed '+tag+' '+k)
 ref=g.ref.iloc[0];mode=g['mode'].iloc[0]
 xs={a:path(t) for a,t in g.groupby('arm')};assert ref in xs
 e=g.floor.iloc[0]
 if pd.notna(e) and not 0<=e<g.loss.min():raise ValueError('invalid floor')
 floors={'zero':0,'half_min':.5*g.loss.min(),'three_quarters':.75*g.loss.min(),'near_min':.9*g.loss.min()}
 if pd.notna(e):floors['specified']=e
 for a,v in xs.items():
  front.append(v)
  groups.append([tag,g.paper.iloc[0],g.ledger.iloc[0],g.unit.iloc[0],mode,ref,a,len(g[g.arm==a]),len(v),v.F.min(),v.F.max(),v.loss.min()])
  if a!=ref:compare(tag,a,xs[ref],v,mode)
pd.concat(front).to_csv(R/'frontiers.csv',index=False)
pd.DataFrame(groups,columns='panel paper ledger unit mode ref arm n kept Fmin Fmax minloss'.split()).to_csv(R/'groups.csv',index=False)
for k,v in [('pairs',pairs),('sensitivity',sensitivity),('gain',gain),('issues',issues)]:
 pd.DataFrame(v,columns=None if v else ['panel','ref','arm','reason']).to_csv(R/(k+'.csv'),index=False)
t=pd.DataFrame(pairs);print(t.groupby(['mode','sign']).size());print(t.query('panel in ["C4_F","FineWeb","Dolma3","Griffin_MassiveText_2K","SlimPajama300B","FineWebEdu"]').set_index(['panel','arm'])[['delta_lo','delta_hi','sign','E_switch','gain0','gain1','kappa']].round(4).to_string())
