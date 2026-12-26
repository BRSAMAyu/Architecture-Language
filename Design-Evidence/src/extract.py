import pandas as pd,numpy as np,re,zipfile,hashlib,json
from pathlib import Path
R=Path('results')
# Correspond to rows in stored text (split at newline only, not form feed).
def lines(src):
 return Path('txt/'+src+'.txt').read_text().split('\n')
def save(data,name):data.to_csv(R/(name+'.csv'),index=False)
def unit(n):return float(n[:-1])*dict(K=1024,M=1e6,B=1e9)[n[-1]]
rows=[];a=lines('2611.17332');start=next(i for i,l in enumerate(a) if 'Table 16: Best measured' in l)
for i,l in enumerate(a[start:start+36],start+1):
 if not re.search(r'\d{1,2}(?:\.\d+)?[MB]\s+',l):continue
 t=l.split()
 if len(t)==13:budget=float(t[0])*10**int(t[2][-2:]);t=t[3:]
 if len(t)!=10:continue
 for k,model in [(0,'Qwen3.5'),(5,'OLMo3')]:
  n,D,lr,B,loss=t[k:k+5];rows.append(dict(arm=model,budget=budget,params=unit(n),tokens=unit(D),lr=float(lr),batch_label=B,loss=float(loss),line=i))
v=pd.DataFrame(rows);assert len(v)==54,len(v)
save(v,'archspace_grid')
t=v.loc[v.groupby(['arm','budget']).loss.idxmin()].sort_values(['arm','budget']).copy()
t['slope']=-t.groupby('arm').loss.transform(lambda g:np.log(g).diff())/t.groupby('arm').budget.transform(lambda g:np.log(g).diff())
save(t,'archspace_best');print(t[['arm','budget','loss','slope']].round(5).to_string(index=False))
rows=[]
for i,l in enumerate(a,1):
 m=re.search(r'(Qwen3.5|OLMo3)\s+([0-9.]+B)†?\s+([0-9.]+) × 10(20)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([-+−0-9.]+)%',l)
 if not m:continue
 model,n,b,_,tpp,y,p,err=m.groups();alpha=t[t.arm==model].slope.iloc[-1]
 rows.append(dict(arm=model,params=unit(n),budget=float(b)*1e20,tpp=float(tpp),loss=float(y),pred=float(p),reported_pct=float(err.replace('−','-')),abs_equiv_pct=100*abs((float(p)/float(y))**(1/alpha)-1),line=i))
assert len(rows)==4,len(rows);save(pd.DataFrame(rows),'archspace_extra')
print(pd.DataFrame(rows)[['reported_pct','abs_equiv_pct']])
s=lines('2609.01343')
def table(k,n):
 i=next(i for i,l in enumerate(s) if l.strip().startswith('Table '+str(k)+' '))
 return list(enumerate(s[i:i+n],i+1))
span=[]
for i,v in table(3,21):
 if '≈ 85%' in v:sp=85
 if '≈ 95%' in v:sp=95
 t=v.split()
 if len(t)==8 and t[0].isdigit():span.append(dict(sparsity=sp,pct=int(t[1]),executed=int(t[2]),loss=float(t[3]),core=float(t[4]),sd=float(t[6]),completion=float(t[-1]),line=i))
assert len(span)==14;save(pd.DataFrame(span),'smelt_span')
visits=[]
for i,v in table(5,11):
 t=v.split()
 if '±' in t:visits.append(dict(repeat=len(visits)+1,executed=int(t[-6]),loss=float(t[-5]),core=float(t[-4]),sd=float(t[-2]),completion=float(t[-1]),line=i))
assert len(visits)==4;save(pd.DataFrame(visits),'smelt_repeat')
savings=[]
for i,v in table(7,10):
 if v.count('%')!=3:continue
 for sp,(pct,lo,hi) in zip([85,95,97],re.findall(r'([0-9.]+)%\s+\[(\d+), (\d+)\]',v)):
  savings.append(dict(sparsity=sp,budget=10**(20+len(savings)//3)*1.,pct=float(pct),gain=1/(1-float(pct)/100),gain_low=1/(1-float(lo)/100),gain_high=1/(1-float(hi)/100),line=i))
assert len(savings)==9;save(pd.DataFrame(savings),'smelt_fit')
a=lines('2403.17844');m=[]
for i,l in enumerate(a,1):
 if 1994<=i<=2005:
  t=l.split();m.append(dict(topology=''.join(t[:-1]),PPL=float(t[-1]),line=i,params=750e6,F=2e19))
assert len(m)==12;save(pd.DataFrame(m),'mad_order')
a=lines('2406.07887');m=[]
for i,l in enumerate(a,1):
 if (302<=i<=304 or 331<=i<=334) and len(l.split())==10:
  t=l.split();m.append(dict(arm=t[0],tokens_T=1.1 if i<310 else 3.5,line=i,**dict(zip('wino piqa hella arce arcc MMLU0 MMLU5 noMMLU avg'.split(),map(float,t[1:])))))
assert len(m)==5,m;save(pd.DataFrame(m),'mamba8B')
a=lines('2102.11972');m=[]
for i,l in enumerate(a,1):
 if 343<=i<403 and '±' in l:
  t=l.split();n=t.index('±')
  if not t[n-4].endswith('M'):continue
  if len(t[n+2:])!=5:continue
  m.append(dict(name=' '.join(t[:n-4]),params_M=float(t[n-4][:-1]),ops_T=float(t[n-3][:-1]),early=float(t[n-1]),sd=float(t[n+1]),line=i,**dict(zip('final SGLUE XSum WebQ WMT'.split(),map(float,t[n+2:])))))
save(pd.DataFrame(m),'narang');print('narang',len(m))
