from pathlib import Path
import re,pandas as pd,numpy as np
D=Path('data');R=Path('results')
b=pd.read_csv(D/'raw/models.csv').set_index('Model')
m={'V2':'DeepSeek-V2 (MoE-236B)','V3':'DeepSeek-V3','Q72':'Qwen2.5-72B','L405':'Llama 3.1-405B','K2':'Kimi K2','Mav':'Llama 4 Maverick'}
sources={'L405':(405,405,15.6,'2407.21783'),'K2':(1043,32,15.5,'2507.20534'),'V3':(671,37,14.8,'2412.19437'),'V2':(236,21,8.1,'Epoch'),'Q72':(72,72,18,'Epoch'),'Mav':(400,17,22,'Epoch note, excludes teacher')}
out=[];detail=[]
for k,(p,a,t,source) in sources.items():
 r=b.loc[m[k]]
 detail.append(dict(key=k,name=m[k],total_B=p,active_B=a,tokens_T=t,F6=6*a*t*1e21,F_catalog=r['Training compute (FLOP)'],token_source=source,extra_capacity=p/a,link=r['Link']))
cost=pd.DataFrame(detail).set_index('key');cost.to_csv(R/'base_cost.csv')
for src,start,end,models,n in [('2412.19437','Pile-test (BPB)','MMMLU-non-English (EM)',['V2','Q72','L405','V3'],32),('2507.20534','MMLU                5-shots','CSimpleQA              5-shots',['K2','V3','Mav','Q72'],23)]:
 lines=(D/'papers'/(src+'.txt')).read_text().split('\n')
 i=next(i for i,t in enumerate(lines) if start in t)
 j=next(l for l,t in enumerate(lines) if l>=i and end in t)
 found=[]
 for k in range(i,j+1):
  t=lines[k].strip();a=t.split()
  if len(a)<6 or not all(re.fullmatch('[0-9.]+',s) for s in a[-4:]):continue
  desc=' '.join(a[:-5]);shot=a[-5].rstrip('s')
  label=re.sub(r'^(English|Code|Chinese|Math|Multilingual) ','',desc)
  label=label.split(' (')[0].upper()
  metric='BPB' if 'BPB' in desc else 'percent'
  found.append(label)
  for model,v in zip(models,a[-4:]):
   out.append(dict(paper=src,table_id=3 if src=='2412.19437' else 4,line=k+1,measurement=desc,task=label,shot=shot,unit=metric,model=model,score=float(v),F6=cost.loc[model,'F6'],source='https://arxiv.org/pdf/'+src))
 print(src,len(found));assert n==len(found) and len(set(found))==n
d=pd.DataFrame(out);d.to_csv(R/'paper_endpoints.csv',index=False)
x=d[d.unit=='percent'].pivot(index=['task','shot'],columns=['paper','model'],values='score')
o=[]
for src,a,b0 in [('2412.19437','V3','L405'),('2412.19437','V3','Q72'),('2507.20534','K2','V3'),('2507.20534','V3','Q72'),('2507.20534','K2','Q72')]:
 y=x[src].dropna();g=y[a]-y[b0]
 o.append(dict(src=src,left=a,right=b0,n=len(g),wins=sum(g>0),tie=sum(g==0),mean=g.mean(),median=g.median(),ratio=cost.F6[b0]/cost.F6[a],reverse_cost=cost.F6[a]/cost.F6[b0]))
z=pd.DataFrame(o);z.to_csv(R/'base_pairs.csv',index=False);print(z.round(3).to_string(index=False))
h=pd.DataFrame({p:x[p].V3-x[p].Q72 for p in ['2412.19437','2507.20534']}).dropna()
h['drift']=h.iloc[:,1]-h.iloc[:,0];h['flip']=h.iloc[:,1]*h.iloc[:,0]<0;h.to_csv(R/'protocol_drift.csv')
print(h.round(2));print('med drift',h.drift.abs().median())
