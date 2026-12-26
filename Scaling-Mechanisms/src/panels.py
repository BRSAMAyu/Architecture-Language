"""Convert reusable measurements into named, protocol-specific ladders. No pooling across panels."""
import pandas as pd,numpy as np
from pathlib import Path
R=Path('results');de=Path('../Design-Evidence/results')
s=[]
def add(panel,paper,origin,unit,ledger,mode,ref,g,arm,F,L,token=None,floor=None,op='identity',detail=None):
 for i,v in g.iterrows():
  y=float(v[L]); c=float(v[F])
  if not np.isfinite(y) or c<=0:continue
  s.append([panel,paper,str(origin),i+2 if str(origin).endswith('.csv') else i,unit,ledger,mode,ref,v[arm],c,y,op,np.log(y) if op=='ln' else y,v[token] if token else np.nan,floor,v[detail] if detail else ''])
p=de/'C4.parquet';z=pd.read_parquet(p).reset_index(drop=True)
for f in ['F','F6']:
 add('C4_'+f,'2511.21622',p,'nats/token',('profile' if f=='F' else '6ND'),'width_checkpoint','lstm',z,'arm',f,'loss','tokens',1.9,detail='sha')
p=de/'ladders.csv';a=pd.read_csv(p)
add('FineWeb','2609.19107',p,'nats/token','author','recipe','van',a,'arm','compute_flops','val_loss','tokens',detail='depth')
p=de/'downstream.csv';a=pd.read_csv(p)
for reg,g in a.groupby('protocol'):
 if reg=='Edu':add('FineWebEdu','2609.19107',p,'nats/token','author','recipe','van',g,'arm','compute_flops','val_loss',detail='depth')
 add(reg+'_answer','2609.19107',p,'answer_nll','author','downstream','van',g,'arm','compute_flops','answer_nll',detail='depth')
p=Path('../Transfer-Scale/data/seq.csv');a=pd.read_csv(p)
for (k,t,ctx),g in a.groupby(['paper','task','K']):
 if k=='ArchSpace':continue # recomputed from original Table 16 below
 log=k in ['TTT','MAD']
 add(f'{k}_{t}_{ctx}K',{'TTT':'2407.04620','Griffin':'2402.19427','MAD':'2403.17844'}[k],p,'nats/token' if log else 'reported_loss','figure_or_proxy','schedule','TF' if log else 'MQA',g,'family','cost','quality',op='ln' if log else 'identity')
p=de/'archspace_grid.csv';add('Dolma3','2611.17332',p,'nats/token','paper_grid','size_grid','OLMo3',pd.read_csv(p),'arm','budget','loss','tokens',detail='line')
p=R/'slim.csv';a=pd.read_csv(p);a['arm']=a.model_name.str.split(' ').str[0]
add('SlimPajama300B','2405.04517',p,'nats/token','6ND','fixed_exposure','Llama',a,'arm','c_train_flops','metric_value','train_tokens',op='ln',detail='model_name')
p=R/'w512.csv';a=pd.read_csv(p);a=a[a.job.str.startswith('W3C-')];add('W512_W3C','local',p,'bits/token','local','one_seed_checkpoint','LSTM',a,'model','actual_f','nll_bits','exposure',detail='job')
p=Path('../Transfer-Scale/results/ladder_end.csv');a=pd.read_csv(p);a=a[~a.run.str.endswith('rerun')]
for domain,g in a.groupby('domain'):
 g=g.copy();g['family']='OLMo'
 add('OLMo_'+domain,'OLMo-ladder',p,'nats/token','author','one_family','OLMo',g,'family','C','loss','D',detail='run')
p=R/'chinchilla.csv';a=pd.read_csv(p);a['family']='Chinchilla'
add('Chinchilla','2203.15556',p,'nats/token','digitized','one_family','Chinchilla',a,'family','compute_train_flops','loss','train_tokens_est')
fields='panel paper origin locator unit ledger mode ref arm F reported transform loss exposure floor key'.split()
out=pd.DataFrame(s,columns=fields)
out['key']=out.key.astype(str)
out.to_parquet(R/'observations.parquet',index=False)
print(out.groupby('mode').size())
