"""One experiment per endpoint. Never equate scores across panels."""
import pandas as pd,numpy as np, math
def save(d,s):d.to_csv('results/'+s+'.csv',index=False,float_format='%.12g')
m=pd.read_csv('data/models.csv.gz')
met=m['Training compute estimation method'].fillna('')
m['status']=np.select([~m.training,met.str.contains('Hardware'),~m.op,~m.strict,m['Base model'].notna()],['no_positive_compute','hardware_or_mixed','other_or_unknown','op_or_report_low_confidence','check_ancestor'],'check_recipe_and_outcome')
save(m[['Model','Publication date','Domain','Task','Reference','Link','Parameters','Active parameters','Base model','Training dataset size (total)','Training compute (FLOP)','Training compute notes','Training compute estimation method','Confidence','decade','status']],'ledger')
save(pd.crosstab(m.decade,m.status,margins=True).reset_index(),'disposition')
c=pd.read_csv('data/catalog.csv')
c['disposition']=np.select([c.work.isna(),c.work_unit.eq('pretrain FLOPs'),c.work_unit.eq('training FLOPs')],['missing_budget','missing_transfer_cost','within_paper_nominal'],'forward_only')
save(c,'prior')
print(c.disposition.value_counts(),m.status.value_counts())
x=pd.read_csv('data/eff_table3.txt',sep=r'\s+',names='printed model epochs GMAC thop author'.split())
x['year']=[2014,2016,2012,2015,2015,2016,2015,2016,2016,2014,2017,2018,2018,2017,2018,2019]
x['F']=6*1.28e6*x.epochs*1e9*x.GMAC
x['literal_over_F']=x.printed*86400*1e12/x.F
x['exposure_ratio']=90/x.epochs;x['work_per_example_ratio']=.77/x.GMAC
x['ratio']=x.exposure_ratio*x.work_per_example_ratio
x['baseline_62']=x.ratio*62/90
x['source']='https://arxiv.org/pdf/2005.04305#page=19'
save(x,'imagenet')
print(x.groupby('year').ratio.agg(['size','median','max']),x.literal_over_F.describe())
print(x.assign(era=np.where(x.year<2017,'early','late')).groupby('era').ratio.agg(['median','max']))
r=[]
def row(y,g,n,out,val,D,unit,F,method,ref,where,lo=None,hi=None):
 r.append([y,g,n,out,val,D,unit,F,lo,hi,method,'https://arxiv.org/pdf/'+ref if '/' not in ref else ref,where])
for y,name,G,e,D,v,src,tag in [(1989,'shared-local','ZIP89',98442,9840*30,96.6,c.iloc[0].url,'§5'),(1998,'LeNet5','MNIST',345308,60000*20,99.05,'https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%204/LeCunn1998.pdf','Fig.2 + training')]:
 row(y,G,name,'test_acc_pct',v,D,'images',None,'4 or 6 per connection; scenarios only',src,tag,4*e*D,6*e*D)
for h,E,p in [(200,13,114.5),(650,39,82.7),(1500,55,78.4)]:
 D=929000*E
 row(2014,'PTB','LSTM-'+str(h),'test_PPL',p,D,'words',6*(16*h*h+10000*h)*D,'2 layers; hidden=embedding; dense core','1409.2329','§4/Table 1')
def wmt(t):return 6*25e3*1e5*(6*(12*512**2+4*512*2048)+512*37000+6*3*2*t*512)
for h,p,b in [(1,5.29,24.9),(4,5,25.5),(8,4.92,25.8),(16,4.91,25.8),(32,5.01,25.4)]:
 for kind,val in [('dev_PPL',p),('dev_BLEU',b)]:
  row(2017,'WMT14','heads-'+str(h),kind,val,2.5e9,'target_tokens',wmt(64),'dense core; T=32/64/128; no head-wise scalar ops','1706.03762','Table 3',wmt(32),wmt(128))
for name,mac,p in [('4xLSTM',8.4,46),('MoE-1-Wide',8.4,46.1),('MoE-1-Deep',8.4,45.7),('MoE-4',8.4,45),('MoE-32',8.4,39.7),('MoE-256',8.6,35.7),('MoE-256-h',8.4,36),('MoE-1024-h',8.5,34.6),('MoE-4096-h',8.9,34.1)]:
 row(2017,'1BW',name,'test_PPL',p,8.1e9,'words',6*mac*1e6*8.1e9,'core only; excludes sampled softmax','1701.06538','Table 7')
for name,mac,p,q in [('4xLSTM',8.4,54.5,47),('MoE-32',8.4,48.5,40.4),('MoE-256-h',8.4,42.8,35.3),('MoE-1024-h',8.5,40.3,32.7),('MoE-4096-h',8.6,38.9,30.9),('MoE-16384-h',8.8,38.2,29.7),('MoE-65536-h',9.2,38.2,28.9),('MoE-131072-h',9.7,39.8,29.2)]:
 for D,P in [(1e10,p),(1e11,q)]:
  row(2017,'News',name,'test_PPL',P,D,'words',6*mac*1e6*D,'core only; excludes sampled softmax','1701.06538','Table 8')
for n,f,p,q in [('Base',124,[1.599,1.556],[1.370,1.306]),('Large',425,[1.402,1.350],[1.248,1.177]),('XXL',6300,[1.147,1.095],[1.086,1.008])]:
 for kind,vals in [('T5',p),('Switch',q)]:
  for step,val in zip([250000,500000],vals):
   row(2021,'C4',kind+'-'+n,'log_PPL',val,step,'updates',step*2048*f*1e9*3,'scenario 2048 seq/update incl XXL; compare within size only','2101.03961','Table 9')
for _,a in c[c.work_unit=='training FLOPs'].iterrows():row(2024,'Pile',a.model,'PPL',a.value,None,'',a.work,'reported nominal',a.url,'D.1')
row(2026,'Basil','Basil 1B-TSD bf16 EBS','4_suite_avg_pct',50.9,89e9,'pretrain_packed_tokens',None,'pretrain+sft+post; no teacher generation','2612.37545','App J/Table 13',1.92e21,2e21)
save(pd.DataFrame(r,columns='year panel model metric value exposure unit FLOP scenario_low scenario_high boundary source location'.split()),'papers')
a=pd.read_csv('data/arch_best.csv')
a['reconstructed']=a.tokens*a.flops_per_token
a['relative_error']=a.reconstructed/a.budget-1
save(a,'arch_check')
print('arch cost mismatch',a.relative_error.abs().max())
z=a.set_index(['budget','depth']);q=z[z.family=='Q'];o=z[z.family=='O']
pair=pd.DataFrame(dict(delta=o.loss-q.loss,tokens_ratio=q.tokens/o.tokens,compute_ratio=q.reconstructed/o.reconstructed)).reset_index()
save(pair,'arch_pair')
print(pair.describe().loc[['min','50%','max']])
l=pd.read_csv('data/ladder_end.csv').groupby(['shape','run','N','F','D','C']).loss.mean().reset_index()
assert np.allclose(l.C,l.F*l.D,rtol=.001)
l['over6ND']=l.F/(6*l.N);save(l,'ladder')
print(l.over6ND.agg(['min','max']))
