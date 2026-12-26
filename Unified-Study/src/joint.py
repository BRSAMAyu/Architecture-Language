import pandas as pd,numpy as np
from pathlib import Path
R=Path('results')
x=pd.read_csv('data/all30.csv.gz',low_memory=False)
x=x[x.valid_cost & ~x.external & x.mean_score.notna()]
u=x[x.source_file.isin(['gpqa_diamond.csv','otis_mock_aime_2024_2025.csv'])]
assert not u.duplicated(['version','source_file']).any()
q=u.pivot(index=['version','model','F','date','op_only','scale'],columns='source_file',values='mean_score').dropna().reset_index()
q.columns=[*q.columns[:6],'science','math']
q['year']=q.date.str[:4].astype(int);q['floor']=q[['science','math']].min(axis=1)
q.to_csv(R/'joint_panel.csv',index=False)
print(q.groupby('year').agg(n=('model','nunique'),versions=('version','size'),ops=('op_only','sum')))
print(q[q.year==2024][['model','science','math']])
s=[]
for tag,sub in [('all',q),('ops',q[q.op_only])]:
 for y in [2024,2025,2026]:
  for t in np.arange(3,10)/10:
   v=sub[(sub.year<=y)&(sub.floor>=t)].sort_values(['F','version'])
   s.append(dict(pool=tag,year=y,both=t,n=v.model.nunique(),F=v.F.iloc[0] if len(v) else None,winner=v.version.iloc[0] if len(v) else None))
s=pd.DataFrame(s);s.to_csv(R/'joint_menu.csv',index=False)
print(s.query("pool=='all'").pivot(index='both',columns='year',values='F')/1e24)
print(s.query('pool=="all" and both==.7'))
# Evaluate body of the earlier paired data without refitting or restarting.
D=Path('../Neural-Efficiency/results')
m=pd.read_csv(D/'e14_meta.csv.gz');t=pd.read_csv(D/'e14_curve.csv.gz')
m=m[m.kind.isin(['att1','att4'])].copy()
i=['ds','seed','n','h','lr']
assert (m.groupby(i)[['mm','P','init','idx_hash','source','subset_hash']].nunique()==1).all().all()
s=m.merge(t[t.step>=1],on='job')
s['L0']=np.log2(np.where(s.ds=='text',27,10))
s['gain']=((1-s.test/s.L0)/.9).clip(0,1)
s['contrib']=s.gain*np.log(s.groupby('job').step.shift(-1).fillna(512)/s.step)
s['last']=s.test.where(s.step==512)
z=s.groupby(i+['kind']).agg(area=('contrib','sum'),endbits=('last','max'),mm=('mm','first'),ref=('ref','first')).reset_index()
z['logcost']=np.log(512*z.mm)-z.area
a=z[z.kind=='att1'].set_index(i);b=z[z.kind=='att4'].set_index(i);o=a[['logcost']]-b[['logcost']];o['extra']=o.logcost+np.log(a.ref/b.ref);o['endbit_gain']=a.endbits-b.endbits
o.to_csv(R/'e14_control.csv')
print(o.groupby('ds').agg(n=('logcost','size'),gain=('logcost',lambda s:np.exp(s.mean())),ref=('extra',lambda s:np.exp(s.mean())),bits=('endbit_gain','mean')))
print(np.exp(o.groupby(['ds','seed']).logcost.mean().unstack()).round(4))
