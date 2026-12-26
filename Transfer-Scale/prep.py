import pandas as pd,tarfile,zipfile,glob,os,numpy as np
from pathlib import Path
def save(d,name):d.to_csv('data/'+name+'.csv.gz',index=False,float_format='%.12g')
def zipread(f,s):
 z=zipfile.ZipFile('raw/'+f+'.zip');return pd.read_csv(z.open(next(k for k in z.namelist() if k.endswith(s))))
z=tarfile.open(glob.glob('raw/lcdb*.tar.gz')[0])
def read(name):return pd.read_csv(z.extractfile('lcdb-0.1.0/lcdb/'+name+'.csv'))
ds=read('datasets');save(ds,'lcdb_tasks')
d=read('database-accuracy')
print(d.shape,d.nunique(),d.learner.unique(),d.isna().sum(),flush=True)
a=d.groupby(['openmlid','learner','size_train']).score_test.agg(['mean','std','size','count']).reset_index()
save(a,'lc_curves')
save(d.drop(columns=['traintime']),'lc_trials')
