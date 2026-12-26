import pandas as pd,sqlite3
from pathlib import Path
db=sqlite3.connect('index.sqlite')
for name in ['bibliography','search','models','evaluations','versions','lc_curves','lcdb_tasks','history','robotics','timm','seq','catalog','ladder','chinchilla']:
 p=Path('data')/(name+'.csv.gz')
 if not p.exists():p=Path('data')/(name+'.csv')
 x=pd.read_csv(p,low_memory=False)
 x.to_sql(name,db,index=False,if_exists='replace')
db.execute('create index year_index on bibliography(year)')
db.execute('create index version_index on evaluations("Model version")')
db.commit()
print(db.execute('select count(*) from bibliography').fetchone(),db.execute('pragma integrity_check').fetchall())
db.close()
