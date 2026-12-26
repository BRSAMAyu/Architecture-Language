from pathlib import Path
import hashlib,subprocess,pandas as pd,re
from concurrent.futures import ThreadPoolExecutor
x=pd.read_csv('data/file_index.csv.gz')
q=x[x.suffix=='.pdf'].drop_duplicates('sha256')
def pages(r):
 f=Path('..')/r.path
 assert hashlib.sha256(f.read_bytes()).hexdigest()==r.sha256
 a=subprocess.run(['pdftotext','-layout',str(f),'-'],capture_output=True)
 if a.returncode:return [dict(sha256=r.sha256,path=r.path,page=0,status='failed')]
 p=a.stdout.decode(errors='replace').split('\f')
 if p[-1].strip()=='':p=p[:-1]
 return [dict(sha256=r.sha256,path=r.path,page=i+1,status='text' if len(t.strip())>=20 else 'sparse',content=t,has_compute=bool(re.search(r'(?i)flops?|training (budget|compute|tokens)|tokens? (of|for) pre[ -]?training',t)),has_table=bool(re.search(r'(?i)\btable\s+[0-9A-Z]+[.:]',t))) for i,t in enumerate(p)]
with ThreadPoolExecutor(4) as pool:d=pd.DataFrame([v for l in pool.map(pages,q.itertuples()) for v in l])
assert d.sha256.nunique()==len(q)
d.to_parquet('data/pages.parquet',index=False);print(len(d),len(q),d.status.value_counts())
