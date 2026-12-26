"""Default uses included extracted tables. With --raw, reconstruct them from original sources."""
import csv,hashlib,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
import os
os.chdir(root)
for p in ('analysis','figures','sources','data'):Path(p).mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(name):
 print(name,flush=True)
 with open('analysis/'+{'analysis':'result','prepare':'extract'}.get(name,name)+'.log','w') as log:
  subprocess.run([sys.executable,name+'.py'],stdout=log,check=True)
if '--raw' in sys.argv:
 for row in csv.DictReader(open('data/sources.csv')):
  f=Path('sources')/row['file']
  if not f.exists():
   temp=f.with_suffix(f.suffix+'.download')
   subprocess.run(['curl','--retry','2','--max-time','180','-fsSL',row['url'],'-o',str(temp)],check=True)
   if sha(temp)!=row['sha256']:raise ValueError(f'{f} version changed. Use the pinned snapshot or the included clean tables.')
   temp.replace(f)
  if sha(f)!=row['sha256']:raise ValueError(f'{f} checksum mismatch')
  if row['layout_sha256']:
   txt=f.with_suffix('.txt')
   subprocess.run(['pdftotext','-layout',str(f),str(txt)],check=True)
   if sha(txt)!=row['layout_sha256']:raise ValueError(f'{txt} layout changed. Check Poppler version before using line numbers.')
 for name in ('catalog','digitize','prepare'):run(name)
for name in ('curves','analysis','compare','detail','search_budget','plots','verify'):run(name)
