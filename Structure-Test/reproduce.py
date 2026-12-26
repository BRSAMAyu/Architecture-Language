import csv,subprocess,hashlib,sys,os
from pathlib import Path
os.chdir(Path(__file__).parent)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for folder in ['results','sources','figures']:Path(folder).mkdir(exist_ok=True)
def run(name):
 print(name,flush=True)
 with open('results/'+name+'.log','w') as log:
  subprocess.run([sys.executable,name+'.py'],check=True,stdout=log)
if '--sources' in sys.argv:
 for r in csv.DictReader(open('data/manifest.csv')):
  if r['kind']!='extract':continue
  f=Path('sources')/r['name']
  if not f.exists():
   tmp=f.with_suffix('.part')
   subprocess.run(['curl','--retry','2','--max-time','100','-fsSL',r['url'],'-o',str(tmp)],check=True)
   if sha(tmp)!=r['sha256']:raise ValueError(str(f)+' source version changed; use included data')
   tmp.replace(f)
  assert sha(f)==r['sha256'],f
  tx=f.with_suffix('.txt')
  subprocess.run(['pdftotext','-layout',str(f),str(tx)],check=True)
  assert sha(tx)==r['text_sha256'],f
 for step in ['archspace','more','cases']:run(step)
for step in ['audit','bounds','extra','vision','plots','verify']:run(step)
