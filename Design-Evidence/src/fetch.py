from pathlib import Path
import subprocess,concurrent.futures as cf,sys,shutil
def download(i):
 p=Path('pdf')/(i+'.pdf');t=Path('txt')/(i+'.txt')
 if not p.exists():
  loc=next((f for f in Path('..').rglob(i+'.pdf') if 'Design-Evidence' not in str(f)),None)
  if loc:shutil.copyfile(loc,p)
  else:
   z=subprocess.run(['curl','-fLsS','--max-time','45','--retry','1','https://arxiv.org/pdf/'+i,'-o',str(p)])
   if z.returncode or not p.read_bytes().startswith(b'%PDF'):return print('failed',i)
 subprocess.run(['pdftotext','-layout',str(p),str(t)],stderr=subprocess.DEVNULL,check=True)
 print(i,' '.join(t.read_text().split())[:92],flush=True)
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(download,sys.argv[1:]))
