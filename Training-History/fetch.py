import subprocess as sp,concurrent.futures as cf,sys
from pathlib import Path
def pull(line):
 name,url=line.split()
 file=Path('raw')/name
 if not file.exists():
  tmp=file.with_suffix('.temp'+file.suffix)
  ok=sp.call(['curl','-fsSL','--max-time','120','--retry','1','-o',str(tmp),url])
  if ok:print('FAILED',name,flush=True);return
  tmp.rename(file)
 print(name,file.stat().st_size,file.open('rb').read(60),flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(3) as p:list(p.map(pull, Path('samples.urls').read_text().strip().splitlines()[int(sys.argv[1]) if len(sys.argv)>1 else 0:]))
