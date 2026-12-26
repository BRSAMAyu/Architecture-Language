"""Bounded receipt of the two running controls. No launch, kill or retry of any training."""
import os,subprocess,shlex,sys,time,hashlib,json
from pathlib import Path
ssh=shlex.split(os.environ['E_SSH'])
root='/root/autodl-tmp/codex-eff02/'
pending={'e26':(32,'pt','confirm26.py'),'e28':(2195,'json','predict28.py')}
def fetch(k,analysis):
 subprocess.run([sys.executable,'src/mirror'+k[1:]+'.py',k],check=True)
 subprocess.run([sys.executable,'src/'+analysis],check=True)
for _ in range(62):
 for k,(n,ext,script) in list(pending.items()):
  r=subprocess.run(ssh+['-oBatchMode=yes',f"find {root}{k} -name '*.{ext}' -type f | wc -l"],capture_output=True,text=True,timeout=60)
  if r.returncode:continue
  if int(r.stdout)==n:
   fetch(k,script)
   del pending[k]
 if not pending:break
 time.sleep(65)
if pending:raise RuntimeError(list(pending))
