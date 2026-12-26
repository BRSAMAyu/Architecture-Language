from pathlib import Path
import subprocess,sys,os
os.chdir(Path(__file__).resolve().parent)
for folder in ['results','figures','logs']:Path(folder).mkdir(exist_ok=True)
for script in ['general','vision','history','ladder','compare','bounds','extrapolate','drift','plots','index_db','verify']:
 print(script,flush=True)
 with open('logs/'+script+'.txt','w') as f:subprocess.run([sys.executable,script+'.py'],check=True,stdout=f)
