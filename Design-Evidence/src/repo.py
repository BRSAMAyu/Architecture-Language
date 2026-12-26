import json,subprocess,sys,concurrent.futures as cf
from pathlib import Path
def get(url):
 n=url.split('/')[-1];p=Path('raw')/(n+'_tree.json')
 if not p.exists():subprocess.run(['curl','-fsSL','--retry','1','--max-time','35','https://api.github.com/repos/'+url+'/git/trees/HEAD?recursive=1','-o',str(p)])
 if not p.exists():return
 j=json.load(open(p));x=j['tree'];size=sum(t.get('size',0) for t in x)/1e6
 print(n,len(x),size,[t['path'] for t in x if t['path'].endswith(('.csv','.jsonl','.parquet','.npz','.csv.gz','.json'))][:6],flush=True)
 if size<180 and not (Path('raw')/(n+'.zip')).exists():
  subprocess.run(['curl','-fsSL','--max-time','120','--retry','1','https://codeload.github.com/'+url+'/zip/'+j['sha'],'-o','raw/'+n+'.zip'])
with cf.ThreadPoolExecutor(4) as ex:list(ex.map(get,sys.argv[1:]))
