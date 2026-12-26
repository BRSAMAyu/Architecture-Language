"""Verify archived local evidence and generate a receipt over immutable training records."""
from pathlib import Path
import json,hashlib,tarfile
import pandas as pd
import numpy as np
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def stats():
    a=[json.loads(q) for q in Path('resources.jsonl').read_text().splitlines() if q]
    u=np.array([w['gpu'] for w in a])
    h=pd.DataFrame(dict(ts=[w['ts'] for w in a],cpu=[w['cpu'] for w in a],gpu0=u[:,0,0],gpu1=u[:,1,0],temp0=u[:,0,3],temp1=u[:,1,3],free=[w['gb_free'] for w in a]))
    h['time']=pd.to_datetime(h.ts,unit='s',utc=True).dt.tz_convert('Asia/Shanghai')
    h.to_csv('results/utilization.csv',index=False)
    print(h.time.iloc[[0,-1]],len(h),h[['cpu','gpu0','gpu1']].mean().to_dict(),((h.gpu0>=95)&(h.gpu1>=95)).mean(),h[['temp0','temp1']].max().to_dict())
def check():
    expected=[4176,1152,2592,18,2304,2592,48,1152,3888,1152,1536,864,2195,1152,960,1152,576,768,4608,768,48]
    rows=[]
    for i,n in enumerate(expected,1):
        name=f'e{i:02}';base=Path('data')/name
        if i in [12,13,19]:
            fp=base.with_suffix('.tgz')
            with tarfile.open(fp,'r:gz') as t:
                files=[q.name for q in t if q.isfile() and q.name.endswith('.json')]
                assert len(files)==len(set(files))==n
            rows.append([name,'probe',n,fp.stat().st_size,str(fp),sha(fp)])
        else:
            fp=base/'checksums.json'
            files=json.loads(fp.read_text());assert len(files)==n,(name,len(files))
            size=0
            for f,digest in files.items():
                assert sha(base/f)==digest,f
                size+=(base/f).stat().st_size
            rows.append([name,'eval' if i==21 else 'train',n,size,str(fp),sha(fp)])
    s=pd.DataFrame(rows,columns=['study','type','records','bytes','manifest','sha256'])
    s.to_csv('results/receipt.csv',index=False)
    print(s.groupby('type')[['records','bytes']].sum())
    paths=[]
    for folder in ['results','src','data/atg']:
        paths.extend(f for f in Path(folder).rglob('*') if f.is_file() and f.suffix not in ('.pyc',) and not f.name.startswith('.'))
    paths.extend(Path('.').glob('*.md'))
    paths.extend(f for f in Path('data').glob('*') if f.is_file() and not f.name.startswith('.'))
    paths.extend(Path('data/e04').glob('*.json'))
    with Path('SHA256SUMS').open('w') as o:
        for f in sorted(set(paths)):o.write(sha(f)+'  '+str(f)+'\n')
if __name__=='__main__':
    stats();check()
