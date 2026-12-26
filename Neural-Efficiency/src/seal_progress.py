from pathlib import Path
import hashlib,json
def sha(f):
 with f.open('rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
fs={Path(s.split('  ',1)[1]) for s in Path('SHA256SUMS-v1').read_text().splitlines()}
for p in ('src','results','data/r14_live','data/nb101','data/r14_fix/original','data/r14_fix/recovered'):
 fs.update(f for f in Path(p).rglob('*') if f.is_file() and f.suffix!='.pyc' and not f.name.startswith('.'))
fs.update(Path('.').glob('*.md'));fs.update(Path('data/r14_fix').glob('*.txt'))
fs.add(Path('data/resources22.jsonl'))
for k,n in [(22,48),(23,2195),(27,768),(26,32),(28,2195)]:
 root=Path('data')/('e'+str(k));p=root/'checksums.json'
 if not p.exists():continue
 m=json.loads(p.read_text())
 if len(m)<n:continue
 assert len(m)==n and all(sha(root/k)==v for k,v in m.items())
 fs.add(p)
with open('SHA256SUMS.tmp','w') as o:
 for f in sorted(fs):o.write(sha(f)+'  '+str(f)+'\n')
Path('SHA256SUMS.tmp').replace('SHA256SUMS')
print('verified inputs',len(fs))
